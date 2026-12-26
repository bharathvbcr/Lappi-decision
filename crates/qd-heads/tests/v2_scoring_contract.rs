//! End-to-end contract tests for the v2 LoRA scoring pipeline (`qd_heads::quick2_score`,
//! `qd_heads::run`, `qd_heads::calib_report`, `qd_heads::decisions`):
//! - `RegistrationVersion` dispatch for Quick2 vs V2 row kinds, family, arm, quick flag, paths.
//! - Prerequisite refusal on `campaign/job-model-lora-v2-preregistered.json` while any item has
//!   `status == "pending_owner_approval"`.
//! - Cross-version refusal in `adapter_pins` (v2 accepts `job-model-lora-v2-train`, Quick2 rejects
//!   it, and vice versa).
//! - 5-fold stratified OOF calibration with `MIN_POSITIVES = 100` in v2 `freeze` on `train+val`
//!   only (achieving `precision_unattainable_on_val == 0` on a qualifying pool and refusing
//!   under-populated pools).
//! - Full synthetic v2 round-trip from `job-model-lora-v2-train` through `job-model-lora-v2-report`,
//!   verifying per-slot calibrated ECE against the `0.05` gate and explicit teacher-agreement
//!   provenance.

use std::path::{Path, PathBuf};

use qd_heads::arm_d::Snapshot;
use qd_heads::calib_report::MAX_CALIBRATED_ECE_GATE;
use qd_heads::heldout::{MANIFEST_KIND, head_frozen_kind, ledger_lines};
use qd_heads::quick2_score::{
    self as q2, FreezeInputs, HeldoutInputs, J1_KEY, RecordsInputs, RegistrationVersion,
    RenderInputs, ScoreRequest, Scorer, SelectInputs, V2_J1_KEY,
};
use qd_heads::run::append_row;
use qd_heads::score::{COMPARATORS_KIND, SCORES_KIND as ARM_C_SCORES_KIND};
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use serde_json::{Value, json};

const EXE: &str = "abababababababababababababababababababababababababababababababab";
const SCORER_SHA: &str = "5151515151515151515151515151515151515151515151515151515151515151";
const COMMIT: &str = "ab12cd34ab12cd34ab12cd34ab12cd34ab12cd34";
/// 500 val+train OOF lines -> at least 100 positives per class for every slot (max 5 options).
const N_VAL_OOF_LINES: usize = 500;
/// Compact held-out test set size so 2,000 bootstrap resamples in `report_row` run in < 2s.
const N_TEST_LINES: usize = 12;

fn scratch(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "qd-heads-v2-contract-{}-{name}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn sha(path: &Path) -> String {
    sha256_hex(&std::fs::read(path).unwrap())
}

fn specs() -> Vec<Spec> {
    synth_career::fixture().unwrap()
}

fn tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), json!(0));
    for (i, b) in b"ABCDEFGHIJKLMNOPZ".iter().enumerate() {
        vocab.insert((*b as char).to_string(), json!(i + 1));
    }
    json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
           "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
           "decoder": null,
           "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}})
    .to_string()
}

fn synth_line(i: usize, split: &str) -> String {
    let slots: serde_json::Map<String, Value> = specs()
        .iter()
        .map(|s| (s.slot.clone(), json!(s.options[i % s.options.len()])))
        .collect();
    format!(
        "{}\n",
        json!({"posting_key": format!("k{split}-{i}"), "task": "career.jd_triage", "split": split,
               "title": format!("Title {i}"), "location": "Remote",
               "description": format!("posting {i} A B"),
               "readers": [{"model": "s", "tier": "sonnet", "source": "teacher_store", "batch": "b",
                            "seed": 1, "uniform_batch": true, "slots": slots, "lines": 1}],
               "uniform_sample": true, "stratum": if (i & 1) == 0 { "known_employer" } else { "new_employer" }})
    )
}

fn ref_of(line_no: usize, k: usize) -> usize {
    (line_no - 1) % k
}

/// Write a well-calibrated synthetic `qd-quick2-letter-logits.v1` directory for `rows_dir`.
/// High margin on the true class yields macro-F1 = 1.0, `precision_unattainable_on_val = 0`,
/// and calibrated ECE <= 0.05.
fn write_fake_logits(
    rows_dir: &Path,
    index: &[q2::IndexEntry],
    specs: &[Spec],
    adapter_sha256: &str,
    seed: u64,
    out_dir: &Path,
    margin: f32,
) {
    let manifest_sha = sha(&rows_dir.join("manifest.json"));
    let ks: Vec<usize> = index
        .iter()
        .map(|e| {
            specs
                .iter()
                .find(|s| s.slot == e.slot)
                .unwrap()
                .options
                .len()
        })
        .collect();
    let tasks: Vec<String> = index
        .iter()
        .map(|e| {
            specs
                .iter()
                .find(|s| s.slot == e.slot)
                .unwrap()
                .task
                .clone()
        })
        .collect();
    let n = index.len();
    let kmax = ks.iter().copied().max().unwrap_or(0);
    let mut raw = Vec::with_capacity(n * kmax * 4);
    for (idx, e) in index.iter().enumerate() {
        let k = ks[idx];
        let gold = ref_of(e.line, k);
        for j in 0..kmax {
            let v = if j < k {
                if j == gold { margin } else { -margin }
            } else {
                f32::NEG_INFINITY
            };
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let meta = json!({
        "format": q2::LOGITS_FORMAT,
        "n": n,
        "kmax": kmax,
        "k": ks,
        "slots": tasks,
        "ordinals": (0..n).collect::<Vec<_>>(),
        "rows_manifest_sha256": manifest_sha,
        "adapter_sha256": adapter_sha256,
        "seed": seed,
        "dtype": "bf16",
        "device": "mps",
        "forward_wall_s": 0.25,
    });
    let env = json!({"scorer_sha256": SCORER_SHA, "device": "mps", "dtype": "bf16"});
    write(&out_dir.join("logits.f32"), &raw);
    write(&out_dir.join("index.json"), meta.to_string().as_bytes());
    write(&out_dir.join("env.json"), env.to_string().as_bytes());
}

struct FakeV2Scorer {
    specs: Vec<Spec>,
    margin: f32,
}

impl Scorer for FakeV2Scorer {
    fn score(&self, req: &ScoreRequest<'_>) -> Result<(), String> {
        let rows_body = std::fs::read_to_string(req.rows_dir.join("rows.jsonl"))
            .map_err(|e| format!("rows.jsonl: {e}"))?;
        let manifest_v: Value = serde_json::from_slice(
            &std::fs::read(req.rows_dir.join("manifest.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let start = manifest_v["shard"]["start"].as_u64().unwrap_or(0) as usize;
        // Parent set directory sits two levels above `shards/shard-XXXX/`.
        let set_dir = req
            .rows_dir
            .parent()
            .and_then(Path::parent)
            .ok_or("unexpected shard rows_dir layout")?;
        let full_index = q2::read_index(set_dir)?;
        let n = rows_body.lines().count();
        let shard_index: Vec<q2::IndexEntry> = full_index[start..start + n]
            .iter()
            .enumerate()
            .map(|(local_i, e)| q2::IndexEntry {
                i: local_i,
                source: e.source.clone(),
                line: e.line,
                slot: e.slot.clone(),
            })
            .collect();
        write_fake_logits(
            req.rows_dir,
            &shard_index,
            &self.specs,
            req.adapter_sha256,
            req.seed,
            req.out,
            self.margin,
        );
        Ok(())
    }
}

struct V2World {
    _root: PathBuf,
    build: PathBuf,
    j4: PathBuf,
    j2: PathBuf,
    v2_ledger: PathBuf,
    reg_path: PathBuf,
    j1: PathBuf,
    adapters: PathBuf,
    snap: Snapshot,
}

fn build_v2_world(name: &str, n_val_lines: usize, approve_prereqs: bool) -> V2World {
    let root = scratch(name);
    let build = root.join("build");
    let ledger_dir = root.join("ledger");
    let specs = specs();

    // Val (train+val OOF pool for v2)
    let val: String = (0..n_val_lines).map(|i| synth_line(i, "val")).collect();
    write(&build.join("pairs").join("val.jsonl"), val.as_bytes());
    write(
        &build.join("pairs").join("report.json"),
        json!({"format": "qd-job-pairs.v2",
               "files": {"val.jsonl": {"sha256": sha(&build.join("pairs").join("val.jsonl"))}}})
        .to_string()
        .as_bytes(),
    );

    // Held-out sets (isolated from val)
    let held = build.join("heldout").join("pairs");
    let test: String = (0..N_TEST_LINES).map(|i| synth_line(i, "test")).collect();
    write(&held.join("test_time.jsonl"), test.as_bytes());
    write(&held.join("test_employer.jsonl"), test.as_bytes());
    write(&held.join("report.json"), b"{\"format\": \"held\"}\n");

    // Snapshot
    let sdir = root.join("snapshot");
    write(
        &sdir.join("config.json"),
        br#"{"tie_word_embeddings": true}"#,
    );
    write(&sdir.join("tokenizer.json"), tokenizer_json().as_bytes());
    write(
        &sdir.join("model.safetensors-00001-of-00001.safetensors"),
        b"tiny v2 weights",
    );
    let snap = Snapshot::in_dir(&sdir);

    // Registration: load real v2 preregistration, swap base sha256 and optionally approve prereqs
    // in the temporary fixture copy (never touching the canonical repo file).
    let real = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../")
            .join(q2::V2_REGISTRATION_REL),
    )
    .unwrap();
    let mut reg: Value = serde_json::from_str(&real).unwrap();
    reg["base"]["safetensors_sha256"] = json!(sha(&snap.weights));
    if approve_prereqs {
        for item in reg["prerequisites_pending_owner_approval"]["items"]
            .as_array_mut()
            .unwrap()
        {
            item["status"] = json!("approved");
        }
    }
    let reg_path = root
        .join("campaign")
        .join("job-model-lora-v2-preregistered.json");
    write(&reg_path, reg.to_string().as_bytes());
    let reg_sha = sha(&reg_path);

    let j1 = root.join("campaign").join("job-model-preregistered.json");
    write(
        &j1,
        json!({ V2_J1_KEY: {"dated_utc": "2026-12-19"} })
            .to_string()
            .as_bytes(),
    );

    // J2 pairs ledger
    let j2 = ledger_dir.join("job-model-j2-2026-11-11.jsonl");
    let j2_row = json!({"kind": "job-model-j2-pairs",
        "report_sha256": sha(&build.join("pairs").join("report.json")),
        "held_report_sha256": sha(&held.join("report.json")),
        "files_heldout": {
            "test_time.jsonl": {"sha256": sha(&held.join("test_time.jsonl"))},
            "test_employer.jsonl": {"sha256": sha(&held.join("test_employer.jsonl"))}}});
    write(&j2, format!("{j2_row}\n").as_bytes());

    // J4 synthetic world for `decisions::load` in `report_row`
    let j4 = ledger_dir.join("job-model-j4-fixture.jsonl");
    let mut j4_rows: Vec<Value> = Vec::new();
    j4_rows.push(json!({"kind": "job-model-j4-features-2b", "split": "val",
        "identity": {"weights_sha256": sha(&snap.weights), "config_sha256": sha(&snap.config),
                     "tokenizer_sha256": sha(&snap.tokenizer)}}));
    let mut frozen: Vec<Value> = Vec::new();
    let heads = [
        "c",
        "c_prime",
        "c_double_prime",
        "c_synth",
        "matched_rows_control",
    ];
    let unattainable = |spec: &Spec| -> Value {
        let mut cl = Vec::new();
        for o in 0..spec.options.len() {
            for t in [0.9, 0.8] {
                cl.push(
                    json!({"option": o, "target": t, "at_target": null, "val_positives": 10,
                    "precision_unattainable_on_val": true}),
                );
            }
        }
        json!(cl)
    };
    for base in ["0.8b", "2b"] {
        for arm in heads {
            let mut slots = Vec::new();
            for s in &specs {
                let rep = build
                    .join("heads")
                    .join(base)
                    .join(arm)
                    .join(&s.slot)
                    .join("report.json");
                let body = json!({"per_seed": (0..3).map(|k| json!({"seed": k, "thresholds": unattainable(s)})).collect::<Vec<_>>()}).to_string();
                write(&rep, body.as_bytes());
                let sel = json!({"kind": format!("job-model-j4-head-selection-{base}"), "arm": arm,
                    "slot": s.slot, "val_macro_f1_mean": 0.5});
                let sel_sha = sha256_hex(sel.to_string().as_bytes());
                j4_rows.push(sel);
                slots.push(json!({"slot": s.slot, "selection_line_sha256": sel_sha,
                    "thresholds_report_path": rep, "thresholds_report_sha256": sha256_hex(body.as_bytes()),
                    "seeds": [{"seed": 0}, {"seed": 1}, {"seed": 2}]}));
            }
            let f =
                json!({"kind": head_frozen_kind(base), "arm": arm, "base": base, "slots": slots});
            frozen.push(json!({"kind": head_frozen_kind(base), "arm": arm,
                "base": base, "line_sha256": sha256_hex(f.to_string().as_bytes())}));
            j4_rows.push(f);
        }
    }
    let slots_th: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| (s.slot.clone(), json!({"thresholds": unattainable(s)})))
        .collect();
    for (kind, dir, field) in [
        (
            qd_heads::floors::FROZEN_KIND,
            build.join("arm-a").join("val"),
            "report_sha256",
        ),
        (
            qd_heads::zero_shot::FROZEN_KIND,
            build.join("arm-d").join("2b").join("val"),
            "thresholds_report_sha256",
        ),
    ] {
        let body = json!({"slots": slots_th}).to_string();
        write(&dir.join("report.json"), body.as_bytes());
        let mut f = json!({"kind": kind, "context_branch": "bare_unverified"});
        f[field] = json!(sha256_hex(body.as_bytes()));
        frozen.push(json!({"kind": kind, "line_sha256": sha256_hex(f.to_string().as_bytes())}));
        j4_rows.push(f);
    }
    j4_rows.push(json!({"kind": MANIFEST_KIND, "frozen": frozen}));

    let mut labels: Vec<(String, Value, String, usize)> = Vec::new();
    for base in ["0.8b", "2b"] {
        for arm in heads {
            labels.push((format!("{base}/{arm}"), json!(base), arm.to_owned(), 3));
        }
    }
    labels.push(("a".into(), Value::Null, "a".into(), 1));
    labels.push(("2b/d".into(), json!("2b"), "d".into(), 1));

    for set in ["test_time", "test_employer"] {
        let scores = build.join("heldout").join("scores");
        let mut comp = String::new();
        let mut idx = String::new();
        for (row, l) in (1..=N_TEST_LINES).enumerate() {
            for s in &specs {
                let r = ref_of(l, s.options.len());
                let stratum = if row % 2 == 0 {
                    json!("known_employer")
                } else {
                    json!("new_employer")
                };
                comp.push_str(
                    &json!({"row": row, "line": l, "slot": s.slot, "cluster_id": format!("c{l}"),
                        "stratum": stratum, "in_b1": false, "reference": r,
                        "d1": r, "haiku": r})
                    .to_string(),
                );
                comp.push('\n');
                idx.push_str(&format!("{row}\t{}\n", s.slot));
            }
        }
        let idx_sha = sha256_hex(idx.as_bytes());
        let cp = scores.join("comparators").join(set).join("records.jsonl");
        write(&cp, comp.as_bytes());
        j4_rows.push(
            json!({"kind": COMPARATORS_KIND, "arm": "comparators", "base": null,
            "set": set, "records_path": cp, "records_sha256": sha256_hex(comp.as_bytes()),
            "row_index_sha256": idx_sha, "binary_sha256": "step3"}),
        );

        for (label, base, arm, n_seeds) in &labels {
            let mut body = String::new();
            for (row, l) in (1..=N_TEST_LINES).enumerate() {
                for s in &specs {
                    let r = ref_of(l, s.options.len());
                    let stratum = if row % 2 == 0 {
                        json!("known_employer")
                    } else {
                        json!("new_employer")
                    };
                    let seeds: Vec<Value> = (0..*n_seeds)
                        .map(|sd| {
                            json!({"seed": sd, "top1": (r + 1) % s.options.len(), "p_raw": 0.6, "p_cal": 0.55, "tie": false})
                        })
                        .collect();
                    body.push_str(
                        &json!({"row": row, "line": l, "slot": s.slot, "cluster_id": format!("c{l}"),
                            "stratum": stratum, "in_b1": false, "reference": r,
                            "batch": null, "seed": null, "reference_uniform_batch": true,
                            "seeds": seeds})
                        .to_string(),
                    );
                    body.push('\n');
                }
            }
            let p = scores
                .join(label.replace('/', "-"))
                .join(set)
                .join("records.jsonl");
            write(&p, body.as_bytes());
            j4_rows.push(
                json!({"kind": ARM_C_SCORES_KIND, "arm": arm, "base": base, "set": set,
                "records_path": p, "records_sha256": sha256_hex(body.as_bytes()),
                "row_index_sha256": idx_sha, "eval_lines": N_TEST_LINES,
                "binary_sha256": "step3"}),
            );
        }
    }
    let j4_body: String = j4_rows.iter().map(|r| format!("{r}\n")).collect();
    write(&j4, j4_body.as_bytes());

    // v2 ledger with three completed `job-model-lora-v2-train` rows
    let v2_ledger = ledger_dir.join("job-model-lora-v2-fixture.jsonl");
    write(&v2_ledger, b"");
    let adapters = root.join("adapters");
    for seed in q2::SEEDS {
        let mut listed = Vec::new();
        for epoch in q2::EPOCHS {
            let file = format!("adapter-epoch{epoch}.safetensors");
            let p = adapters.join(format!("seed{seed}")).join(&file);
            write(
                &p,
                format!("v2 adapter seed {seed} epoch {epoch}").as_bytes(),
            );
            listed
                .push(json!({"epoch": epoch, "file": file, "sha256": sha(&p), "step": epoch * 10}));
        }
        append_row(
            &v2_ledger,
            &json!({"kind": q2::V2_TRAIN_KIND, "family": q2::V2_FAMILY, "status": "completed",
                "rows_scope": "train", "seed": seed, "registration": {"sha256": reg_sha},
                "rows_manifest_sha256": "cd".repeat(32), "termination": "steps_exhausted",
                "adapters": listed, "train_wall_s": 100.0}),
        )
        .unwrap();
    }

    V2World {
        _root: root,
        build,
        j4,
        j2,
        v2_ledger,
        reg_path,
        j1,
        adapters,
        snap,
    }
}

#[test]
fn registration_version_helpers_match_quick2_and_v2_contracts() {
    let q = RegistrationVersion::Quick2;
    assert_eq!(q.family(), "job-model-lora-quick2");
    assert_eq!(q.arm(), "lora_quick2");
    assert_eq!(q.arm_label(), "2b/lora_quick2");
    assert_eq!(q.registration_rel(), q2::REGISTRATION_REL);
    assert_eq!(q.train_kind(), "job-model-lora-quick2-train");
    assert_eq!(q.frozen_kind(), "job-model-lora-quick2-frozen");
    assert_eq!(q.supplement_kind(), "job-model-lora-quick2-supplement");
    assert_eq!(q.heldout_kind(), "job-model-lora-quick2-heldout-logits");
    assert_eq!(q.death_kind(), "job-model-lora-quick2-death");
    assert_eq!(q.scores_kind(), "job-model-lora-quick2-heldout-scores");
    assert_eq!(q.report_kind(), "job-model-lora-quick2-report");
    assert_eq!(q.not_run_kind(), "job-model-lora-quick2-heldout-not-run");
    assert!(q.is_quick());
    assert_eq!(q.set_dir_segment(), "quick2");

    let v = RegistrationVersion::V2;
    assert_eq!(v.family(), "job-model-lora-v2");
    assert_eq!(v.arm(), "lora_v2");
    assert_eq!(v.arm_label(), "2b/lora_v2");
    assert_eq!(v.registration_rel(), q2::V2_REGISTRATION_REL);
    assert_eq!(v.train_kind(), "job-model-lora-v2-train");
    assert_eq!(v.frozen_kind(), "job-model-lora-v2-frozen");
    assert_eq!(v.supplement_kind(), "job-model-lora-v2-supplement");
    assert_eq!(v.heldout_kind(), "job-model-lora-v2-heldout-logits");
    assert_eq!(v.death_kind(), "job-model-lora-v2-death");
    assert_eq!(v.scores_kind(), "job-model-lora-v2-heldout-scores");
    assert_eq!(v.report_kind(), "job-model-lora-v2-report");
    assert_eq!(v.not_run_kind(), "job-model-lora-v2-heldout-not-run");
    assert!(!v.is_quick());
    assert_eq!(v.set_dir_segment(), "lora_v2");
}

#[test]
fn real_v2_preregistration_is_refused_while_prerequisites_are_pending() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let real_v2 = repo_root.join(q2::V2_REGISTRATION_REL);
    let reg = q2::load_registration(&real_v2).expect("loads real v2 registration");
    assert_eq!(reg.version, RegistrationVersion::V2);
    let err = q2::check_v2_prerequisites(&reg).unwrap_err();
    assert!(
        err.contains("pending owner approval") && err.contains("v2_arm_registration"),
        "unexpected refusal: {err}"
    );

    // Also verify freeze refuses a v2 world whose prerequisites are still pending_owner_approval.
    let w = build_v2_world("prereq-refused", 12, false);
    let sel = SelectInputs {
        build_root: &w.build,
        j2_ledger: &w.j2,
        q2_ledger: &w.v2_ledger,
        registration: &w.reg_path,
        adapters_dir: &w.adapters,
    };
    let freeze_err = q2::freeze(&FreezeInputs {
        select: &sel,
        scorer_sha256: SCORER_SHA,
        exe_sha256: EXE,
        code_commit: COMMIT,
    })
    .unwrap_err();
    assert!(
        freeze_err.contains("pending owner approval"),
        "expected prerequisite refusal on freeze, got: {freeze_err}"
    );
}

#[test]
fn v2_prerequisites_refuse_a_missing_block_an_empty_list_and_a_missing_id() {
    let w = build_v2_world("prereq-shape", 12, true);
    let refusal = |edit: &dyn Fn(&mut Value)| {
        let mut reg = q2::load_registration(&w.reg_path).unwrap();
        q2::check_v2_prerequisites(&reg).expect("all four approved");
        edit(&mut reg.data);
        q2::check_v2_prerequisites(&reg).unwrap_err()
    };
    const BLOCK: &str = "prerequisites_pending_owner_approval";
    let e = refusal(&|d| {
        d.as_object_mut().unwrap().remove(BLOCK);
    });
    assert!(e.contains(BLOCK), "{e}");
    let e = refusal(&|d| d[BLOCK]["items"] = json!([]));
    assert!(e.contains("d1_eval_amendment_2"), "{e}");
    for id in q2::V2_PREREQUISITE_IDS {
        let e = refusal(&|d| {
            d[BLOCK]["items"]
                .as_array_mut()
                .unwrap()
                .retain(|item| item["id"] != id);
        });
        assert!(e.contains(id), "{e}");
    }
}

#[test]
fn no_committed_j1_amendment_admits_v2_to_the_held_out_sets() {
    let j1 =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../campaign/job-model-preregistered.json");
    let j1: Value = serde_json::from_slice(&std::fs::read(j1).unwrap()).unwrap();
    assert!(j1[J1_KEY].is_object());
    assert!(j1[V2_J1_KEY].is_null());
}

#[test]
fn adapter_pins_enforces_versioned_train_kind_parity() {
    let w = build_v2_world("pins-parity", 12, true);
    let v2_reg = q2::load_registration(&w.reg_path).unwrap();
    let v2_lines = ledger_lines(&w.v2_ledger).unwrap();
    let (pins, _) = q2::adapter_pins(&v2_lines, &v2_reg, &w.adapters).unwrap();
    assert_eq!(pins.len(), 9);

    // Quick2 registration must refuse the v2 ledger's `job-model-lora-v2-train` rows.
    let q2_real = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(q2::REGISTRATION_REL);
    let q2_reg = q2::load_registration(&q2_real).unwrap();
    let err = q2::adapter_pins(&v2_lines, &q2_reg, &w.adapters).unwrap_err();
    assert!(
        err.contains(q2::TRAIN_KIND),
        "Quick2 must require {}, got: {err}",
        q2::TRAIN_KIND
    );
}

#[test]
fn v2_freeze_refuses_underpopulated_pool_below_min_positives_100() {
    let w = build_v2_world("oof-refuse-small", 20, true);
    let reg = q2::load_registration(&w.reg_path).unwrap();
    let specs = specs();
    let tok = tokenizers::Tokenizer::from_file(&w.snap.tokenizer).unwrap();
    let (eval, src_sha) = q2::val_lines(&w.build, &w.j2, &specs).unwrap();
    let val_dir = q2::set_dir_for(&w.build, RegistrationVersion::V2, "val");
    q2::render(
        &RenderInputs {
            set: "val",
            lines: &eval,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &sha(&w.snap.weights),
            tokenizer_json_sha256: &sha(&w.snap.tokenizer),
            source_sha256: &src_sha,
        },
        &val_dir,
    )
    .unwrap();
    let v2_lines = ledger_lines(&w.v2_ledger).unwrap();
    let (pins, _) = q2::adapter_pins(&v2_lines, &reg, &w.adapters).unwrap();
    let index = q2::read_index(&val_dir).unwrap();
    for ((seed, epoch), pin) in &pins {
        write_fake_logits(
            &val_dir.join("rows"),
            &index,
            &specs,
            &pin.sha256,
            *seed,
            &q2::val_logits_dir_for(&w.build, RegistrationVersion::V2, *seed, *epoch),
            3.0,
        );
    }
    let sel = SelectInputs {
        build_root: &w.build,
        j2_ledger: &w.j2,
        q2_ledger: &w.v2_ledger,
        registration: &w.reg_path,
        adapters_dir: &w.adapters,
    };
    let err = q2::freeze(&FreezeInputs {
        select: &sel,
        scorer_sha256: SCORER_SHA,
        exe_sha256: EXE,
        code_commit: COMMIT,
    })
    .unwrap_err();
    assert!(
        err.contains("MIN_POSITIVES=100"),
        "expected MIN_POSITIVES=100 refusal, got: {err}"
    );
}

#[test]
fn v2_synthetic_end_to_end_round_trip_with_oof_calibration_and_ece_report() {
    let w = build_v2_world("e2e-roundtrip", N_VAL_OOF_LINES, true);
    let reg = q2::load_registration(&w.reg_path).unwrap();
    let specs = specs();
    let tok = tokenizers::Tokenizer::from_file(&w.snap.tokenizer).unwrap();

    // 1. Render val (train+val OOF pool) into heldout/lora_v2/val/
    let (eval, src_sha) = q2::val_lines(&w.build, &w.j2, &specs).unwrap();
    let val_dir = q2::set_dir_for(&w.build, RegistrationVersion::V2, "val");
    assert!(val_dir.to_string_lossy().contains("/heldout/lora_v2/val"));
    let rendered = q2::render(
        &RenderInputs {
            set: "val",
            lines: &eval,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &sha(&w.snap.weights),
            tokenizer_json_sha256: &sha(&w.snap.tokenizer),
            source_sha256: &src_sha,
        },
        &val_dir,
    )
    .unwrap();
    assert_eq!(rendered.rows, N_VAL_OOF_LINES * specs.len());
    let val_manifest: Value =
        serde_json::from_slice(&std::fs::read(val_dir.join("rows/manifest.json")).unwrap())
            .unwrap();
    assert_eq!(val_manifest["registration"], q2::V2_REGISTRATION_REL);

    // 2. Write 9 val forwards (3 seeds x 3 epochs)
    let v2_lines = ledger_lines(&w.v2_ledger).unwrap();
    let (pins, _) = q2::adapter_pins(&v2_lines, &reg, &w.adapters).unwrap();
    let index = q2::read_index(&val_dir).unwrap();
    for ((seed, epoch), pin) in &pins {
        write_fake_logits(
            &val_dir.join("rows"),
            &index,
            &specs,
            &pin.sha256,
            *seed,
            &q2::val_logits_dir_for(&w.build, RegistrationVersion::V2, *seed, *epoch),
            4.0,
        );
    }

    // 3. Freeze with 5-fold stratified OOF + MIN_POSITIVES=100
    let sel = SelectInputs {
        build_root: &w.build,
        j2_ledger: &w.j2,
        q2_ledger: &w.v2_ledger,
        registration: &w.reg_path,
        adapters_dir: &w.adapters,
    };
    let frozen = q2::freeze(&FreezeInputs {
        select: &sel,
        scorer_sha256: SCORER_SHA,
        exe_sha256: EXE,
        code_commit: COMMIT,
    })
    .expect("v2 freeze succeeds with OOF calibration");
    assert_eq!(frozen["kind"], q2::V2_FROZEN_KIND);
    assert_eq!(frozen["family"], q2::V2_FAMILY);
    assert_eq!(frozen["arm"], q2::V2_ARM);
    assert_eq!(frozen["quick"], false);
    assert_eq!(frozen["registration"]["path"], q2::V2_REGISTRATION_REL);
    assert_eq!(
        frozen["precision_unattainable_on_val"], 0,
        "qualifying 5-fold OOF pool must yield 0 unattainable thresholds"
    );
    assert_eq!(frozen["oof_calibration"]["enabled"], true);
    assert_eq!(frozen["oof_calibration"]["k_folds"], 5);
    assert_eq!(
        frozen["oof_calibration"]["registered_scope"],
        "train_plus_val_only"
    );
    assert_eq!(frozen["oof_calibration"]["pool"], "val");
    assert_eq!(frozen["oof_calibration"]["min_positives"], 100);

    // Verify val/report.json persists calib_report diagnostics and OOF metadata.
    let val_rep: Value =
        serde_json::from_slice(&std::fs::read(val_dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(val_rep["oof_calibration"], true);
    assert_eq!(
        val_rep["label_provenance"]["kind"],
        "teacher_agreement_only"
    );
    for spec in &specs {
        let per_seed = val_rep["slots"][&spec.slot]["per_seed"].as_array().unwrap();
        assert_eq!(per_seed.len(), 3);
        for sd in per_seed {
            assert!(sd["brier_score"].as_f64().is_some());
            assert!(sd["ece_cal"].as_f64().is_some());
            assert_eq!(sd["ece_gate"].as_f64(), Some(MAX_CALIBRATED_ECE_GATE));
            assert!(sd["calibration_report"]["ece"].as_f64().is_some());
            assert_eq!(
                sd["dual_thresholds"].as_array().unwrap().len(),
                spec.options.len()
            );
            assert_eq!(sd["oof"]["k_folds"], 5);
            assert_eq!(sd["oof"]["pool"], "val");
        }
    }

    // 4. Supplement: Quick2's J1 ruling does not admit v2.
    let own_key = std::fs::read(&w.j1).unwrap();
    write(
        &w.j1,
        json!({ J1_KEY: {"dated_utc": "2026-11-19"} })
            .to_string()
            .as_bytes(),
    );
    let refused = q2::supplement_row(
        &ledger_lines(&w.v2_ledger).unwrap(),
        &ledger_lines(&w.j4).unwrap(),
        &w.j1,
    )
    .unwrap_err();
    assert!(refused.contains(V2_J1_KEY), "{refused}");
    write(&w.j1, &own_key);
    let sup = q2::supplement_row(
        &ledger_lines(&w.v2_ledger).unwrap(),
        &ledger_lines(&w.j4).unwrap(),
        &w.j1,
    )
    .expect("v2 supplement row");
    assert_eq!(sup["kind"], q2::V2_SUPPLEMENT_KIND);
    assert_eq!(sup["arm"], q2::V2_ARM);
    append_row(&w.v2_ledger, &sup).unwrap();

    // 5. Held-out forwards on both test_time and test_employer
    let scorer = FakeV2Scorer {
        specs: specs.clone(),
        margin: 4.0,
    };
    for set in q2::TEST_SETS {
        let ho = q2::heldout_pass(
            &HeldoutInputs {
                build_root: &w.build,
                j4_ledger: &w.j4,
                j2_ledger: &w.j2,
                q2_ledger: &w.v2_ledger,
                registration: &w.reg_path,
                j1: &w.j1,
                adapters_dir: &w.adapters,
                snapshot: &w.snap,
                set,
                scorer_sha256: SCORER_SHA,
                exe_sha256: EXE,
                code_commit: COMMIT,
            },
            &scorer,
        )
        .expect("v2 heldout_pass succeeds");
        assert_eq!(ho["kind"], q2::V2_HELDOUT_KIND);
        assert_eq!(ho["arm"], q2::V2_ARM);
        assert_eq!(ho["quick"], false);
        assert!(ho.get("departure").is_none(), "{ho}");

        // 6. Records join
        let rec = q2::records_pass(&RecordsInputs {
            build_root: &w.build,
            j4_ledger: &w.j4,
            q2_ledger: &w.v2_ledger,
            set,
            exe_sha256: EXE,
            code_commit: COMMIT,
        })
        .expect("v2 records_pass succeeds");
        assert_eq!(rec["kind"], q2::V2_SCORES_KIND);
        assert_eq!(rec["arm"], q2::V2_ARM);
        assert_eq!(rec["quick"], false);
    }

    // 7. Report row with per-slot calibrated ECE against 0.05 gate and teacher-agreement provenance
    let rep =
        q2::report_row(&w.j4, &w.v2_ledger, &w.build, EXE, COMMIT).expect("v2 report_row succeeds");
    assert_eq!(rep["kind"], q2::V2_REPORT_KIND);
    assert_eq!(rep["family"], q2::V2_FAMILY);
    assert_eq!(rep["arm"], q2::V2_ARM);
    assert_eq!(rep["quick"], false);
    assert_eq!(rep["not_run"].as_array().unwrap().len(), 0);
    assert_eq!(rep["ece_gate"].as_f64(), Some(MAX_CALIBRATED_ECE_GATE));

    // Teacher-agreement provenance explicitly marked
    assert_eq!(rep["label_provenance"]["kind"], "teacher_agreement_only");
    assert_eq!(rep["label_provenance"]["is_owner_ground_truth"], false);
    assert_eq!(rep["label_provenance"]["owner_slot_labels"], 0);
    assert_eq!(rep["label_provenance"]["d1_ultra_committed_metric_rows"], 0);

    // Per-slot calibrated ECE emitted for all 4 slots x 2 test sets = 8 cells
    let slot_ece = rep["slot_ece"].as_array().unwrap();
    assert_eq!(slot_ece.len(), specs.len() * q2::TEST_SETS.len());
    for entry in slot_ece {
        let ece = entry["ece_ew15_cal"]
            .as_f64()
            .expect("ece_ew15_cal present");
        assert!(ece.is_finite() && ece >= 0.0, "ece={ece}");
        assert_eq!(entry["ece_gate"].as_f64(), Some(MAX_CALIBRATED_ECE_GATE));
        assert_eq!(
            entry["passes_ece_gate"].as_bool(),
            Some(ece <= MAX_CALIBRATED_ECE_GATE)
        );
        assert_eq!(entry["metric_provenance"], "teacher_agreement_only");
    }
}
