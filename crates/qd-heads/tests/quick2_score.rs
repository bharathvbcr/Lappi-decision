//! The quick2 arm's Mac-side scorer wrapper (`qd_heads::quick2_score`) against a fake scorer on a
//! synthetic world: label-free rendering, the selection arithmetic, the frozen and supplement rows,
//! the held-out door and every refusal behind it, the join. No Qwen file is read and no forward runs
//! (the MPS forward, tools/job_lora_score.py, is tested in python/tests/test_job_lora_score.py).
#![cfg(target_os = "macos")]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_heads::arm_d::Snapshot;
use qd_heads::heldout::{MANIFEST_KIND, ledger_lines};
use qd_heads::quick2_score::{
    self as q2, ARM, DEATH_KIND, FROZEN_KIND, FreezeInputs, HELDOUT_KIND, HeldoutInputs, J1_KEY,
    RecordsInputs, RenderInputs, SCORES_KIND, SUPPLEMENT_KIND, ScoreRequest, Scorer, SelectInputs,
};
use qd_heads::run::append_row;
use qd_heads::score::SCORES_KIND as ARM_C_SCORES_KIND;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use serde_json::{Value, json};

const EXE: &str = "abababababababababababababababababababababababababababababababab";
const SCORER_SHA: &str = "5151515151515151515151515151515151515151515151515151515151515151";
const COMMIT: &str = "ab12cd34ab12cd34ab12cd34ab12cd34ab12cd34";
const N_LINES: usize = 12;

fn scratch(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("qd-heads-q2-{}-{name}-{nanos}", std::process::id()));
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

fn specs() -> Vec<Spec> {
    synth_career::fixture().unwrap()
}

/// Which slots carry a Sonnet reading on line i.
type Keep = dyn Fn(usize, &str) -> bool;

fn line(i: usize, keep: &Keep) -> String {
    let slots: serde_json::Map<String, Value> = specs()
        .iter()
        .filter(|s| keep(i, &s.slot))
        .map(|s| (s.slot.clone(), json!(s.options[i % s.options.len()])))
        .collect();
    format!(
        "{}\n",
        json!({"posting_key": format!("k{i}"), "task": "career.jd_triage", "split": "val",
               "title": format!("Title {i}"), "location": "Remote",
               "description": format!("posting {i} A B"),
               "readers": [{"model": "s", "tier": "sonnet", "source": "teacher_store", "batch": "b",
                            "seed": 1, "uniform_batch": true, "slots": slots, "lines": 1}],
               "uniform_sample": true, "stratum": "s"})
    )
}

/// The option a val or test line's reading names for a slot (the generator's rule).
fn ref_of(line_no: usize, k: usize) -> usize {
    (line_no - 1) % k
}

fn k_of(slot: &str) -> usize {
    specs()
        .iter()
        .find(|s| s.slot == slot)
        .unwrap()
        .options
        .len()
}

struct World {
    root: PathBuf,
    build: PathBuf,
    j4: PathBuf,
    j2: PathBuf,
    q2: PathBuf,
    reg: PathBuf,
    j1: PathBuf,
    adapters: PathBuf,
    snap: Snapshot,
}

impl World {
    fn select_inputs(&self) -> SelectInputs<'_> {
        SelectInputs {
            build_root: &self.build,
            j2_ledger: &self.j2,
            q2_ledger: &self.q2,
            registration: &self.reg,
            adapters_dir: &self.adapters,
        }
    }
}

fn world(name: &str, keep: &Keep) -> World {
    world_n(name, keep, N_LINES)
}

fn world_n(name: &str, keep: &Keep, n_lines: usize) -> World {
    let root = scratch(name);
    let build = root.join("build");
    let ledger_dir = root.join("ledger");
    let val: String = (0..n_lines).map(|i| line(i, keep)).collect();
    write(&build.join("pairs").join("val.jsonl"), val.as_bytes());
    write(
        &build.join("pairs").join("report.json"),
        json!({"format": "qd-job-pairs.v2",
               "files": {"val.jsonl": {"sha256": sha(&build.join("pairs").join("val.jsonl"))}}})
        .to_string()
        .as_bytes(),
    );
    let held = build.join("heldout").join("pairs");
    let test: String = (0..n_lines).map(|i| line(i, &|_, _| true)).collect();
    write(&held.join("test_time.jsonl"), test.as_bytes());
    write(&held.join("test_employer.jsonl"), test.as_bytes());
    write(&held.join("report.json"), b"{\"format\": \"held\"}\n");
    let sdir = root.join("snapshot");
    write(
        &sdir.join("config.json"),
        br#"{"tie_word_embeddings": true}"#,
    );
    write(&sdir.join("tokenizer.json"), tokenizer_json().as_bytes());
    write(
        &sdir.join("model.safetensors-00001-of-00001.safetensors"),
        b"tiny weights",
    );
    let snap = Snapshot::in_dir(&sdir);

    // The registration: the real file with the base pin swapped for the tiny snapshot's.
    let real = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../")
            .join(q2::REGISTRATION_REL),
    )
    .unwrap();
    let mut reg: Value = serde_json::from_str(&real).unwrap();
    reg["base"]["safetensors_sha256"] = json!(sha(&snap.weights));
    let reg_path = root
        .join("campaign")
        .join("job-model-lora-quick2-preregistered.json");
    write(&reg_path, reg.to_string().as_bytes());
    let reg_sha = sha(&reg_path);
    let j1 = root.join("campaign").join("job-model-preregistered.json");
    write(
        &j1,
        json!({ J1_KEY: {"dated_utc": "2026-11-19"} })
            .to_string()
            .as_bytes(),
    );

    // The J4 ledger (read-only to the arm): features identity, the freeze manifest, arm c's records.
    // Not a LEGACY_UNCHAINED_LEDGERS name: the code under test appends here, and the writers refuse
    // every name in that closed table. The pinned J2 file keeps its name; src reads it by that name.
    let j4 = ledger_dir.join("job-model-j4-fixture.jsonl");
    write(&j4, b"");
    append_row(
        &j4,
        &json!({"kind": "job-model-j4-features-2b", "split": "val",
            "identity": {"weights_sha256": sha(&snap.weights), "config_sha256": sha(&snap.config),
                         "tokenizer_sha256": sha(&snap.tokenizer)}}),
    )
    .unwrap();
    append_row(&j4, &json!({"kind": MANIFEST_KIND, "frozen": []})).unwrap();
    for set in ["test_time", "test_employer"] {
        let mut body = String::new();
        let mut idx = String::new();
        for (row, l) in (1..=n_lines).enumerate() {
            for s in specs() {
                body.push_str(
                    &json!({"row": row, "line": l, "slot": s.slot, "cluster_id": format!("c{l}"),
                        "stratum": "s", "in_b1": false, "reference": ref_of(l, s.options.len()),
                        "batch": null, "seed": null, "reference_uniform_batch": true,
                        "seeds": [{"seed": 0, "top1": 0, "p_raw": 0.5, "p_cal": 0.5, "tie": false}]})
                    .to_string(),
                );
                body.push('\n');
                idx.push_str(&format!("{row}\t{}\n", s.slot));
            }
        }
        let p = build
            .join("heldout")
            .join("scores")
            .join("2b-c")
            .join(set)
            .join("records.jsonl");
        write(&p, body.as_bytes());
        append_row(
            &j4,
            &json!({"kind": ARM_C_SCORES_KIND, "arm": "c", "base": "2b", "set": set,
                "records_path": p, "records_sha256": sha256_hex(body.as_bytes()),
                "row_index_sha256": sha256_hex(idx.as_bytes()), "eval_lines": n_lines}),
        )
        .unwrap();
    }
    // J2: the pinned pairs.
    let j2 = ledger_dir.join("job-model-j2-2026-11-11.jsonl");
    // Written raw: the writers refuse the pinned J2 name, and src reads J2 by that name.
    let j2_row = json!({"kind": "job-model-j2-pairs",
            "report_sha256": sha(&build.join("pairs").join("report.json")),
            "held_report_sha256": sha(&held.join("report.json")),
            "files_heldout": {
                "test_time.jsonl": {"sha256": sha(&held.join("test_time.jsonl"))},
                "test_employer.jsonl": {"sha256": sha(&held.join("test_employer.jsonl"))}}});
    write(&j2, format!("{j2_row}\n").as_bytes());
    // The quick2 ledger: three completed train seeds, three epochs each.
    let q2l = ledger_dir.join("job-model-lora-quick2-fixture.jsonl");
    write(&q2l, b"");
    let adapters = root.join("adapters");
    for seed in q2::SEEDS {
        let mut listed = Vec::new();
        for epoch in q2::EPOCHS {
            let file = format!("adapter-epoch{epoch}.safetensors");
            let p = adapters.join(format!("seed{seed}")).join(&file);
            write(&p, format!("adapter seed {seed} epoch {epoch}").as_bytes());
            listed
                .push(json!({"epoch": epoch, "file": file, "sha256": sha(&p), "step": epoch * 10}));
        }
        append_row(
            &q2l,
            &json!({"kind": q2::TRAIN_KIND, "status": "completed", "rows_scope": "train",
                "seed": seed, "registration": {"sha256": reg_sha},
                "rows_manifest_sha256": "ab".repeat(32), "termination": "steps_exhausted",
                "adapters": listed, "train_wall_s": 100.0}),
        )
        .unwrap();
    }
    World {
        root,
        build,
        j4,
        j2,
        q2: q2l,
        reg: reg_path,
        j1,
        adapters,
        snap,
    }
}

fn q2_lines(w: &World) -> Vec<qd_heads::heldout::LedgerLine> {
    ledger_lines(&w.q2).unwrap()
}

fn drop_kind(ledger: &Path, kind: &str) {
    let text = std::fs::read_to_string(ledger).unwrap();
    let kept: String = text
        .lines()
        .filter(|l| serde_json::from_str::<Value>(l).unwrap()["kind"] != kind)
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(ledger, kept).unwrap();
}

/// A scorer that writes the forward's files from a function of (ordinal, slot, k).
/// (seed, ordinal, slot, k) -> the row's K logits.
type LogitFn = Box<dyn Fn(u64, usize, &str, usize) -> Vec<f32>>;

struct FakeScorer {
    f: LogitFn,
    fail_seed: RefCell<Option<u64>>,
    calls: RefCell<Vec<u64>>,
    scorer_sha: String,
}

impl FakeScorer {
    fn new(f: impl Fn(u64, usize, &str, usize) -> Vec<f32> + 'static) -> FakeScorer {
        FakeScorer {
            f: Box::new(f),
            fail_seed: RefCell::new(None),
            calls: RefCell::new(Vec::new()),
            scorer_sha: SCORER_SHA.to_owned(),
        }
    }

    fn write_forward(&self, rows_dir: &Path, out: &Path, adapter_sha: &str, seed: u64) {
        let manifest = std::fs::read(rows_dir.join("manifest.json")).unwrap();
        let rows: Vec<Value> = std::fs::read_to_string(rows_dir.join("rows.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let ks: Vec<usize> = rows
            .iter()
            .map(|r| r["k"].as_u64().unwrap() as usize)
            .collect();
        let slots: Vec<String> = rows
            .iter()
            .map(|r| r["slot"].as_str().unwrap().to_owned())
            .collect();
        let kmax = *ks.iter().max().unwrap();
        let mut bytes = Vec::new();
        for (i, (&k, task)) in ks.iter().zip(&slots).enumerate() {
            let short = task.strip_prefix("career.jd_").unwrap();
            let mut z = (self.f)(seed, i, short, k);
            z.resize(kmax, f32::NEG_INFINITY);
            for v in z {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::create_dir_all(out).unwrap();
        std::fs::write(out.join("logits.f32"), &bytes).unwrap();
        std::fs::write(
            out.join("index.json"),
            json!({"format": q2::LOGITS_FORMAT, "n": rows.len(), "kmax": kmax, "k": ks,
                "slots": slots, "ordinals": (0..rows.len()).collect::<Vec<_>>(),
                "rows_manifest_sha256": sha256_hex(&manifest), "adapter_sha256": adapter_sha,
                "seed": seed, "dtype": "bf16", "device": "mps"})
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            out.join("env.json"),
            json!({"format": "qd-quick2-score-env.v1", "device": "mps", "dtype": "bf16",
                "fp32_fallback": false, "scorer_sha256": self.scorer_sha, "torch": "2.12.1"})
            .to_string(),
        )
        .unwrap();
    }
}

impl Scorer for FakeScorer {
    fn score(&self, req: &ScoreRequest<'_>) -> Result<(), String> {
        self.calls.borrow_mut().push(req.seed);
        if *self.fail_seed.borrow() == Some(req.seed) {
            return Err(format!("injected death at seed {}", req.seed));
        }
        self.write_forward(req.rows_dir, req.out, req.adapter_sha256, req.seed);
        Ok(())
    }
}

fn render_val(w: &World) -> q2::Rendered {
    let reg = q2::load_registration(&w.reg).unwrap();
    let specs = specs();
    let (lines, src) = q2::val_lines(&w.build, &w.j2, &specs).unwrap();
    let tok = tokenizers::Tokenizer::from_file(&w.snap.tokenizer).unwrap();
    q2::render(
        &RenderInputs {
            set: "val",
            lines: &lines,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &sha(&w.snap.weights),
            tokenizer_json_sha256: &sha(&w.snap.tokenizer),
            source_sha256: &src,
        },
        &q2::set_dir(&w.build, "val"),
    )
    .unwrap()
}

/// Write the nine val forwards with a quality plan: pred = ref when plan(epoch, slot), else option 0.
fn write_val_forwards(w: &World, plan: &dyn Fn(u64, &str) -> bool) {
    let val_dir = q2::set_dir(&w.build, "val");
    let index = q2::read_index(&val_dir).unwrap();
    let lines = q2_lines(w);
    let reg = q2::load_registration(&w.reg).unwrap();
    let (pins, _) = q2::adapter_pins(&lines, &reg, &w.adapters).unwrap();
    for ((seed, epoch), pin) in &pins {
        let index = index.clone();
        let scorer = {
            let plan_slots: BTreeMap<String, bool> =
                ["role_fit", "sponsorship", "work_mode", "seniority"]
                    .iter()
                    .map(|s| (s.to_string(), plan(*epoch, s)))
                    .collect();
            FakeScorer::new(move |_seed, i, slot, k| {
                let pred = if plan_slots[slot] {
                    ref_of(index[i].line, k)
                } else {
                    0
                };
                let mut z = vec![0.0f32; k];
                z[pred] = 5.0;
                z
            })
        };
        scorer.write_forward(
            &val_dir.join("rows"),
            &q2::val_logits_dir(&w.build, *seed, *epoch),
            &pin.sha256,
            *seed,
        );
    }
}

fn freeze(w: &World) -> Result<Value, String> {
    q2::freeze(&FreezeInputs {
        select: &w.select_inputs(),
        scorer_sha256: SCORER_SHA,
        exe_sha256: EXE,
        code_commit: COMMIT,
    })
}

fn all_slots_plan(
    epoch_perfect: &'static [(u64, &'static [&'static str])],
) -> impl Fn(u64, &str) -> bool {
    move |epoch, slot| {
        epoch_perfect
            .iter()
            .any(|(e, slots)| *e == epoch && slots.contains(&slot))
    }
}

fn ready_with(name: &str, keep: &Keep, plan: &dyn Fn(u64, &str) -> bool) -> World {
    ready_n(name, keep, plan, N_LINES, &|_| {})
}

/// A ready world over `n_lines` lines; `install` runs before val is rendered (it may replace the
/// J4 ledger, which the supplement row reads).
fn ready_n(
    name: &str,
    keep: &Keep,
    plan: &dyn Fn(u64, &str) -> bool,
    n_lines: usize,
    install: &dyn Fn(&World),
) -> World {
    let w = world_n(name, keep, n_lines);
    install(&w);
    render_val(&w);
    write_val_forwards(&w, plan);
    freeze(&w).unwrap();
    let row = q2::supplement_row(&q2_lines(&w), &ledger_lines(&w.j4).unwrap(), &w.j1).unwrap();
    append_row(&w.q2, &row).unwrap();
    w
}

fn ready(name: &str) -> World {
    // Epoch 3 wins: it is perfect on three slots, epoch 2 on two, epoch 1 on none.
    ready_with(
        name,
        &|_, _| true,
        &all_slots_plan(&[
            (2, &["role_fit", "sponsorship"]),
            (3, &["role_fit", "sponsorship", "work_mode"]),
        ]),
    )
}

/// A scorer whose logits are a fixed finite function of (seed, ordinal, option).
fn steady() -> FakeScorer {
    FakeScorer::new(|seed, i, _slot, k| {
        (0..k)
            .map(|j| (((i as u64 + 2 * seed + 3 * j as u64) % 7) as f32) * 0.5 + j as f32 * 0.01)
            .collect()
    })
}

fn door_with(w: &World, set: &str, scorer_sha: &str, s: &FakeScorer) -> Result<Value, String> {
    q2::heldout_pass(
        &HeldoutInputs {
            build_root: &w.build,
            j4_ledger: &w.j4,
            j2_ledger: &w.j2,
            q2_ledger: &w.q2,
            registration: &w.reg,
            j1: &w.j1,
            adapters_dir: &w.adapters,
            snapshot: &w.snap,
            set,
            scorer_sha256: scorer_sha,
            exe_sha256: EXE,
            code_commit: COMMIT,
        },
        s,
    )
}

fn door(w: &World, set: &str, s: &FakeScorer) -> Result<Value, String> {
    door_with(w, set, SCORER_SHA, s)
}

fn kinds(w: &World, kind: &str) -> usize {
    q2_lines(w).iter().filter(|l| l.row["kind"] == kind).count()
}

// --- render -------------------------------------------------------------------------------------

#[test]
fn val_rows_are_bare_label_free_and_indexed_and_written_once() {
    let w = world("render", &|_, _| true);
    let r = render_val(&w);
    let dir = q2::set_dir(&w.build, "val");
    assert!(dir.to_string_lossy().contains("/heldout/quick2/val"));
    assert_eq!(r.rows, N_LINES * 4);
    let body = std::fs::read_to_string(dir.join("rows/rows.jsonl")).unwrap();
    let specs = specs();
    let tok = tokenizers::Tokenizer::from_file(&w.snap.tokenizer).unwrap();
    let added = qd_heads::zero_shot::added_ids(&tok);
    let index = q2::read_index(&dir).unwrap();
    assert_eq!(index.len(), r.rows);
    for (n, l) in body.lines().enumerate() {
        let v: Value = serde_json::from_str(l).unwrap();
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            ["i", "ids", "k", "letters", "slot"],
            "no label, no source"
        );
        assert_eq!(v["i"], n);
        let e = &index[n];
        assert_eq!(
            (e.source.as_str(), e.slot.as_str()),
            ("val.jsonl", specs[n / N_LINES].slot.as_str())
        );
        // The ids are the bare context's prompt, not the summary-verified branch's.
        let spec = &specs[n / N_LINES];
        let (ctx, cut) = synth_career::render(
            &format!("Title {}", e.line - 1),
            "Remote",
            &format!("posting {} A B", e.line - 1),
            "",
        );
        let (bare, _) =
            qd_heads::zero_shot::build_prompt_from_context(&tok, &added, spec, &ctx, cut).unwrap();
        assert_eq!(v["ids"], json!(bare.ids));
        let (ctx2, cut2) = synth_career::render(
            &format!("Title {}", e.line - 1),
            "Remote",
            &format!("posting {} A B", e.line - 1),
            "ML infra",
        );
        let (with, _) =
            qd_heads::zero_shot::build_prompt_from_context(&tok, &added, spec, &ctx2, cut2)
                .unwrap();
        assert_ne!(
            v["ids"],
            json!(with.ids),
            "a summary would change the prompt"
        );
    }
    assert!(
        !std::fs::read_to_string(dir.join("index.jsonl"))
            .unwrap()
            .contains("label")
    );
    let m: Value =
        serde_json::from_slice(&std::fs::read(dir.join("rows/manifest.json")).unwrap()).unwrap();
    assert_eq!(m["format"], q2::ROWS_FORMAT);
    assert_eq!(m["registration_sha256"], sha(&w.reg));
    assert_eq!(m["rows_scope"], "eval");
    let mode = std::fs::metadata(dir.join("rows/rows.jsonl"))
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o444);
}

#[test]
fn render_refuses_a_path_without_a_held_out_segment_and_an_existing_output() {
    let w = world("render2", &|_, _| true);
    let reg = q2::load_registration(&w.reg).unwrap();
    let specs = specs();
    let (lines, src) = q2::val_lines(&w.build, &w.j2, &specs).unwrap();
    let tok = tokenizers::Tokenizer::from_file(&w.snap.tokenizer).unwrap();
    let inp = RenderInputs {
        set: "val",
        lines: &lines,
        specs: &specs,
        tok: &tok,
        registration: &reg,
        base_safetensors_sha256: &sha(&w.snap.weights),
        tokenizer_json_sha256: &sha(&w.snap.tokenizer),
        source_sha256: &src,
    };
    let e = q2::render(&inp, &w.root.join("plain").join("val"))
        .err()
        .unwrap();
    assert!(e.contains("no path segment"), "{e}");
    assert!(!w.root.join("plain").exists());
    // A marker before a '..' lands the files outside it.
    let sneaky = w.build.join("heldout").join("..").join("plain").join("val");
    let e = q2::render(&inp, &sneaky).err().unwrap();
    assert!(e.contains("'..' segment"), "{e}");
    assert!(!w.build.join("plain").exists());
    q2::render(&inp, &q2::set_dir(&w.build, "val")).unwrap();
    let e = q2::render(&inp, &q2::set_dir(&w.build, "val"))
        .err()
        .unwrap();
    assert!(e.contains("rendered once"), "{e}");
}

// --- logits ---------------------------------------------------------------------------------------

#[test]
fn a_forward_is_held_to_its_rows_adapter_seed_dtype_size_and_finiteness() {
    let w = ready("logits");
    let dir = q2::set_dir(&w.build, "val");
    let index = q2::read_index(&dir).unwrap();
    let specs = specs();
    let rows_sha = sha(&dir.join("rows/manifest.json"));
    let (pins, _) = q2::adapter_pins(
        &q2_lines(&w),
        &q2::load_registration(&w.reg).unwrap(),
        &w.adapters,
    )
    .unwrap();
    let pin = &pins[&(1, 3)];
    let fwd = q2::val_logits_dir(&w.build, 1, 3);
    let read = |rows: &str, adapter: &str, seed: u64| {
        q2::read_logits(&fwd, rows, adapter, seed, &index, &specs).map(|l| l.rows.len())
    };
    assert_eq!(
        read(&rows_sha, &pin.sha256, 1).unwrap(),
        index.len(),
        "the control reads"
    );
    for (rows, adapter, seed, needle) in [
        (
            "00".repeat(32),
            pin.sha256.clone(),
            1,
            "rows_manifest_sha256",
        ),
        (rows_sha.clone(), "00".repeat(32), 1, "adapter_sha256"),
        (rows_sha.clone(), pin.sha256.clone(), 2, "seed"),
    ] {
        let e = read(&rows, &adapter, seed).unwrap_err();
        assert!(e.contains(needle), "{e}");
    }
    let good = std::fs::read(fwd.join("logits.f32")).unwrap();
    // A NaN among the first K stops; the -inf padding past K does not.
    let mut bad = good.clone();
    bad[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    std::fs::write(fwd.join("logits.f32"), &bad).unwrap();
    let e = read(&rows_sha, &pin.sha256, 1).unwrap_err();
    assert!(e.contains("non-finite letter logit among the first"), "{e}");
    std::fs::write(fwd.join("logits.f32"), &good[..good.len() - 4]).unwrap();
    let e = read(&rows_sha, &pin.sha256, 1).unwrap_err();
    assert!(e.contains("not rows x kmax x 4"), "{e}");
    std::fs::write(fwd.join("logits.f32"), &good).unwrap();
    let idx = std::fs::read_to_string(fwd.join("index.json")).unwrap();
    std::fs::write(fwd.join("index.json"), idx.replace("bf16", "fp32")).unwrap();
    let e = read(&rows_sha, &pin.sha256, 1).unwrap_err();
    assert!(e.contains("dtype is not bf16"), "{e}");
}

// --- adapters -------------------------------------------------------------------------------------

#[test]
fn the_nine_adapters_must_match_the_completed_rows_of_the_three_seeds() {
    let control = world("pins-ok", &|_, _| true);
    let reg = q2::load_registration(&control.reg).unwrap();
    let (pins, manifest) = q2::adapter_pins(&q2_lines(&control), &reg, &control.adapters).unwrap();
    assert_eq!(pins.len(), 9);
    assert_eq!(manifest, "ab".repeat(32));

    type Mutation<'a> = (&'a str, &'a dyn Fn(&World), &'a str);
    let cases: [Mutation<'_>; 5] = [
        (
            "seed",
            &|w| {
                let t = std::fs::read_to_string(&w.q2).unwrap();
                let kept: Vec<&str> = t.lines().filter(|l| !l.contains("\"seed\":1")).collect();
                std::fs::write(&w.q2, kept.join("\n") + "\n").unwrap();
            },
            "0 completed",
        ),
        (
            "dup",
            &|w| {
                let t = std::fs::read_to_string(&w.q2).unwrap();
                let first = t.lines().next().unwrap().to_owned();
                std::fs::write(&w.q2, format!("{t}{first}\n")).unwrap();
            },
            "2 completed",
        ),
        (
            "file",
            &|w| {
                write(
                    &w.adapters.join("seed2/adapter-epoch1.safetensors"),
                    b"changed",
                )
            },
            "hashes to",
        ),
        (
            "missing",
            &|w| std::fs::remove_file(w.adapters.join("seed0/adapter-epoch2.safetensors")).unwrap(),
            "adapter-epoch2",
        ),
        (
            "steps",
            &|w| {
                let t = std::fs::read_to_string(&w.q2).unwrap();
                std::fs::write(&w.q2, t.replacen("steps_exhausted", "wall_clock_cap", 1)).unwrap();
            },
            "did not exhaust",
        ),
    ];
    for (tag, mutate, needle) in cases {
        let w = world(&format!("pins-{tag}"), &|_, _| true);
        mutate(&w);
        let e = q2::adapter_pins(&q2_lines(&w), &reg_of(&w), &w.adapters).unwrap_err();
        assert!(e.contains(needle), "{tag}: {e}");
    }
}

fn reg_of(w: &World) -> q2::Registration {
    q2::load_registration(&w.reg).unwrap()
}

// --- selection ------------------------------------------------------------------------------------

fn cells(f: &dyn Fn(u64, u64, &str) -> f64) -> BTreeMap<(u64, u64, String), f64> {
    let mut m = BTreeMap::new();
    for seed in q2::SEEDS {
        for epoch in q2::EPOCHS {
            for s in ["role_fit", "sponsorship", "work_mode", "seniority"] {
                m.insert((seed, epoch, s.to_owned()), f(seed, epoch, s));
            }
        }
    }
    m
}

fn slot_names() -> Vec<String> {
    ["role_fit", "sponsorship", "work_mode", "seniority"]
        .map(String::from)
        .to_vec()
}

#[test]
fn the_epoch_is_the_argmax_of_the_unweighted_mean_of_twelve_cells_ties_to_the_earlier() {
    let slots = slot_names();
    let by_epoch = |a: f64, b: f64, c: f64| {
        cells(&move |_, e, _| match e {
            1 => a,
            2 => b,
            _ => c,
        })
    };
    assert_eq!(
        q2::select_epoch(&by_epoch(0.1, 0.5, 0.3), &slots)
            .unwrap()
            .0,
        2
    );
    assert_eq!(
        q2::select_epoch(&by_epoch(0.1, 0.3, 0.5), &slots)
            .unwrap()
            .0,
        3
    );
    assert_eq!(
        q2::select_epoch(&by_epoch(0.9, 0.3, 0.5), &slots)
            .unwrap()
            .0,
        1
    );
    // Exact ties go to the earlier epoch.
    assert_eq!(
        q2::select_epoch(&by_epoch(0.4, 0.4, 0.4), &slots)
            .unwrap()
            .0,
        1
    );
    assert_eq!(
        q2::select_epoch(&by_epoch(0.1, 0.4, 0.4), &slots)
            .unwrap()
            .0,
        2
    );
    // The mean is over seed x slot cells with equal weight: one slot's gain counts a quarter.
    let c = cells(&|_, e, s| if e == 3 && s == "seniority" { 1.0 } else { 0.2 });
    let (epoch, means) = q2::select_epoch(&c, &slots).unwrap();
    assert_eq!(epoch, 3);
    assert!((means[&3] - 0.4).abs() < 1e-12 && (means[&1] - 0.2).abs() < 1e-12);
    // A missing or undefined cell refuses rather than counting as zero.
    let mut missing = by_epoch(0.1, 0.2, 0.3);
    missing.remove(&(2, 2, "work_mode".to_owned()));
    assert!(
        q2::select_epoch(&missing, &slots)
            .unwrap_err()
            .contains("no val macro-F1 cell")
    );
    let mut nan = by_epoch(0.1, 0.2, 0.3);
    nan.insert((0, 1, "role_fit".to_owned()), f64::NAN);
    assert!(
        q2::select_epoch(&nan, &slots)
            .unwrap_err()
            .contains("not defined")
    );
}

#[test]
fn selection_is_unweighted_over_cells_not_over_rows() {
    // role_fit has 12 val rows, the other slots 4: epoch 2 is perfect on role_fit only, epoch 3 on
    // sponsorship and work_mode. A row-weighted mean prefers epoch 2; the registered mean, epoch 3.
    let keep = |i: usize, slot: &str| slot == "role_fit" || i < 4;
    let w = world("unweighted", &keep);
    render_val(&w);
    write_val_forwards(
        &w,
        &all_slots_plan(&[(2, &["role_fit"]), (3, &["sponsorship", "work_mode"])]),
    );
    let (sel, val, _) = q2::select(&w.select_inputs()).unwrap();
    let n_role = val.index.iter().filter(|e| e.slot == "role_fit").count();
    let n_other = val.index.iter().filter(|e| e.slot == "sponsorship").count();
    assert_eq!((n_role, n_other), (12, 4));
    assert!(
        n_role > 2 * n_other,
        "the weights differ enough to flip a row-weighted pick"
    );
    assert_eq!(sel.epoch, 3);
    // Independent arithmetic: an all-option-0 cell is 2 n0 / (n + n0) over the options present.
    let base = |slot: &str| {
        let k = k_of(slot);
        let refs: Vec<usize> = val
            .index
            .iter()
            .zip(&val.refs)
            .filter(|(e, _)| e.slot == slot)
            .map(|(_, &r)| r)
            .collect();
        let n0 = refs.iter().filter(|&&r| r == 0).count() as f64;
        let present = (0..k).filter(|o| refs.contains(o)).count() as f64;
        2.0 * n0 / (refs.len() as f64 + n0) / present
    };
    let (b_role, b_sp, b_wm, b_sen) = (
        base("role_fit"),
        base("sponsorship"),
        base("work_mode"),
        base("seniority"),
    );
    let e1 = (b_role + b_sp + b_wm + b_sen) / 4.0;
    let e2 = (1.0 + b_sp + b_wm + b_sen) / 4.0;
    let e3 = (b_role + 1.0 + 1.0 + b_sen) / 4.0;
    for (e, want) in [(1, e1), (2, e2), (3, e3)] {
        assert!(
            (sel.means[&e] - want).abs() < 1e-9,
            "epoch {e}: {} vs {want}",
            sel.means[&e]
        );
    }
    assert!(e3 > e2 && e2 > e1);
}

#[test]
fn identical_epochs_end_to_end_select_the_earliest() {
    let w = world("tie", &|_, _| true);
    render_val(&w);
    write_val_forwards(
        &w,
        &all_slots_plan(&[(2, &["role_fit"]), (3, &["role_fit"])]),
    );
    let (sel, ..) = q2::select(&w.select_inputs()).unwrap();
    assert_eq!(sel.means[&2], sel.means[&3]);
    assert_eq!(sel.epoch, 2);
}

#[test]
fn a_non_finite_val_logit_stops_selection_and_a_missing_forward_refuses() {
    let w = world("nan", &|_, _| true);
    render_val(&w);
    write_val_forwards(&w, &all_slots_plan(&[]));
    let f = q2::val_logits_dir(&w.build, 2, 1).join("logits.f32");
    let mut b = std::fs::read(&f).unwrap();
    b[8..12].copy_from_slice(&f32::INFINITY.to_le_bytes());
    std::fs::write(&f, b).unwrap();
    let e = q2::select(&w.select_inputs()).err().unwrap();
    assert!(e.contains("non-finite letter logit"), "{e}");
    let w = world("missing", &|_, _| true);
    render_val(&w);
    write_val_forwards(&w, &all_slots_plan(&[]));
    std::fs::remove_dir_all(q2::val_logits_dir(&w.build, 0, 2)).unwrap();
    assert!(q2::select(&w.select_inputs()).is_err());
}

// --- freeze and supplement --------------------------------------------------------------------------

#[test]
fn the_frozen_row_is_written_once_and_names_the_selection_adapters_and_temperatures() {
    let w = ready("freeze");
    let lines = q2_lines(&w);
    let f = lines.iter().find(|l| l.row["kind"] == FROZEN_KIND).unwrap();
    let (pins, _) = q2::adapter_pins(&lines, &reg_of(&w), &w.adapters).unwrap();
    assert_eq!(f.row["epoch"], 3);
    assert_eq!(f.row["adapters"].as_array().unwrap().len(), 3);
    for a in f.row["adapters"].as_array().unwrap() {
        assert_eq!(
            a["sha256"],
            pins[&(a["seed"].as_u64().unwrap(), 3)].sha256.as_str()
        );
    }
    assert_eq!(f.row["all_adapters"].as_array().unwrap().len(), 9);
    assert_eq!(f.row["val_forwards"].as_array().unwrap().len(), 9);
    assert_eq!(f.row["cells"].as_array().unwrap().len(), 36);
    for seed in ["0", "1", "2"] {
        for slot in ["role_fit", "sponsorship", "work_mode", "seniority"] {
            assert!(f.row["temperatures"][seed][slot]["beta"].as_f64().unwrap() > 0.0);
        }
    }
    assert_eq!(f.row["scorer_sha256"], SCORER_SHA);
    assert_eq!(f.row["quick"], true);
    assert_eq!(f.row["registration"]["sha256"], sha(&w.reg));
    let report = q2::set_dir(&w.build, "val").join("report.json");
    assert_eq!(f.row["report_sha256"], sha(&report).as_str());
    assert!(
        std::fs::read_to_string(&report)
            .unwrap()
            .contains("precision_unattainable_on_val")
    );
    let e = freeze(&w).unwrap_err();
    assert!(e.contains("written once"), "{e}");
}

#[test]
fn freeze_refuses_forwards_from_mixed_environments_or_another_scorer() {
    let w = world("env", &|_, _| true);
    render_val(&w);
    write_val_forwards(&w, &all_slots_plan(&[]));
    let env = q2::val_logits_dir(&w.build, 1, 2).join("env.json");
    let mixed = std::fs::read_to_string(&env)
        .unwrap()
        .replace("2.12.1", "2.13.0");
    std::fs::write(&env, mixed).unwrap();
    assert!(
        freeze(&w)
            .unwrap_err()
            .contains("different scorer environments")
    );
    let w = world("env2", &|_, _| true);
    render_val(&w);
    write_val_forwards(&w, &all_slots_plan(&[]));
    let e = q2::freeze(&FreezeInputs {
        select: &w.select_inputs(),
        scorer_sha256: &"77".repeat(32),
        exe_sha256: EXE,
        code_commit: COMMIT,
    })
    .unwrap_err();
    assert!(e.contains("not run by this scorer file"), "{e}");
    assert_eq!(kinds(&w, FROZEN_KIND), 0);
}

#[test]
fn the_supplement_needs_the_j1_key_and_a_frozen_row_and_is_written_once() {
    let w = world("supp", &|_, _| true);
    let j4 = ledger_lines(&w.j4).unwrap();
    let e = q2::supplement_row(&q2_lines(&w), &j4, &w.j1).unwrap_err();
    assert!(e.contains("frozen row"), "{e}");
    render_val(&w);
    write_val_forwards(&w, &all_slots_plan(&[]));
    freeze(&w).unwrap();
    write(&w.j1, b"{}");
    let e = q2::supplement_row(&q2_lines(&w), &j4, &w.j1).unwrap_err();
    assert!(e.contains(J1_KEY), "{e}");
    write(&w.j1, json!({ J1_KEY: {} }).to_string().as_bytes());
    let row = q2::supplement_row(&q2_lines(&w), &j4, &w.j1).unwrap();
    let frozen = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == FROZEN_KIND)
        .unwrap();
    assert_eq!(row["frozen_line_sha256"], frozen.sha256.as_str());
    assert_eq!(row["admits"], json!([ARM]));
    append_row(&w.q2, &row).unwrap();
    let e = q2::supplement_row(&q2_lines(&w), &j4, &w.j1).unwrap_err();
    assert!(e.contains("written once"), "{e}");
    let j4_no_manifest = {
        drop_kind(&w.j4, MANIFEST_KIND);
        ledger_lines(&w.j4).unwrap()
    };
    drop_kind(&w.q2, SUPPLEMENT_KIND);
    assert!(
        q2::supplement_row(&q2_lines(&w), &j4_no_manifest, &w.j1)
            .unwrap_err()
            .contains("manifest")
    );
}

// --- the held-out door --------------------------------------------------------------------------

#[test]
fn one_read_per_test_set_renders_scores_the_three_selected_adapters_and_refuses_a_second() {
    let w = ready("door");
    let s = steady();
    let row = door(&w, "test_time", &s).unwrap();
    assert_eq!(row["kind"], HELDOUT_KIND);
    assert_eq!(row["epoch"], 3);
    assert_eq!(row["rows"], N_LINES * 4);
    assert_eq!(
        *s.calls.borrow(),
        [0, 1, 2],
        "the three selected adapters, in seed order"
    );
    let dir = q2::set_dir(&w.build, "test_time");
    for seed in 0..3 {
        assert!(dir.join(format!("logits/seed{seed}/logits.f32")).exists());
    }
    assert!(dir.join("rows/rows.jsonl").exists() && dir.join("index.jsonl").exists());
    assert!(!dir.with_file_name("test_time.partial").exists());
    let rows = std::fs::read_to_string(dir.join("rows/rows.jsonl")).unwrap();
    assert!(!rows.contains("label") && !rows.contains("reference"));
    let frozen = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == FROZEN_KIND)
        .unwrap();
    assert_eq!(row["frozen_line_sha256"], frozen.sha256.as_str());
    for f in row["forwards"].as_array().unwrap() {
        let seed = f["seed"].as_u64().unwrap();
        assert_eq!(
            f["adapter_sha256"],
            frozen.row["adapters"][seed as usize]["sha256"]
        );
    }
    let again = door(&w, "test_time", &steady()).unwrap_err();
    assert!(again.contains("read once"), "{again}");
    // The other set reads separately; heldout_owner and val are not sets.
    door(&w, "test_employer", &steady()).unwrap();
    for bad in ["heldout_owner", "val"] {
        let e = door(&w, bad, &steady()).unwrap_err();
        assert!(e.contains("test_time or test_employer"), "{bad}: {e}");
    }
}

fn refusal(tag: &str, mutate: &dyn Fn(&World), needle: &str) {
    // The control reads; the same world with one precondition removed refuses with that reason.
    let control = ready(&format!("{tag}-ok"));
    door(&control, "test_time", &steady()).unwrap();
    let w = ready(tag);
    mutate(&w);
    let reads_before = kinds(&w, HELDOUT_KIND);
    let s = steady();
    let e = door(&w, "test_time", &s).unwrap_err();
    assert!(e.contains(needle), "{tag}: {e}");
    assert!(s.calls.borrow().is_empty(), "{tag}: no forward ran");
    assert!(
        !q2::set_dir(&w.build, "test_time").join("logits").exists(),
        "{tag}: no output"
    );
    assert_eq!(
        kinds(&w, HELDOUT_KIND),
        reads_before,
        "{tag}: no read row was added"
    );
}

#[test]
fn the_door_refuses_without_each_precondition() {
    refusal("nokey", &|w| write(&w.j1, b"{}"), J1_KEY);
    refusal(
        "noman",
        &|w| drop_kind(&w.j4, MANIFEST_KIND),
        "need the manifest",
    );
    refusal(
        "nofrozen",
        &|w| drop_kind(&w.q2, FROZEN_KIND),
        "needs the frozen row",
    );
    refusal(
        "nosupp",
        &|w| drop_kind(&w.q2, SUPPLEMENT_KIND),
        "needs the supplement row",
    );
    refusal(
        "othersupp",
        &|w| {
            drop_kind(&w.q2, SUPPLEMENT_KIND);
            append_row(
                &w.q2,
                &json!({"kind": SUPPLEMENT_KIND, "frozen_line_sha256": "00".repeat(32),
                        "manifest_line_sha256": "00".repeat(32), "sets": ["test_time"]}),
            )
            .unwrap();
        },
        "does not name this frozen row",
    );
    refusal(
        "setnotnamed",
        &|w| {
            let t = std::fs::read_to_string(&w.q2).unwrap();
            std::fs::write(
                &w.q2,
                t.replace(
                    "\"sets\":[\"test_time\",\"test_employer\"]",
                    "\"sets\":[\"test_employer\"]",
                ),
            )
            .unwrap();
        },
        "does not name this frozen row",
    );
    refusal(
        "regchanged",
        &|w| {
            write(
                &w.reg,
                &[std::fs::read(&w.reg).unwrap(), b" ".to_vec()].concat(),
            )
        },
        "another registration file",
    );
    refusal(
        "twodeaths",
        &|w| {
            for n in 1..=2 {
                append_row(
                    &w.q2,
                    &json!({"kind": DEATH_KIND, "set": "test_time", "death": n}),
                )
                .unwrap();
            }
        },
        "val-only",
    );
    refusal(
        "readrow",
        &|w| {
            append_row(&w.q2, &json!({"kind": HELDOUT_KIND, "set": "test_time"})).unwrap();
        },
        "read once",
    );
    refusal(
        "outexists",
        &|w| std::fs::create_dir_all(q2::set_dir(&w.build, "test_time")).unwrap(),
        "one read per test set",
    );
    refusal(
        "partialexists",
        &|w| {
            std::fs::create_dir_all(
                q2::set_dir(&w.build, "test_time").with_file_name("test_time.partial"),
            )
            .unwrap()
        },
        "interrupted",
    );
    refusal(
        "adapter",
        &|w| {
            write(
                &w.adapters.join("seed1/adapter-epoch3.safetensors"),
                b"swapped",
            )
        },
        "hashes to",
    );
    refusal(
        "snapshot",
        &|w| write(&w.snap.tokenizer, b"{}"),
        "tokenizer_sha256",
    );
}

#[test]
fn a_scorer_file_that_is_not_the_frozen_rows_refuses() {
    let w = ready("scorersha");
    let s = steady();
    let e = door_with(&w, "test_time", &"99".repeat(32), &s).unwrap_err();
    assert!(e.contains("another scorer file"), "{e}");
    assert!(s.calls.borrow().is_empty());
}

#[test]
fn a_forward_that_dies_leaves_no_partial_read_and_a_second_death_makes_the_arm_val_only() {
    let w = ready("death");
    let s = steady();
    *s.fail_seed.borrow_mut() = Some(1);
    let e = door(&w, "test_time", &s).unwrap_err();
    assert!(e.contains("forward died (1 of 2)"), "{e}");
    assert_eq!(
        *s.calls.borrow(),
        [0, 1],
        "all or nothing: seed 2 never ran"
    );
    let dir = q2::set_dir(&w.build, "test_time");
    assert!(!dir.exists() && !dir.with_file_name("test_time.partial").exists());
    assert!(
        dir.with_file_name("test_time.dead-1").exists(),
        "the partial is moved aside, not deleted"
    );
    assert_eq!(
        (kinds(&w, DEATH_KIND), kinds(&w, HELDOUT_KIND)),
        (1, 0),
        "a death is not a read"
    );
    // One identical retry is allowed ...
    let s2 = steady();
    *s2.fail_seed.borrow_mut() = Some(2);
    let e = door(&w, "test_time", &s2).unwrap_err();
    assert!(e.contains("forward died (2 of 2)"), "{e}");
    assert!(dir.with_file_name("test_time.dead-2").exists());
    // ... and the third attempt is refused before any forward.
    let s3 = steady();
    let e = door(&w, "test_time", &s3).unwrap_err();
    assert!(e.contains("val-only"), "{e}");
    assert!(s3.calls.borrow().is_empty());
    // The other set is unaffected.
    door(&w, "test_employer", &steady()).unwrap();
}

#[test]
fn a_death_then_one_identical_retry_reads_once() {
    let w = ready("retry");
    let s = steady();
    *s.fail_seed.borrow_mut() = Some(0);
    door(&w, "test_time", &s).unwrap_err();
    let row = door(&w, "test_time", &steady()).unwrap();
    assert_eq!(row["kind"], HELDOUT_KIND);
    assert_eq!((kinds(&w, DEATH_KIND), kinds(&w, HELDOUT_KIND)), (1, 1));
}

#[test]
fn a_forward_from_another_environment_or_with_a_non_finite_logit_is_a_death_not_a_read() {
    let w = ready("badforward");
    let mut other = steady();
    other.scorer_sha = "88".repeat(32);
    let e = door(&w, "test_time", &other).unwrap_err();
    assert!(e.contains("environment is not the frozen row's"), "{e}");
    assert_eq!(kinds(&w, HELDOUT_KIND), 0);
    let nan = FakeScorer::new(|_, i, _, k| {
        let mut z = vec![1.0f32; k];
        if i == 3 {
            z[0] = f32::NAN;
        }
        z
    });
    let e = door(&w, "test_time", &nan).unwrap_err();
    assert!(e.contains("non-finite letter logit"), "{e}");
    assert_eq!((kinds(&w, DEATH_KIND), kinds(&w, HELDOUT_KIND)), (2, 0));
}

// --- the join -----------------------------------------------------------------------------------

fn records(w: &World, set: &str) -> Result<Value, String> {
    q2::records_pass(&RecordsInputs {
        build_root: &w.build,
        j4_ledger: &w.j4,
        q2_ledger: &w.q2,
        set,
        exe_sha256: EXE,
        code_commit: COMMIT,
    })
}

fn rewrite_row(ledger: &Path, kind: &str, set: &str, f: &dyn Fn(&mut Value)) {
    let text = std::fs::read_to_string(ledger).unwrap();
    let out: String = text
        .lines()
        .map(|l| {
            let mut v: Value = serde_json::from_str(l).unwrap();
            if v["kind"] == kind && v["set"] == set {
                f(&mut v);
            }
            format!("{v}\n")
        })
        .collect();
    std::fs::write(ledger, out).unwrap();
}

#[test]
fn the_join_maps_ordinals_through_the_index_and_carries_arm_cs_row_fields() {
    let w = ready("join");
    door(&w, "test_time", &steady()).unwrap();
    let row = records(&w, "test_time").unwrap();
    assert_eq!(row["kind"], SCORES_KIND);
    assert_eq!(row["records"], N_LINES * 4);
    let path = q2::records_dir(&w.build, "test_time").join("records.jsonl");
    let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o400);
    let index = q2::read_index(&q2::set_dir(&w.build, "test_time")).unwrap();
    let frozen = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == FROZEN_KIND)
        .unwrap();
    let s = steady();
    let body = std::fs::read_to_string(&path).unwrap();
    for l in body.lines() {
        let v: Value = serde_json::from_str(l).unwrap();
        let (line_no, slot) = (
            v["line"].as_u64().unwrap() as usize,
            v["slot"].as_str().unwrap(),
        );
        assert_eq!(
            v["cluster_id"],
            format!("c{line_no}"),
            "arm c's fields carried"
        );
        let i = index
            .iter()
            .position(|e| e.line == line_no && e.slot == slot)
            .unwrap();
        let seeds = v["seeds"].as_array().unwrap();
        assert_eq!(seeds.len(), 3);
        for sd in seeds {
            let seed = sd["seed"].as_u64().unwrap();
            let z = (s.f)(seed, i, slot, k_of(slot));
            let top1 = z
                .iter()
                .enumerate()
                .fold(0, |b, (j, v)| if *v > z[b] { j } else { b });
            assert_eq!(sd["top1"], top1, "line {line_no} {slot} seed {seed}");
            let beta = frozen.row["temperatures"][seed.to_string()][slot]["beta"]
                .as_f64()
                .unwrap();
            assert!(beta > 0.0 && sd["p_cal"].as_f64().unwrap() > 0.0);
        }
    }
    let again = records(&w, "test_time").unwrap_err();
    assert!(again.contains("joined once"), "{again}");
}

#[test]
fn the_join_refuses_without_the_read_and_what_does_not_match() {
    let w = ready("join0");
    assert!(
        records(&w, "test_time")
            .unwrap_err()
            .contains("exactly one is required")
    );
    door(&w, "test_time", &steady()).unwrap();
    // The control joins on a copy of the world's state; each mutation below is a fresh world.
    for (tag, needle) in [
        ("index", "differs from its logits row"),
        ("armc", "differ from their scores row"),
        ("pairs", "exactly the (line, slot) set"),
    ] {
        let w = ready(&format!("join-{tag}"));
        door(&w, "test_time", &steady()).unwrap();
        match tag {
            "index" => {
                let p = q2::set_dir(&w.build, "test_time").join("index.jsonl");
                std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
                let t = std::fs::read_to_string(&p).unwrap();
                std::fs::write(&p, t.replacen("\"line\":1,", "\"line\":2,", 1)).unwrap();
            }
            "armc" => {
                let c = ledger_lines(&w.j4)
                    .unwrap()
                    .into_iter()
                    .find(|l| l.row["kind"] == ARM_C_SCORES_KIND && l.row["set"] == "test_time")
                    .unwrap();
                let p = PathBuf::from(c.row["records_path"].as_str().unwrap());
                let t = std::fs::read_to_string(&p).unwrap();
                std::fs::write(&p, t.replacen("\"stratum\":\"s\"", "\"stratum\":\"t\"", 1))
                    .unwrap();
            }
            _ => {
                // Arm c's records lose one (line, slot): rewrite its file and both hashes.
                let c = ledger_lines(&w.j4)
                    .unwrap()
                    .into_iter()
                    .find(|l| l.row["kind"] == ARM_C_SCORES_KIND && l.row["set"] == "test_time")
                    .unwrap();
                let p = PathBuf::from(c.row["records_path"].as_str().unwrap());
                let t = std::fs::read_to_string(&p).unwrap();
                let kept: Vec<&str> = t.lines().skip(1).collect();
                let body = kept.join("\n") + "\n";
                std::fs::write(&p, &body).unwrap();
                let idx: String = kept
                    .iter()
                    .map(|l| {
                        let v: Value = serde_json::from_str(l).unwrap();
                        format!("{}\t{}\n", v["row"], v["slot"].as_str().unwrap())
                    })
                    .collect();
                rewrite_row(&w.j4, ARM_C_SCORES_KIND, "test_time", &|v| {
                    if v["arm"] == "c" {
                        v["records_sha256"] = json!(sha256_hex(body.as_bytes()));
                        v["row_index_sha256"] = json!(sha256_hex(idx.as_bytes()));
                    }
                });
            }
        }
        let e = records(&w, "test_time").unwrap_err();
        assert!(e.contains(needle), "{tag}: {e}");
        assert_eq!(kinds(&w, SCORES_KIND), 0);
    }
}

// --- the report ---------------------------------------------------------------------------------

#[test]
fn the_report_is_written_once_and_needs_the_frozen_row_and_both_sets_records() {
    let w = ready("report");
    let report = |w: &World| q2::report_row(&w.j4, &w.q2, &w.build, EXE, COMMIT);
    let e = report(&w).unwrap_err();
    assert!(e.contains("exactly one is required"), "{e}");
    append_row(&w.q2, &json!({"kind": q2::REPORT_KIND})).unwrap();
    assert!(report(&w).unwrap_err().contains("written once"));
    drop_kind(&w.q2, q2::REPORT_KIND);
    drop_kind(&w.q2, FROZEN_KIND);
    assert!(report(&w).unwrap_err().contains("exactly one is required"));
}

#[test]
fn the_reading_is_one_way() {
    let above = json!({"status": "evaluated", "a_better_beyond_floor": true});
    let within = json!({"status": "evaluated", "a_better_beyond_floor": false, "a_worse_beyond_floor": false});
    let worse = json!({"status": "evaluated", "a_better_beyond_floor": false, "a_worse_beyond_floor": true});
    let undecided = json!({"status": "underpowered", "a_better_beyond_floor": true});
    assert_eq!(qd_heads::binn_heldout::one_way(&above), "above");
    for c in [within, worse, undecided] {
        assert_eq!(qd_heads::binn_heldout::one_way(&c), "not shown");
    }
}

// --- the report over a synthetic J4 world -----------------------------------------------------------

const J4_LINES: usize = 40;

fn j4_row_fields(
    set: &str,
    i: usize,
    slot: &str,
    reference: usize,
) -> serde_json::Map<String, Value> {
    let stratum = if set == "test_time" {
        if i.is_multiple_of(2) {
            "known_employer"
        } else {
            "new_employer"
        }
    } else {
        "test_employer"
    };
    json!({"row": i, "line": i + 1, "slot": slot,
        "cluster_id": sha256_hex(format!("{set}-{}", i / 2).as_bytes()),
        "stratum": stratum, "in_b1": i.is_multiple_of(4), "reference": reference,
        "batch": "b", "seed": 1, "reference_uniform_batch": true})
    .as_object()
    .unwrap()
    .clone()
}

fn j4_reference(spec: &Spec, i: usize) -> usize {
    (i * 7 + 3) % spec.options.len()
}

/// A J4 arm's records: a seed is right unless (i + seed) % q == 0; q == 0 is always right.
fn j4_arm_records(set: &str, q: usize, seeds: usize) -> String {
    let mut out = String::new();
    for i in 0..J4_LINES {
        for s in specs() {
            let r = j4_reference(&s, i);
            let mut m = j4_row_fields(set, i, &s.slot, r);
            let sv: Vec<Value> = (0..seeds)
                .map(|k| {
                    let right = q == 0 || !(i + k).is_multiple_of(q);
                    let top1 = if right { r } else { (r + 1) % s.options.len() };
                    let p = 0.5 + 0.4 * (((i * 13) % 10) as f64 / 10.0);
                    json!({"seed": k, "top1": top1, "p_raw": p, "p_cal": p * 0.95, "tie": false})
                })
                .collect();
            m.insert("seeds".into(), json!(sv));
            out.push_str(&Value::Object(m).to_string());
            out.push('\n');
        }
    }
    out
}

fn j4_comparator_records(set: &str) -> String {
    let mut out = String::new();
    for i in 0..J4_LINES {
        for s in specs() {
            let r = j4_reference(&s, i);
            let mut m = j4_row_fields(set, i, &s.slot, r);
            m.insert(
                "d1".into(),
                if i == 5 {
                    json!("ambiguous")
                } else {
                    json!((r + i % 2) % s.options.len())
                },
            );
            m.insert(
                "haiku".into(),
                if i % 7 == 0 {
                    json!("uncovered")
                } else {
                    json!(r)
                },
            );
            out.push_str(&Value::Object(m).to_string());
            out.push('\n');
        }
    }
    out
}

fn unattainable(spec: &Spec) -> Value {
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
}

/// Replace the world's J4 ledger with the decisions' synthetic J4 world (heads, arm a, arm d, arm
/// c and the comparators over 40 lines) plus the features identity the door reads. Arm records
/// share one row index, so one real row_index_sha256 stands for every arm.
fn install_j4_world(w: &World, arm_q: &dyn Fn(&str) -> usize) {
    let specs = specs();
    let mut lines: Vec<Value> = Vec::new();
    let mut frozen: Vec<Value> = Vec::new();
    let heads = [
        "c",
        "c_prime",
        "c_double_prime",
        "c_synth",
        "matched_rows_control",
    ];
    for base in ["0.8b", "2b"] {
        for arm in heads {
            let mut slots = Vec::new();
            for s in &specs {
                let rep = w
                    .build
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
                lines.push(sel);
                slots.push(json!({"slot": s.slot, "selection_line_sha256": sel_sha,
                    "thresholds_report_path": rep, "thresholds_report_sha256": sha256_hex(body.as_bytes()),
                    "seeds": [{"seed": 0}, {"seed": 1}, {"seed": 2}]}));
            }
            let f = json!({"kind": qd_heads::heldout::head_frozen_kind(base), "arm": arm, "base": base, "slots": slots});
            frozen.push(
                json!({"kind": qd_heads::heldout::head_frozen_kind(base), "arm": arm,
                "base": base, "line_sha256": sha256_hex(f.to_string().as_bytes())}),
            );
            lines.push(f);
        }
    }
    let slots_th: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| (s.slot.clone(), json!({"thresholds": unattainable(s)})))
        .collect();
    for (kind, dir, field) in [
        (
            qd_heads::floors::FROZEN_KIND,
            w.build.join("arm-a").join("val"),
            "report_sha256",
        ),
        (
            qd_heads::zero_shot::FROZEN_KIND,
            w.build.join("arm-d").join("2b").join("val"),
            "thresholds_report_sha256",
        ),
    ] {
        let body = json!({"slots": slots_th}).to_string();
        write(&dir.join("report.json"), body.as_bytes());
        let mut f = json!({"kind": kind, "context_branch": "bare_unverified"});
        f[field] = json!(sha256_hex(body.as_bytes()));
        frozen.push(json!({"kind": kind, "line_sha256": sha256_hex(f.to_string().as_bytes())}));
        lines.push(f);
    }
    lines.push(json!({"kind": MANIFEST_KIND, "frozen": frozen}));
    let mut labels: Vec<(String, Value, String, usize)> = Vec::new();
    for base in ["0.8b", "2b"] {
        for arm in heads {
            labels.push((format!("{base}/{arm}"), json!(base), arm.to_owned(), 3));
        }
    }
    labels.push(("a".into(), Value::Null, "a".into(), 1));
    labels.push(("2b/d".into(), json!("2b"), "d".into(), 1));
    for set in ["test_time", "test_employer"] {
        let scores = w.build.join("heldout").join("scores");
        let comp = j4_comparator_records(set);
        let mut idx = String::new();
        for i in 0..J4_LINES {
            for s in &specs {
                idx.push_str(&format!("{i}\t{}\n", s.slot));
            }
        }
        let idx_sha = sha256_hex(idx.as_bytes());
        let p = scores.join("comparators").join(set).join("records.jsonl");
        write(&p, comp.as_bytes());
        lines.push(
            json!({"kind": qd_heads::score::COMPARATORS_KIND, "arm": "comparators",
            "base": null, "set": set, "records_path": p,
            "records_sha256": sha256_hex(comp.as_bytes()), "row_index_sha256": idx_sha,
            "binary_sha256": "step3"}),
        );
        for (label, base, arm, seeds) in &labels {
            let body = j4_arm_records(set, arm_q(label), *seeds);
            let p = scores
                .join(label.replace('/', "-"))
                .join(set)
                .join("records.jsonl");
            write(&p, body.as_bytes());
            lines.push(
                json!({"kind": ARM_C_SCORES_KIND, "arm": arm, "base": base, "set": set,
                "records_path": p, "records_sha256": sha256_hex(body.as_bytes()),
                "row_index_sha256": idx_sha, "eval_lines": J4_LINES, "binary_sha256": "step3"}),
            );
        }
    }
    lines.push(json!({"kind": "job-model-j4-features-2b", "split": "val",
        "identity": {"weights_sha256": sha(&w.snap.weights), "config_sha256": sha(&w.snap.config),
                     "tokenizer_sha256": sha(&w.snap.tokenizer)}}));
    let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
    std::fs::write(&w.j4, text).unwrap();
}

#[test]
fn the_report_compares_beside_arm_c_and_arm_d_one_way_with_the_prompt_mismatch_labelled() {
    let plan = all_slots_plan(&[(3, &["role_fit", "sponsorship", "work_mode", "seniority"])]);
    // Arm c's 2B records and arm d's are right except on every 3rd and 5th line, per seed: this
    // arm's logits (the steady fake) are an arbitrary classifier, so no reading is fixed in
    // advance; the test asserts the report's structure and that every reading is one-way.
    let w = ready_n("report-full", &|_, _| true, &plan, J4_LINES, &|w| {
        install_j4_world(w, &|label| if label == "2b/c" { 3 } else { 5 })
    });
    for set in ["test_time", "test_employer"] {
        door(&w, set, &steady()).unwrap();
        records(&w, set).unwrap();
    }
    let row = q2::report_row(&w.j4, &w.q2, &w.build, EXE, COMMIT).unwrap();
    assert_eq!(row["kind"], q2::REPORT_KIND);
    let primary = row["primary"].as_array().unwrap();
    // 4 slots x 2 test cells x 2 metrics x 2 comparators.
    assert_eq!(primary.len(), 4 * 2 * 2 * 2);
    for p in primary {
        assert!(
            ["above", "not shown"].contains(&p["reading"].as_str().unwrap()),
            "{p}"
        );
        assert!(["2b/c", "2b/d"].contains(&p["against"].as_str().unwrap()));
        assert!(p["comparison"]["status"].is_string());
        assert_eq!(
            p["comparison"]["b"], p["against"],
            "the comparison reads this arm against it"
        );
    }
    let against: std::collections::BTreeSet<&str> = primary
        .iter()
        .map(|p| p["against"].as_str().unwrap())
        .collect();
    assert_eq!(against.len(), 2);
    let labels = row["labels"].to_string();
    for needle in [
        "bare prompt",
        "bare_unverified",
        "summary prompt",
        "role_fit labels were read under the summary",
        "position bias",
        "raw",
        "redacted",
        "does not bound real postings",
        "never worse",
    ] {
        assert!(labels.contains(needle), "labels lack {needle:?}: {labels}");
    }
    assert!(
        row["quick"] == true && row["label"].is_string(),
        "the registration's label and quick (rule 8) ride on the row"
    );
    let frozen = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == FROZEN_KIND)
        .unwrap();
    assert_eq!(row["frozen_line_sha256"], frozen.sha256.as_str());
    // The returned row is the line as written, chain link included; a second copy of it goes
    // back through the chained writer, which sets its own link.
    let mut again = row.clone();
    again.as_object_mut().unwrap().remove("prev_row_hash");
    append_row(&w.q2, &again).unwrap();
    let e = q2::report_row(&w.j4, &w.q2, &w.build, EXE, COMMIT).unwrap_err();
    assert!(e.contains("written once"), "{e}");
}

// --- the 2026-11-22 departure: test_employer capped, test_time declared not run ------------------
// AUDIT/job-model-2026-11-09/owner-ruling-2026-11-22-quick2-heldout.md (Fable under the owner's
// "Ask fable"): the door passes --wall-clock-cap-s 14400 for test_employer only, rows record the
// cap, a set with a death can be declared not run, the door refuses a declared set and the report
// reads the sets that were read.

const NOT_RUN: &str = "job-model-lora-quick2-heldout-not-run";
const RULING: &str = "owner-ruling-2026-11-22-quick2-heldout.md";

/// A not-run row as the not-run command writes it (literal, so this file compiles without it).
fn declare_not_run(w: &World, set: &str) {
    let frozen = q2_lines(w)
        .into_iter()
        .find(|l| l.row["kind"] == FROZEN_KIND)
        .unwrap();
    let deaths = kinds_in_set(w, DEATH_KIND, set);
    append_row(
        &w.q2,
        &json!({"kind": NOT_RUN, "arm": ARM, "set": set, "deaths": deaths, "of": 2,
            "frozen_line_sha256": frozen.sha256, "reason": "retry not taken",
            "ruling": {"path": RULING, "sha256": "77".repeat(32)}}),
    )
    .unwrap();
}

fn kinds_in_set(w: &World, kind: &str, set: &str) -> usize {
    q2_lines(w)
        .iter()
        .filter(|l| l.row["kind"] == kind && l.row["set"] == set)
        .count()
}

fn die_once(w: &World, set: &str) {
    let s = steady();
    *s.fail_seed.borrow_mut() = Some(0);
    door(w, set, &s).unwrap_err();
}

#[test]
fn the_process_scorer_passes_the_four_hour_cap_for_test_employer_only() {
    for set in ["test_employer", "test_time"] {
        let w = ready(&format!("cap-argv-{set}"));
        let argv = w.root.join("argv.txt");
        let stub = w.root.join("python-stub.sh");
        write(
            &stub,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" >> '{}'\nexit 1\n",
                argv.display()
            )
            .as_bytes(),
        );
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        let ps = q2::ProcessScorer {
            python: stub,
            script: w.root.join("job_lora_score.py"),
            registration: w.reg.clone(),
            base: w.root.join("base"),
        };
        let e = q2::heldout_pass(
            &HeldoutInputs {
                build_root: &w.build,
                j4_ledger: &w.j4,
                j2_ledger: &w.j2,
                q2_ledger: &w.q2,
                registration: &w.reg,
                j1: &w.j1,
                adapters_dir: &w.adapters,
                snapshot: &w.snap,
                set,
                scorer_sha256: SCORER_SHA,
                exe_sha256: EXE,
                code_commit: COMMIT,
            },
            &ps,
        )
        .unwrap_err();
        assert!(e.contains("forward died (1 of 2)"), "{e}");
        let args: Vec<String> = std::fs::read_to_string(&argv)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        let at = args.iter().position(|a| a == "--wall-clock-cap-s");
        let at = at.unwrap_or_else(|| panic!("no cap flag for {set}: {args:?}"));
        assert_eq!(args[at + 1], "14400", "{args:?}");
    }
}

#[test]
fn held_out_and_death_rows_record_the_cap_and_the_departure() {
    let w = ready("cap-rows");
    let emp = door(&w, "test_employer", &steady()).unwrap();
    assert_eq!(emp["wall_clock_cap_s"], 14400, "{emp}");
    assert_eq!(
        emp["total_wall_budget_s"],
        q2::TEST_EMPLOYER_BUDGET_S,
        "{emp}"
    );
    assert!(
        emp["departure"]
            .as_str()
            .is_some_and(|d| d.contains(RULING)),
        "{emp}"
    );
    let time = door(&w, "test_time", &steady()).unwrap();
    assert_eq!(time["wall_clock_cap_s"], 14400, "{time}");
    assert_eq!(
        time["total_wall_budget_s"],
        q2::TEST_TIME_BUDGET_S,
        "{time}"
    );
    assert!(
        time["departure"]
            .as_str()
            .is_some_and(|d| d.contains(RULING)),
        "{time}"
    );

    let w = ready("cap-death");
    die_once(&w, "test_employer");
    let death = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == DEATH_KIND)
        .unwrap()
        .row;
    assert_eq!(death["wall_clock_cap_s"], 14400, "{death}");
    assert!(
        death["departure"]
            .as_str()
            .is_some_and(|d| d.contains(RULING)),
        "{death}"
    );
}

#[test]
fn the_door_refuses_a_set_declared_not_run_before_any_forward() {
    let w = ready("declared");
    die_once(&w, "test_time");
    declare_not_run(&w, "test_time");
    let s = steady();
    let e = door(&w, "test_time", &s).unwrap_err();
    assert!(e.contains("declared not run"), "{e}");
    assert!(s.calls.borrow().is_empty(), "no forward ran");
    assert_eq!(
        (kinds(&w, DEATH_KIND), kinds(&w, HELDOUT_KIND)),
        (1, 0),
        "a refusal writes no row"
    );
    door(&w, "test_employer", &steady()).unwrap();
}

#[test]
fn the_report_reads_the_sets_that_were_read_and_lists_a_declared_set_as_not_run() {
    let plan = all_slots_plan(&[(3, &["role_fit", "sponsorship", "work_mode", "seniority"])]);
    let w = ready_n("report-one-set", &|_, _| true, &plan, J4_LINES, &|w| {
        install_j4_world(w, &|label| if label == "2b/c" { 3 } else { 5 })
    });
    die_once(&w, "test_time");
    declare_not_run(&w, "test_time");
    door(&w, "test_employer", &steady()).unwrap();
    records(&w, "test_employer").unwrap();
    let row = q2::report_row(&w.j4, &w.q2, &w.build, EXE, COMMIT).unwrap();
    let primary = row["primary"].as_array().unwrap();
    // 4 slots x 1 read cell x 2 metrics x 2 comparators.
    assert_eq!(primary.len(), 4 * 2 * 2, "{row}");
    assert!(primary.iter().all(|p| p["set"] == "test_employer"));
    let not_run = row["not_run"].as_array().unwrap();
    assert_eq!(not_run.len(), 1, "{row}");
    assert_eq!(not_run[0]["set"], "test_time");
    assert_eq!(
        (not_run[0]["deaths"].clone(), not_run[0]["of"].clone()),
        (json!(1), json!(2))
    );
    assert!(
        row["labels"]["departure"]
            .as_str()
            .is_some_and(|d| d.contains(RULING)),
        "{row}"
    );
    assert!(row["provenance"].get("2b/lora_quick2/test_time").is_none());
}

#[test]
fn the_report_refuses_no_read_set_a_set_both_read_and_declared_and_a_declaration_without_a_death() {
    let report = |w: &World| q2::report_row(&w.j4, &w.q2, &w.build, EXE, COMMIT);
    let w = ready("report-none-read");
    for set in ["test_time", "test_employer"] {
        die_once(&w, set);
        declare_not_run(&w, set);
    }
    let e = report(&w).unwrap_err();
    assert!(e.contains("no set was read"), "{e}");

    let w = ready("report-both");
    for set in ["test_time", "test_employer"] {
        die_once(&w, set);
        declare_not_run(&w, set);
    }
    append_row(&w.q2, &json!({"kind": SCORES_KIND, "set": "test_employer"})).unwrap();
    let e = report(&w).unwrap_err();
    assert!(e.contains("both"), "{e}");

    let w = ready("report-no-death");
    declare_not_run(&w, "test_time");
    append_row(&w.q2, &json!({"kind": SCORES_KIND, "set": "test_employer"})).unwrap();
    let e = report(&w).unwrap_err();
    assert!(e.contains("no death"), "{e}");
}

// --- a death at the departure's cap is not retried (the ruling, test_employer bound) ----------------

/// A scorer that dies the way the pinned scorer does at its wall-clock cap.
struct CapDeath(RefCell<Vec<u64>>);

impl Scorer for CapDeath {
    fn score(&self, req: &ScoreRequest<'_>) -> Result<(), String> {
        self.0.borrow_mut().push(req.seed);
        Err(format!(
            "the scorer failed for seed {}: refused: wall-clock cap {}.0s reached before every row was forwarded",
            req.seed,
            req.wall_clock_cap_s.unwrap_or(7200)
        ))
    }
}

#[test]
fn a_test_employer_death_at_the_departures_cap_is_not_retried_and_says_so() {
    let w = ready("cap-no-retry");
    let e = door_dyn(&w, "test_employer", &CapDeath(RefCell::new(Vec::new()))).unwrap_err();
    assert!(e.contains("forward died (1 of 2)"), "{e}");
    let death = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == DEATH_KIND)
        .unwrap()
        .row;
    assert!(
        death["note"]
            .as_str()
            .unwrap()
            .contains("at the departure's cap there is no retry"),
        "a capped death's note does not promise a retry: {death}"
    );
    let s = steady();
    let e = door(&w, "test_employer", &s).unwrap_err();
    assert!(e.contains("no retry"), "{e}");
    assert!(s.calls.borrow().is_empty(), "no forward ran");
    assert_eq!(kinds(&w, DEATH_KIND), 1, "a refusal writes no row");
}

#[test]
fn a_death_from_another_cause_or_at_the_unregistered_default_keeps_the_registered_retry() {
    // test_employer, capped, dying for another reason: the one identical retry stands.
    let w = ready("cap-other-cause");
    die_once(&w, "test_employer");
    door(&w, "test_employer", &steady()).unwrap();
    // test_time, capped, dying for another reason: the one identical retry stands.
    let w = ready("time-other-cause");
    die_once(&w, "test_time");
    door(&w, "test_time", &steady()).unwrap();
    // test_time with a prior unregistered-default death row (wall_clock_cap_s null): retry stands.
    let w = ready("default-cap");
    append_row(
        &w.q2,
        &json!({"kind": DEATH_KIND, "set": "test_time", "death": 1, "of": 2,
                "wall_clock_cap_s": null, "error": "refused: wall-clock cap 7200.0s reached"}),
    )
    .unwrap();
    door(&w, "test_time", &steady()).unwrap();
}

/// The door with any scorer (the helper above takes the fake).
fn door_dyn(w: &World, set: &str, s: &dyn Scorer) -> Result<Value, String> {
    q2::heldout_pass(
        &HeldoutInputs {
            build_root: &w.build,
            j4_ledger: &w.j4,
            j2_ledger: &w.j2,
            q2_ledger: &w.q2,
            registration: &w.reg,
            j1: &w.j1,
            adapters_dir: &w.adapters,
            snapshot: &w.snap,
            set,
            scorer_sha256: SCORER_SHA,
            exe_sha256: EXE,
            code_commit: COMMIT,
        },
        s,
    )
}

#[test]
fn the_report_names_a_set_with_two_not_run_rows() {
    let w = ready("report-two-not-run");
    die_once(&w, "test_time");
    declare_not_run(&w, "test_time");
    declare_not_run(&w, "test_time");
    let e = q2::report_row(&w.j4, &w.q2, &w.build, EXE, COMMIT).unwrap_err();
    assert!(
        e.contains("2 job-model-lora-quick2-heldout-not-run rows for test_time"),
        "{e}"
    );
}

// --- sharded, resumable, and budget-projected scoring -------------------------------------------

fn door_opts(
    w: &World,
    set: &str,
    s: &dyn Scorer,
    opts: q2::HeldoutOptions,
) -> Result<Value, String> {
    q2::heldout_pass_with_options(
        &HeldoutInputs {
            build_root: &w.build,
            j4_ledger: &w.j4,
            j2_ledger: &w.j2,
            q2_ledger: &w.q2,
            registration: &w.reg,
            j1: &w.j1,
            adapters_dir: &w.adapters,
            snapshot: &w.snap,
            set,
            scorer_sha256: SCORER_SHA,
            exe_sha256: EXE,
            code_commit: COMMIT,
        },
        s,
        opts,
    )
}

/// A shard-aware fake scorer that records every (seed, rows_dir) call, optionally injects a
/// deterministic `forward_wall_s` or a mismatched `env.json` on a chosen shard, and computes
/// logits using the global ordinal (start + local_i) so sharded and unsharded outputs match.
struct ShardedFakeScorer {
    calls: RefCell<Vec<(u64, String)>>,
    wall_s_per_shard: f64,
    bad_env_on: Option<(u64, usize)>,
}

impl ShardedFakeScorer {
    fn new(wall_s_per_shard: f64) -> Self {
        Self {
            calls: RefCell::new(Vec::new()),
            wall_s_per_shard,
            bad_env_on: None,
        }
    }
}

impl Scorer for ShardedFakeScorer {
    fn score(&self, req: &ScoreRequest<'_>) -> Result<(), String> {
        let dir_name = req
            .rows_dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        self.calls.borrow_mut().push((req.seed, dir_name));
        let manifest_bytes = std::fs::read(req.rows_dir.join("manifest.json")).unwrap();
        let manifest_v: Value = serde_json::from_slice(&manifest_bytes).unwrap();
        let start = manifest_v["shard"]["start"].as_u64().unwrap_or(0) as usize;
        let shard_idx = manifest_v["shard"]["index"].as_u64().unwrap_or(0) as usize;
        let rows: Vec<Value> = std::fs::read_to_string(req.rows_dir.join("rows.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let ks: Vec<usize> = rows
            .iter()
            .map(|r| r["k"].as_u64().unwrap() as usize)
            .collect();
        let slots: Vec<String> = rows
            .iter()
            .map(|r| r["slot"].as_str().unwrap().to_owned())
            .collect();
        let kmax = *ks.iter().max().unwrap();
        let mut bytes = Vec::new();
        for (local_i, &k) in ks.iter().enumerate() {
            let global_i = start + local_i;
            let mut z: Vec<f32> = (0..k)
                .map(|j| {
                    (((global_i as u64 + 2 * req.seed + 3 * j as u64) % 7) as f32) * 0.5
                        + j as f32 * 0.01
                })
                .collect();
            z.resize(kmax, f32::NEG_INFINITY);
            for v in z {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::create_dir_all(req.out).unwrap();
        std::fs::write(req.out.join("logits.f32"), &bytes).unwrap();
        std::fs::write(
            req.out.join("index.json"),
            json!({
                "format": q2::LOGITS_FORMAT,
                "n": rows.len(),
                "kmax": kmax,
                "k": ks,
                "slots": slots,
                "ordinals": (0..rows.len()).collect::<Vec<_>>(),
                "rows_manifest_sha256": sha256_hex(&manifest_bytes),
                "adapter_sha256": req.adapter_sha256,
                "seed": req.seed,
                "dtype": "bf16",
                "device": "mps",
                "forward_wall_s": self.wall_s_per_shard,
            })
            .to_string(),
        )
        .unwrap();
        let torch_ver = if self.bad_env_on == Some((req.seed, shard_idx)) {
            "2.13.0-mismatch"
        } else {
            "2.12.1"
        };
        std::fs::write(
            req.out.join("env.json"),
            json!({
                "format": "qd-quick2-score-env.v1",
                "device": "mps",
                "dtype": "bf16",
                "fp32_fallback": false,
                "scorer_sha256": SCORER_SHA,
                "torch": torch_ver,
            })
            .to_string(),
        )
        .unwrap();
        Ok(())
    }
}

#[test]
fn sharded_render_rebases_ordinals_preserves_label_isolation_and_verifies_hashes() {
    let w = world("shard-render", &|_, _| true);
    let reg = q2::load_registration(&w.reg).unwrap();
    let specs = specs();
    let (lines, src) = q2::val_lines(&w.build, &w.j2, &specs).unwrap();
    let tok = tokenizers::Tokenizer::from_file(&w.snap.tokenizer).unwrap();
    let out = q2::set_dir(&w.build, "val-sharded");
    let r = q2::render_sharded(
        &RenderInputs {
            set: "val",
            lines: &lines,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &sha(&w.snap.weights),
            tokenizer_json_sha256: &sha(&w.snap.tokenizer),
            source_sha256: &src,
        },
        &out,
        Some(10),
    )
    .unwrap();
    // 12 lines x 4 slots = 48 rows -> 5 shards: 10, 10, 10, 10, 8.
    assert_eq!(r.rows, 48);
    assert_eq!(r.shards.len(), 5);
    assert_eq!(
        r.shards
            .iter()
            .map(|s| (s.start, s.end, s.rows))
            .collect::<Vec<_>>(),
        vec![
            (0, 10, 10),
            (10, 20, 10),
            (20, 30, 10),
            (30, 40, 10),
            (40, 48, 8)
        ]
    );
    for s in &r.shards {
        assert!(s.dir.to_string_lossy().contains("/heldout/"));
        let on_disk: Vec<String> = {
            let mut v: Vec<String> = std::fs::read_dir(&s.dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
                .collect();
            v.sort();
            v
        };
        assert_eq!(on_disk, vec!["manifest.json", "rows.jsonl"]);
        assert_eq!(sha(&s.dir.join("manifest.json")), s.manifest_sha256);
        assert_eq!(sha(&s.dir.join("rows.jsonl")), s.rows_sha256);
        let text = std::fs::read_to_string(s.dir.join("rows.jsonl")).unwrap();
        assert!(!text.contains("label") && !text.contains("reference"));
        for (local_i, line) in text.lines().enumerate() {
            let v: Value = serde_json::from_str(line).unwrap();
            let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
            keys.sort_unstable();
            assert_eq!(keys, ["i", "ids", "k", "letters", "slot"]);
            assert_eq!(
                v["i"], local_i,
                "0-based re-based ordinal in shard {}",
                s.index
            );
        }
    }
    // read_shards_plan verifies cleanly, then refuses if a shard file is tampered with.
    let plan = q2::read_shards_plan(&out, &r.manifest_sha256, r.rows, 10).unwrap();
    assert_eq!(plan.len(), 5);
    let tampered = r.shards[2].dir.join("rows.jsonl");
    std::fs::set_permissions(&tampered, std::fs::Permissions::from_mode(0o644)).unwrap();
    std::fs::write(&tampered, b"corrupted\n").unwrap();
    let e = q2::read_shards_plan(&out, &r.manifest_sha256, r.rows, 10).unwrap_err();
    assert!(e.contains("rows.jsonl digest mismatch"), "{e}");
}

#[test]
fn sharded_heldout_stitches_varying_kmax_records_metadata_and_refuses_env_mismatch() {
    // 12 lines x 4 slots = 48 rows; shard_rows = 10 splits across slot boundaries (varying kmax).
    let w = ready("shard-stitch");
    let policy = q2::HeldoutPolicy {
        shard_rows: 10,
        per_shard_cap_s: q2::PER_SHARD_CAP_S,
        total_wall_budget_s: q2::TEST_TIME_BUDGET_S,
    };
    let s = ShardedFakeScorer::new(12.5);
    let row = door_opts(
        &w,
        "test_time",
        &s,
        q2::HeldoutOptions {
            policy,
            resume: false,
        },
    )
    .unwrap();
    assert_eq!(row["kind"], HELDOUT_KIND);
    assert_eq!(row["shard_count"], 5);
    assert_eq!(row["shard_rows"], 10);
    assert_eq!(row["shard_manifest_sha256s"].as_array().unwrap().len(), 5);
    // 3 seeds x 5 shards = 15 calls, 12.5s each = 187.5s total forward wall time.
    assert_eq!(s.calls.borrow().len(), 15);
    assert!((row["total_forward_wall_s"].as_f64().unwrap() - 187.5).abs() < 1e-6);
    assert!((row["projected_total_wall_s"].as_f64().unwrap() - 180.0).abs() < 1e-6);

    // Stitched logits match unsharded baseline bit-for-bit and pass records_pass unchanged.
    let dir = q2::set_dir(&w.build, "test_time");
    let index = q2::read_index(&dir).unwrap();
    let specs = specs();
    let frozen = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == FROZEN_KIND)
        .unwrap();
    for seed in q2::SEEDS {
        let adapter_sha = frozen.row["adapters"][seed as usize]["sha256"]
            .as_str()
            .unwrap();
        let l = q2::read_logits(
            &dir.join("logits").join(format!("seed{seed}")),
            row["rows_manifest_sha256"].as_str().unwrap(),
            adapter_sha,
            seed,
            &index,
            &specs,
        )
        .unwrap();
        assert_eq!(l.rows.len(), 48);
    }
    records(&w, "test_time").unwrap();

    // Mismatched env_sha256 on shard 2 of seed 1 is refused as a death, not a read.
    let w2 = ready("shard-env-mismatch");
    let mut bad = ShardedFakeScorer::new(5.0);
    bad.bad_env_on = Some((1, 2));
    let e = door_opts(
        &w2,
        "test_time",
        &bad,
        q2::HeldoutOptions {
            policy,
            resume: false,
        },
    )
    .unwrap_err();
    assert!(e.contains("environment is not the frozen row's"), "{e}");
    assert_eq!((kinds(&w2, DEATH_KIND), kinds(&w2, HELDOUT_KIND)), (1, 0));
}

#[test]
fn first_shard_projection_abort_halts_early_and_writes_death_row() {
    let proj = q2::project_total_wall_s(100.0, 10, 48, 3).unwrap();
    assert!((proj - 1440.0).abs() < 1e-9);
    assert!(q2::project_total_wall_s(-1.0, 10, 48, 3).is_err());
    assert!(q2::project_total_wall_s(10.0, 0, 48, 3).is_err());

    let w = ready("proj-abort");
    let policy = q2::HeldoutPolicy {
        shard_rows: 10,
        per_shard_cap_s: q2::PER_SHARD_CAP_S,
        total_wall_budget_s: 1_000, // 1,000 s budget; 100s on 10/48 rows projects 1,440 s > 1,000 s.
    };
    let s = ShardedFakeScorer::new(100.0);
    let e = door_opts(
        &w,
        "test_time",
        &s,
        q2::HeldoutOptions {
            policy,
            resume: false,
        },
    )
    .unwrap_err();
    assert!(e.contains("projected total wall time"), "{e}");
    assert_eq!(
        s.calls.borrow().len(),
        1,
        "halted immediately after seed 0 shard 0"
    );
    assert_eq!((kinds(&w, DEATH_KIND), kinds(&w, HELDOUT_KIND)), (1, 0));
    let death = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == DEATH_KIND)
        .unwrap()
        .row;
    assert!((death["projected_total_wall_s"].as_f64().unwrap() - 1440.0).abs() < 1e-6);
    assert_eq!(death["total_wall_budget_s"], 1_000);
}

#[test]
fn resumed_sharded_heldout_skips_verified_shards_and_completes() {
    let w = ready("shard-resume");
    let policy = q2::HeldoutPolicy {
        shard_rows: 10,
        per_shard_cap_s: q2::PER_SHARD_CAP_S,
        total_wall_budget_s: q2::TEST_TIME_BUDGET_S,
    };
    // Simulate an interrupted run by rendering into test_time.partial and scoring seed 0 shards 0..2.
    let partial = q2::set_dir(&w.build, "test_time").with_file_name("test_time.partial");
    let reg = q2::load_registration(&w.reg).unwrap();
    let specs = specs();
    let (lines, src) = q2::test_lines(&w.build, &w.j2, "test_time", &specs).unwrap();
    let tok = tokenizers::Tokenizer::from_file(&w.snap.tokenizer).unwrap();
    let rendered = q2::render_sharded(
        &RenderInputs {
            set: "test_time",
            lines: &lines,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &sha(&w.snap.weights),
            tokenizer_json_sha256: &sha(&w.snap.tokenizer),
            source_sha256: &src,
        },
        &partial,
        Some(policy.shard_rows),
    )
    .unwrap();
    let frozen = q2_lines(&w)
        .into_iter()
        .find(|l| l.row["kind"] == FROZEN_KIND)
        .unwrap();
    let seed0_sha = frozen.row["adapters"][0]["sha256"].as_str().unwrap();
    let pre = ShardedFakeScorer::new(10.0);
    for shard in &rendered.shards[..2] {
        pre.score(&ScoreRequest {
            rows_dir: &shard.dir,
            adapter: &w.adapters.join("seed0/adapter-epoch3.safetensors"),
            adapter_sha256: seed0_sha,
            seed: 0,
            out: &partial
                .join("logits/seed0/shards")
                .join(format!("shard-{:04}", shard.index)),
            wall_clock_cap_s: Some(policy.per_shard_cap_s),
        })
        .unwrap();
    }

    // Resume: must skip the 2 already-verified shards and only score the remaining 13 shards.
    let resumed_scorer = ShardedFakeScorer::new(10.0);
    let row = door_opts(
        &w,
        "test_time",
        &resumed_scorer,
        q2::HeldoutOptions {
            policy,
            resume: true,
        },
    )
    .unwrap();
    assert_eq!(row["kind"], HELDOUT_KIND);
    assert_eq!(resumed_scorer.calls.borrow().len(), 13);
    assert!(
        !resumed_scorer
            .calls
            .borrow()
            .contains(&(0, "shard-0000".into()))
            && !resumed_scorer
                .calls
                .borrow()
                .contains(&(0, "shard-0001".into()))
    );
    // Total forward wall time includes the 2 resumed shards + 13 newly scored shards = 150 s.
    assert!((row["total_forward_wall_s"].as_f64().unwrap() - 150.0).abs() < 1e-6);
}

#[test]
fn sharded_val_364_rows_parity_and_full_32_comparison_report() {
    // 91 lines x 4 slots = 364 val rows (matching production val size).
    let w_val = world_n("val-parity-364", &|_, _| true, 91);
    let reg = q2::load_registration(&w_val.reg).unwrap();
    let specs = specs();
    let (lines, src) = q2::val_lines(&w_val.build, &w_val.j2, &specs).unwrap();
    let tok = tokenizers::Tokenizer::from_file(&w_val.snap.tokenizer).unwrap();
    let base_out = q2::set_dir(&w_val.build, "val-base");
    let base_r = q2::render(
        &RenderInputs {
            set: "val",
            lines: &lines,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &sha(&w_val.snap.weights),
            tokenizer_json_sha256: &sha(&w_val.snap.tokenizer),
            source_sha256: &src,
        },
        &base_out,
    )
    .unwrap();
    assert_eq!(base_r.rows, 364);
    let shard_out = q2::set_dir(&w_val.build, "val-sharded");
    let shard_r = q2::render_sharded(
        &RenderInputs {
            set: "val",
            lines: &lines,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &sha(&w_val.snap.weights),
            tokenizer_json_sha256: &sha(&w_val.snap.tokenizer),
            source_sha256: &src,
        },
        &shard_out,
        Some(100),
    )
    .unwrap();
    assert_eq!(shard_r.shards.len(), 4);
    let adapter_sha = "11".repeat(32);
    let scorer = ShardedFakeScorer::new(1.0);
    let base_logits_dir = base_out.join("logits/seed0");
    scorer
        .score(&ScoreRequest {
            rows_dir: &base_out.join("rows"),
            adapter: &w_val.adapters.join("seed0/adapter-epoch3.safetensors"),
            adapter_sha256: &adapter_sha,
            seed: 0,
            out: &base_logits_dir,
            wall_clock_cap_s: Some(q2::PER_SHARD_CAP_S),
        })
        .unwrap();
    let base_idx = q2::read_index(&base_out).unwrap();
    let baseline = q2::read_logits(
        &base_logits_dir,
        &base_r.manifest_sha256,
        &adapter_sha,
        0,
        &base_idx,
        &specs,
    )
    .unwrap();

    let stitched_seed_dir = shard_out.join("logits/seed0");
    for s in &shard_r.shards {
        scorer
            .score(&ScoreRequest {
                rows_dir: &s.dir,
                adapter: &w_val.adapters.join("seed0/adapter-epoch3.safetensors"),
                adapter_sha256: &adapter_sha,
                seed: 0,
                out: &stitched_seed_dir
                    .join("shards")
                    .join(format!("shard-{:04}", s.index)),
                wall_clock_cap_s: Some(q2::PER_SHARD_CAP_S),
            })
            .unwrap();
    }
    let shard_idx = q2::read_index(&shard_out).unwrap();
    let stitched = q2::stitch_seed_logits(
        &stitched_seed_dir,
        &shard_r.shards,
        &shard_r.manifest_sha256,
        &adapter_sha,
        0,
        &shard_idx,
        &specs,
        &baseline.env_sha256,
        4.0,
    )
    .unwrap();
    let parity = q2::compare_logits_parity(&baseline, &stitched).unwrap();
    assert_eq!(parity.rows, 364);
    assert_eq!(parity.argmax_flips, 0);
    assert_eq!(parity.max_abs_diff, 0.0);

    // End-to-end: multi-shard test_time + test_employer -> records_pass -> report_row (32 comparisons).
    let plan = all_slots_plan(&[(3, &["role_fit", "sponsorship", "work_mode", "seniority"])]);
    let w_rep = ready_n("report-sharded-32", &|_, _| true, &plan, J4_LINES, &|w| {
        install_j4_world(w, &|label| if label == "2b/c" { 3 } else { 5 })
    });
    for set in ["test_time", "test_employer"] {
        let mut pol = q2::heldout_policy(set).unwrap();
        pol.shard_rows = 35; // 160 rows -> 5 shards per set
        door_opts(
            &w_rep,
            set,
            &ShardedFakeScorer::new(2.0),
            q2::HeldoutOptions {
                policy: pol,
                resume: false,
            },
        )
        .unwrap();
        records(&w_rep, set).unwrap();
    }
    let rep = q2::report_row(&w_rep.j4, &w_rep.q2, &w_rep.build, EXE, COMMIT).unwrap();
    let primary = rep["primary"].as_array().unwrap();
    assert_eq!(
        primary.len(),
        32,
        "all 32 comparisons across test_time and test_employer"
    );
    assert!(rep["not_run"].as_array().unwrap().is_empty());
}
