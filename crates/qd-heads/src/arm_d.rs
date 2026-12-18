//! Arm d's run: the gate, the eval lines, one forward, the logits file, val calibration and the
//! ledger rows (`amendment_2026_11_14_j4_arm_d_context`; Fable's ruling of 2026-11-15, Q2: val and
//! test in one binary, test refused until the frozen row names this binary).
//!
//! The forward and the letter-row read are passed in ([`Model`]) so the whole path runs in a
//! synthetic test; `main.rs` passes `posting_forward::forward_last` and
//! [`crate::zero_shot::letter_rows`] over the real snapshot.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_export::safetensors::sha256_file;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_span_extract::posting_features::{Split as FeatSplit, read_sources};
use serde_json::{Value, json};

use crate::run::{append_row, calibrate};
use crate::zero_shot::{
    BASE, BRIDGE_KIND, Branch, Counts, EvalLine, FROZEN_KIND, LOGITS_FORMAT, TEST_KIND, VAL_KIND,
    added_ids, check_tied, dot_logits, eval_lines, letter_ids, read_branch, read_pinned,
    slot_prompts,
};

/// Which lines arm d reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Val,
    /// `test_time` and `test_employer` (never `heldout_owner`), after the frozen row.
    Test,
}

impl Split {
    pub fn parse(s: &str) -> Result<Split, String> {
        match s {
            "val" => Ok(Split::Val),
            "test" => Ok(Split::Test),
            other => Err(format!("--split {other:?}: val or test")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Split::Val => "val",
            Split::Test => "test",
        }
    }
}

/// The test files arm d scores (the held-out pairs export's jd files; `heldout_owner` is not one).
pub const TEST_FILES: [&str; 2] = ["test_time.jsonl", "test_employer.jsonl"];

/// The 2B snapshot's three files, by the names the features used.
pub struct Snapshot {
    pub config: PathBuf,
    pub weights: PathBuf,
    pub tokenizer: PathBuf,
}

impl Snapshot {
    pub fn in_dir(dir: &Path) -> Snapshot {
        Snapshot {
            config: dir.join("config.json"),
            weights: dir.join("model.safetensors-00001-of-00001.safetensors"),
            tokenizer: dir.join("tokenizer.json"),
        }
    }
}

pub struct Inputs<'a> {
    pub build_root: &'a Path,
    pub ledger: &'a Path,
    pub prereg: &'a Path,
    pub snapshot: &'a Snapshot,
    pub split: Split,
    pub context_branch: &'a str,
}

/// The forward and the letter rows: `forward(prompts) -> (final-norm vectors, hidden, tower
/// prefix)`; `rows(prefix, ids, hidden) -> rows`.
pub type Forward<'a> = &'a dyn Fn(&[&[u32]]) -> Result<(Vec<Vec<f32>>, usize, String), String>;
pub type Rows<'a> = &'a dyn Fn(&str, &[u32], usize) -> Result<Vec<Vec<f32>>, String>;

pub struct Model<'a> {
    pub forward: Forward<'a>,
    pub rows: Rows<'a>,
}

/// What the gate admitted.
pub struct Admitted {
    pub repo_root: PathBuf,
    pub out: PathBuf,
    pub identity: Value,
    pub supplement_row: Value,
    pub cap_row: Value,
    pub frozen_row: Option<Value>,
    pub jd_prompt_hash: String,
    pub exe_sha256: String,
    pub sources: Vec<(String, Vec<u8>)>,
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn read_ledger(path: &Path) -> Result<Vec<Value>, String> {
    crate::gate::read_ledger(path).map_err(|r| r.to_string())
}

fn kind_rows<'v>(rows: &'v [Value], kind: &str) -> Vec<&'v Value> {
    rows.iter().filter(|r| r["kind"] == kind).collect()
}

fn exactly_one<'v>(rows: &'v [Value], kind: &str) -> Result<&'v Value, String> {
    match kind_rows(rows, kind).as_slice() {
        [r] => Ok(r),
        other => Err(format!(
            "{} ledger rows of kind {kind}; exactly one is required",
            other.len()
        )),
    }
}

/// The arm d gate. `exe_sha256` is the running binary's sha256.
pub fn admit(inp: &Inputs<'_>, exe_sha256: &str) -> Result<Admitted, String> {
    let repo_root = inp
        .prereg
        .parent()
        .and_then(Path::parent)
        .ok_or("--prereg is not campaign/<file> in a repo")?
        .canonicalize()
        .map_err(|e| format!("repo root: {e}"))?;
    let prereg: Value =
        serde_json::from_slice(&std::fs::read(inp.prereg).map_err(|e| format!("--prereg: {e}"))?)
            .map_err(|e| format!("--prereg: {e}"))?;
    let jd_prompt_hash = prereg["bindings"]["jd_prompt_hash"]
        .as_str()
        .ok_or("the pre-registration has no bindings.jd_prompt_hash")?
        .to_owned();
    if !prereg["amendment_2026_11_14_j4_arm_d_context"].is_object() {
        return Err("the arm d context amendment is not in the pre-registration".into());
    }
    let ledger = read_ledger(inp.ledger)?;
    let j2 = read_ledger(&inp.ledger.with_file_name("job-model-j2-2026-11-11.jsonl"))?;

    // Step 8's rows at 2B (forward.gate).
    let supplement = exactly_one(&ledger, &format!("job-model-j4-ready-supplement-{BASE}"))?;
    if supplement["verdict"]["verdict"] != "pass" {
        return Err("the 2B readiness supplement row is not pass".into());
    }
    let cap = exactly_one(&ledger, &format!("job-model-j4-cap-parity-{BASE}"))?;
    if cap["cap_parity"] != "pass" {
        return Err("the 2B cap-parity row is not pass".into());
    }

    // The 2B features' weights, config and tokenizer (prompt.base).
    let val_feat: Vec<&Value> = kind_rows(&ledger, &format!("job-model-j4-features-{BASE}"))
        .into_iter()
        .filter(|r| r["split"] == "val")
        .collect();
    let [val_feat] = val_feat.as_slice() else {
        return Err(format!(
            "{} 2B val features rows; exactly one is required",
            val_feat.len()
        ));
    };
    let identity = val_feat["identity"].clone();
    for (field, path) in [
        ("weights_sha256", &inp.snapshot.weights),
        ("config_sha256", &inp.snapshot.config),
        ("tokenizer_sha256", &inp.snapshot.tokenizer),
    ] {
        let got = hex(sha256_file(path).map_err(|e| e.to_string())?);
        if identity[field].as_str() != Some(got.as_str()) {
            return Err(format!(
                "{} hashes to {got}, not the 2B features row's {field}",
                path.display()
            ));
        }
    }

    // forward.bridge: this binary reproduced B2's vectors. The step-3 build's
    // job-model-j4-heldout-bridge-2b row compares the same files and satisfies it for that build
    // (amendment_2026_11_15_j4_step_11.binary).
    let heldout_bridge = crate::heldout::bridge_kind(BASE);
    let equal: Vec<&Value> = ledger
        .iter()
        .filter(|r| {
            (r["kind"] == BRIDGE_KIND || r["kind"] == heldout_bridge.as_str())
                && r["verdict"] == "equal"
                && r["binary_sha256"] == exe_sha256
        })
        .collect();
    if equal.len() != 1 {
        return Err(format!(
            "{} {BRIDGE_KIND} or {heldout_bridge} rows are 'equal' for this binary ({}); exactly \
             one is required",
            equal.len(),
            &exe_sha256[..12.min(exe_sha256.len())]
        ));
    }

    let out = inp.build_root.join("arm-d").join(BASE);
    let split_dir = out.join(inp.split.name());
    if split_dir.exists() {
        return Err(format!(
            "{} exists: arm d writes each split once",
            split_dir.display()
        ));
    }
    let pairs = exactly_one(&j2, "job-model-j2-pairs")?;
    let (frozen_row, sources) = match inp.split {
        Split::Val => {
            if !kind_rows(&ledger, VAL_KIND).is_empty() {
                return Err(format!("{VAL_KIND} rows exist: val is run once"));
            }
            let report = pairs["report_sha256"]
                .as_str()
                .ok_or("j2 pairs row: no report_sha256")?;
            let (src, _) = read_sources(FeatSplit::Val, &inp.build_root.join("pairs"), report)?;
            (None, src.into_iter().map(|s| (s.rel, s.bytes)).collect())
        }
        Split::Test => {
            if !kind_rows(&ledger, TEST_KIND).is_empty() {
                return Err(format!(
                    "{TEST_KIND} rows exist: each test set is scored once"
                ));
            }
            let frozen = exactly_one(&ledger, FROZEN_KIND)
                .map_err(|e| format!("test is refused before the frozen row: {e}"))?;
            // A held-out command refuses without exactly one manifest row listing this frozen
            // row (amendment_2026_11_15_j4_step_11.freeze.manifest).
            let lines = crate::heldout::ledger_lines(inp.ledger)?;
            let man = crate::heldout::manifest(&lines)?;
            let listed = crate::heldout::frozen_line(&lines, &man.row, FROZEN_KIND, None)?;
            if listed.row != *frozen {
                return Err("the manifest lists another arm d frozen row".into());
            }
            let val_logits = out.join("val").join("logits.json");
            let val_sha = sha256_hex(
                &std::fs::read(&val_logits)
                    .map_err(|e| format!("{}: {e}", val_logits.display()))?,
            );
            if frozen["binary_sha256"] != exe_sha256
                || frozen["val_logits_sha256"] != val_sha.as_str()
                || !frozen["temperatures"].is_object()
            {
                return Err(
                    "the frozen row does not name this binary, these val logits and temperatures"
                        .into(),
                );
            }
            let held = inp.build_root.join("heldout").join("pairs");
            let held_report = pairs["held_report_sha256"]
                .as_str()
                .ok_or("j2 pairs row: no held_report_sha256")?;
            read_pinned(&held.join("report.json"), held_report)?;
            let mut src = Vec::new();
            for f in TEST_FILES {
                let want = pairs["files_heldout"][f]["sha256"]
                    .as_str()
                    .ok_or(format!("j2 pairs row: no sha256 for {f}"))?;
                src.push((f.to_owned(), read_pinned(&held.join(f), want)?));
            }
            (Some((*frozen).clone()), src)
        }
    };
    Ok(Admitted {
        repo_root,
        out,
        identity,
        supplement_row: supplement.clone(),
        cap_row: cap.clone(),
        frozen_row,
        jd_prompt_hash,
        exe_sha256: exe_sha256.to_owned(),
        sources,
    })
}

/// Every arm d number's caveats (`ledger.caveats`).
pub fn caveats(adm: &Admitted, branch: &Branch, slot: &str, counts: &Counts) -> Value {
    let draw = &adm.supplement_row["ours"]["supplement_draw"];
    let cap = if draw["at_4096_selected"] == 0 {
        format!(
            "cap length not exercised (2B supplement at_4096_selected 0); cap parity {}, {} compared, {}",
            adm.cap_row["cap_parity"].as_str().unwrap_or(""),
            adm.cap_row["ready_rs_fields"]["compared"],
            adm.cap_row["kind"].as_str().unwrap_or("")
        )
    } else {
        String::new()
    };
    let mut c = json!({
        "context_branch": branch.label(),
        "cap_length": cap,
        "cuts": counts.json(),
        "added_token": format!(
            "{} rows carry an added-token id in the context; serving would split it",
            counts.context_added_token
        ),
        "text_mode": qd_prep::vani_pool::TEXT_SCREEN_MODE,
        "text": "redacted-eval (vani_pool::TEXT_SCREEN_MODE), no training",
        "pass": "single pass, no noul, no permutation",
        "compute": "host f64 dot over exact bf16-to-f32 tied embedding rows; the final-norm state is the f32 forward's",
    });
    if *branch == Branch::BareUnverified && slot == synth_career::ROLE_FIT_SLOT {
        c["role_fit_comparison"] = json!(
            "trained_vs_zero_shot undetermined; the lora_refuter's arm d clause reads not pursued"
        );
    }
    c
}

fn write_0444(path: &Path, value: &Value) -> Result<String, String> {
    let body = format!("{value}\n");
    std::fs::write(path, &body).map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(sha256_hex(body.as_bytes()))
}

/// Run arm d on one split. Returns the ledger rows written. Prints counts only.
pub fn run(
    inp: &Inputs<'_>,
    model: &Model<'_>,
    exe_sha256: &str,
    code_commit: &str,
) -> Result<Vec<Value>, String> {
    let adm = admit(inp, exe_sha256)?;
    let branch = read_branch(
        &inp.build_root.join("arm-d"),
        inp.context_branch,
        &adm.jd_prompt_hash,
    )?;
    if let Some(f) = &adm.frozen_row
        && f["context_branch"] != branch.label()
    {
        return Err("the context branch differs from the frozen row's".into());
    }
    let config: Value = serde_json::from_slice(
        &std::fs::read(&inp.snapshot.config).map_err(|e| format!("config: {e}"))?,
    )
    .map_err(|e| format!("config: {e}"))?;
    let tied_stated = check_tied(&config)?;
    let specs: Vec<Spec> = synth_career::fixture()?;
    let tok = tokenizers::Tokenizer::from_file(&inp.snapshot.tokenizer)
        .map_err(|_| "the tokenizer does not load".to_owned())?;
    let letters = letter_ids(&tok)?;
    let added = added_ids(&tok);

    let mut lines: Vec<EvalLine> = Vec::new();
    for (rel, bytes) in &adm.sources {
        lines.extend(eval_lines(rel, bytes, &specs)?);
    }
    // (slot index, line index, prompt row) for every prompt; prompts in one list for one forward.
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    let mut per_slot: Vec<(Vec<(usize, usize)>, Counts)> = Vec::new();
    for spec in &specs {
        let (ps, counts) = slot_prompts(&tok, &added, spec, &lines, branch.summary())?;
        let mut at = Vec::with_capacity(ps.len());
        for (li, p) in ps {
            at.push((li, prompts.len()));
            prompts.push(p.ids);
        }
        println!(
            "{} {}: {} prompts, byte_cut {}, frame_cut {}, context_added_token {}",
            inp.split.name(),
            spec.slot,
            counts.rows,
            counts.byte_cut,
            counts.frame_cut,
            counts.context_added_token
        );
        per_slot.push((at, counts));
    }
    if prompts.is_empty() {
        return Err("no eval prompt".into());
    }
    let refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let (vecs, hidden, prefix) = (model.forward)(&refs)?;
    if vecs.len() != prompts.len() {
        return Err(format!(
            "the forward returned {} vectors for {} prompts",
            vecs.len(),
            prompts.len()
        ));
    }
    if identity_prefix(&adm.identity).is_some_and(|p| p != prefix) {
        return Err("the tower prefix differs from the 2B features row's".into());
    }
    let rows = (model.rows)(&prefix, &letters, hidden)?;
    drop(prompts);

    // Logits per slot, in line order.
    let mut slots_out = serde_json::Map::new();
    let mut slot_logits: Vec<Vec<Vec<f64>>> = Vec::new();
    for (spec, (at, _)) in specs.iter().zip(&per_slot) {
        let k = spec.options.len();
        let mut rows_json = Vec::with_capacity(at.len());
        let mut ls = Vec::with_capacity(at.len());
        for &(li, pi) in at {
            let z = dot_logits(&vecs[pi], &rows[..k]);
            if z.iter().any(|x| !x.is_finite()) {
                return Err(format!(
                    "{} line {}: a non-finite logit",
                    lines[li].source, lines[li].line
                ));
            }
            rows_json.push(json!({"source": lines[li].source, "line": lines[li].line,
                                  "stratum": lines[li].stratum, "logits": z}));
            ls.push(z);
        }
        slots_out.insert(
            spec.slot.clone(),
            json!({"letter_ids": &letters[..k], "rows": rows_json}),
        );
        slot_logits.push(ls);
    }

    let partial = adm.out.join(format!("{}.partial", inp.split.name()));
    let final_dir = adm.out.join(inp.split.name());
    if partial.exists() {
        return Err(format!(
            "{} exists from an interrupted run; look at it first",
            partial.display()
        ));
    }
    std::fs::create_dir_all(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    let logits_sha = write_0444(
        &partial.join("logits.json"),
        &json!({"format": LOGITS_FORMAT, "split": inp.split.name(), "base": BASE,
                "context_branch": branch.label(), "slots": slots_out,
                "note": "line numbers and logits only: no text, label or prompt"}),
    )?;

    let common = |spec: &Spec, counts: &Counts| {
        let k = spec.options.len();
        let (hash, matched, commit, summary_file) = match &branch {
            Branch::VaniHeaderVerified {
                prompt_hash,
                vani_commit,
                summary_file_sha256,
                ..
            } => (
                json!(prompt_hash),
                json!(true),
                json!(vani_commit),
                json!(summary_file_sha256),
            ),
            Branch::BareUnverified => (Value::Null, Value::Null, Value::Null, Value::Null),
        };
        json!({"base": "Qwen3.5-2B-Base", "slot": spec.slot, "task": spec.task,
               "context_branch": branch.label(), "prompt_hash": hash, "prompt_hash_match": matched,
               "vani_commit": commit, "summary_file_sha256_local_only": summary_file,
               "fixture_sha256": synth_career::FIXTURE_SHA256,
               "prompt_format": qd_runtime::render::PROMPT_FORMAT, "schema_version": crate::zero_shot::SCHEMA_VERSION,
               "weights_sha256": adm.identity["weights_sha256"], "config_sha256": adm.identity["config_sha256"],
               "tokenizer_sha256": adm.identity["tokenizer_sha256"], "tied_embeddings_stated": tied_stated,
               "letter_ids": &letters[..k], "rows": counts.rows,
               "logits_sha256": logits_sha, "binary_sha256": adm.exe_sha256, "code_commit": code_commit,
               "caveats": caveats(&adm, &branch, &spec.slot, counts)})
    };

    let mut out_rows = Vec::new();
    match inp.split {
        Split::Val => {
            let mut report_slots = serde_json::Map::new();
            let mut cal = Vec::new();
            for ((spec, (at, counts)), ls) in specs.iter().zip(&per_slot).zip(&slot_logits) {
                let k = spec.options.len();
                let options: Vec<usize> = (0..k).collect();
                let val_refs: Vec<usize> = at
                    .iter()
                    .map(|&(li, _)| lines[li].refs[&spec.slot])
                    .collect();
                let c = calibrate(ls, &options, &val_refs, k)?;
                report_slots.insert(
                    spec.slot.clone(),
                    json!({"per_option_f1": c.per_option_f1,
                    "thresholds": c.classes}),
                );
                cal.push((spec, counts, c));
            }
            let report_path = partial.join("report.json");
            let report_sha = write_0444(
                &report_path,
                &json!({"format": "qd-j4-arm-d-report.v1", "base": BASE, "split": "val",
                        "context_branch": branch.label(), "slots": report_slots,
                        "note": "aggregates only: no per-row prediction, label or row id; classes by option index in fixture order"}),
            )?;
            std::fs::rename(&partial, &final_dir)
                .map_err(|e| format!("{}: {e}", final_dir.display()))?;
            for (spec, counts, c) in cal {
                let mut row = common(spec, counts);
                row["kind"] = json!(VAL_KIND);
                row["val_macro_f1"] = json!(c.macro_f1);
                row["temperature"] = json!({"t": c.temperature.t, "beta": c.temperature.beta,
                    "at_bound": c.temperature.at_bound, "rows": c.temperature.rows,
                    "excluded": c.temperature.excluded});
                row["logits_path"] = json!(final_dir.join("logits.json"));
                row["report_path"] = json!(final_dir.join("report.json"));
                row["report_sha256"] = json!(report_sha);
                out_rows.push(row);
            }
        }
        Split::Test => {
            std::fs::rename(&partial, &final_dir)
                .map_err(|e| format!("{}: {e}", final_dir.display()))?;
            for (spec, (_, counts)) in specs.iter().zip(&per_slot) {
                let mut row = common(spec, counts);
                row["kind"] = json!(TEST_KIND);
                row["files"] = json!(TEST_FILES);
                row["logits_path"] = json!(final_dir.join("logits.json"));
                row["note"] = json!(
                    "logits only; scored once at step 11 by the frozen row's temperature and thresholds"
                );
                out_rows.push(row);
            }
        }
    }
    let mut written = Vec::with_capacity(out_rows.len());
    for r in &out_rows {
        written.push(append_row(inp.ledger, r)?);
    }
    Ok(written)
}

fn identity_prefix(identity: &Value) -> Option<&str> {
    identity["tower_prefix"].as_str()
}

/// `job-model-j4-arm-d-frozen-2b` (`ledger.frozen`): from the four val rows of this binary, the
/// context branch, letter ids, temperatures, thresholds (by the val report's sha256), the binary
/// and the logits code commit. Refuses unless exactly one val row per slot names this binary.
pub fn freeze(ledger: &Path, build_root: &Path, exe_sha256: &str) -> Result<Value, String> {
    let rows = read_ledger(ledger)?;
    if !kind_rows(&rows, FROZEN_KIND).is_empty() {
        return Err(format!("a {FROZEN_KIND} row exists"));
    }
    let val = kind_rows(&rows, VAL_KIND);
    let specs = synth_career::fixture()?;
    let mut temps = serde_json::Map::new();
    let mut letters = serde_json::Map::new();
    let mut branch = None;
    let mut report = None;
    let mut commit = None;
    for spec in &specs {
        let mine: Vec<&&Value> = val
            .iter()
            .filter(|r| r["slot"] == spec.slot.as_str())
            .collect();
        let [r] = mine.as_slice() else {
            return Err(format!(
                "{} val rows for {}; exactly one is required",
                mine.len(),
                spec.slot
            ));
        };
        if r["binary_sha256"] != exe_sha256 {
            return Err(format!("the {} val row is from another binary", spec.slot));
        }
        temps.insert(spec.slot.clone(), r["temperature"].clone());
        letters.insert(spec.slot.clone(), r["letter_ids"].clone());
        for (have, field) in [
            (&mut branch, "context_branch"),
            (&mut report, "report_sha256"),
            (&mut commit, "code_commit"),
        ] {
            match have {
                None => *have = Some(r[field].clone()),
                Some(v) if *v == r[field] => {}
                Some(_) => return Err(format!("the val rows disagree on {field}")),
            }
        }
    }
    let logits = build_root
        .join("arm-d")
        .join(BASE)
        .join("val")
        .join("logits.json");
    let logits_sha =
        sha256_hex(&std::fs::read(&logits).map_err(|e| format!("{}: {e}", logits.display()))?);
    if val
        .iter()
        .any(|r| r["logits_sha256"] != logits_sha.as_str())
    {
        return Err("the val logits file differs from its rows' sha256".into());
    }
    let row = json!({"kind": FROZEN_KIND, "base": "Qwen3.5-2B-Base",
        "context_branch": branch, "letter_ids": letters, "temperatures": temps,
        "thresholds_report_sha256": report, "val_logits_sha256": logits_sha,
        "binary_sha256": exe_sha256, "logits_code_commit": commit,
        "note": "frozen at step 11 with every other arm; each test set is scored once"});
    let row = append_row(ledger, &row)?;
    Ok(row)
}

/// The bridge (`forward.bridge`): this binary's `posting_features::run` output against B2's
/// caches, by `vec.f32` sha256 (the verdict) with the other files' sha256 beside it. `ours` and
/// `theirs` map a cache name (`cap-parity`, `val`) to its directory.
pub fn bridge_row(
    ours: &BTreeMap<String, PathBuf>,
    theirs: &BTreeMap<String, PathBuf>,
    exe_sha256: &str,
    b2_sha256: &str,
) -> Result<Value, String> {
    let mut files = serde_json::Map::new();
    let mut equal = true;
    for (name, dir) in ours {
        let other = theirs.get(name).ok_or(format!("no B2 cache {name}"))?;
        let mut per = serde_json::Map::new();
        for f in [
            "vec.f32",
            "rows.jsonl",
            "index.jsonl",
            "layout.json",
            "report.json",
        ] {
            let a = dir.join(f);
            let b = other.join(f);
            if !a.exists() && !b.exists() {
                continue;
            }
            let sa = hex(sha256_file(&a).map_err(|e| e.to_string())?);
            let sb = hex(sha256_file(&b).map_err(|e| e.to_string())?);
            if f == "vec.f32" && sa != sb {
                equal = false;
            }
            per.insert(
                f.to_owned(),
                json!({"qd_heads": sa, "b2": sb, "equal": sa == sb}),
            );
        }
        if !per.contains_key("vec.f32") {
            return Err(format!("{name}: no vec.f32 to compare"));
        }
        files.insert(name.clone(), Value::Object(per));
    }
    if files.len() != 2 {
        return Err(format!(
            "{} caches compared; the bridge compares cap-parity and val",
            files.len()
        ));
    }
    Ok(
        json!({"kind": BRIDGE_KIND, "base": "Qwen3.5-2B-Base", "binary_sha256": exe_sha256,
              "b2_sha256": b2_sha256, "files": files,
              "verdict": if equal { "equal" } else { "unequal" },
              "rule": "verdict on vec.f32 sha256 of both caches (amendment_2026_11_14_j4_arm_d_context.forward.bridge); other files reported beside it",
              "note": "bridge caches are fixture and duplicate caches with no features row: no head reads them"}),
    )
}
