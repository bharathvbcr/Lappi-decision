//! Step 11 (`amendment_2026_11_15_j4_step_11`; Fable's rulings of 2026-11-15): the step-3
//! build's bridge at each base, the head freeze with its val proof, the freeze manifest and the
//! held-out feature extraction. The scorer is [`crate::score`].
//!
//! Every held-out command refuses without exactly one manifest row. A frozen row is cited by the
//! sha256 of its ledger line's bytes, the trailing newline excluded ([`LedgerLine`]).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use qd_export::safetensors::sha256_file;
use qd_prep::files;
use qd_prep::heldout::refuse_training_input;
use qd_prep::job_pairs::set_read_only;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_span_extract::posting_arm::write_features;
use qd_span_extract::posting_features::{Text, render_and_cut};
use qd_train::posting_head::metrics::{argmax, macro_f1};
use serde_json::{Value, json};

use crate::arm_d::{Forward, Snapshot, TEST_FILES};
use crate::gate::Arm;
use crate::head_apply::Head;
use crate::run::append_row;
use crate::zero_shot::{EvalLine, eval_lines, read_pinned};

pub const MANIFEST_KIND: &str = "job-model-j4-freeze-manifest";
pub const FEATURES_FORMAT: &str = "qd-j4-heldout-features.v1";
pub const BASES: [&str; 2] = ["0.8b", "2b"];
/// The head arms of `arms` (arm b is not_run: `job-model-j4-arm-b-not-run`).
pub const HEAD_ARMS: [Arm; 5] = [
    Arm::C,
    Arm::CPrime,
    Arm::CDoublePrime,
    Arm::CSynth,
    Arm::MatchedRowsControl,
];
pub const ARM_B_NOT_RUN: &str = "job-model-j4-arm-b-not-run";
const MAX_LEDGER_BYTES: u64 = 1 << 30;

pub fn model_name(base: &str) -> Result<&'static str, String> {
    match base {
        "0.8b" => Ok("Qwen3.5-0.8B-Base"),
        "2b" => Ok("Qwen3.5-2B-Base"),
        other => Err(format!("--base {other:?}: 0.8b or 2b")),
    }
}

pub fn bridge_kind(base: &str) -> String {
    format!("job-model-j4-heldout-bridge-{base}")
}

pub fn features_kind(base: &str) -> String {
    format!("job-model-j4-heldout-features-{base}")
}

pub fn head_frozen_kind(base: &str) -> String {
    format!("job-model-j4-head-frozen-{base}")
}

/// A test file's set name (`test_time.jsonl` -> `test_time`); only [`TEST_FILES`] are sets.
pub fn set_name(file: &str) -> Result<&'static str, String> {
    match file {
        "test_time.jsonl" | "test_time" => Ok("test_time"),
        "test_employer.jsonl" | "test_employer" => Ok("test_employer"),
        other => Err(format!(
            "--set {other:?}: test_time or test_employer (heldout_owner is never scored here)"
        )),
    }
}

/// One ledger line: its row and the sha256 of its bytes, newline excluded.
pub struct LedgerLine {
    pub sha256: String,
    pub row: Value,
}

pub fn ledger_lines(path: &Path) -> Result<Vec<LedgerLine>, String> {
    refuse_training_input(path, "a ledger")?;
    let bytes = files::read_bounded(path, MAX_LEDGER_BYTES, "ledger")?;
    let text = std::str::from_utf8(&bytes).map_err(|_| format!("{}: not UTF-8", path.display()))?;
    text.split('\n')
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            Ok(LedgerLine {
                sha256: sha256_hex(l.as_bytes()),
                row: serde_json::from_str(l)
                    .map_err(|e| format!("{} line {}: {e}", path.display(), i + 1))?,
            })
        })
        .collect()
}

fn kind_lines<'l>(lines: &'l [LedgerLine], kind: &str) -> Vec<&'l LedgerLine> {
    lines.iter().filter(|l| l.row["kind"] == kind).collect()
}

pub fn exactly_one<'l>(lines: &'l [LedgerLine], kind: &str) -> Result<&'l LedgerLine, String> {
    match kind_lines(lines, kind).as_slice() {
        [l] => Ok(l),
        other => Err(format!(
            "{} ledger rows of kind {kind}; exactly one is required",
            other.len()
        )),
    }
}

/// The manifest row; every held-out command calls this first.
pub fn manifest(lines: &[LedgerLine]) -> Result<&LedgerLine, String> {
    exactly_one(lines, MANIFEST_KIND)
        .map_err(|e| format!("held-out commands need the manifest: {e}"))
}

/// The manifest's frozen entry for `kind` (and `arm`, for a head row), if it lists one.
pub fn manifest_entry<'m>(manifest: &'m Value, kind: &str, arm: Option<&str>) -> Option<&'m Value> {
    manifest["frozen"]
        .as_array()?
        .iter()
        .find(|e| e["kind"] == kind && arm.is_none_or(|a| e["arm"] == a))
}

/// The frozen row the manifest lists for `kind`/`arm`, held to the manifest's line sha256.
pub fn frozen_line<'l>(
    lines: &'l [LedgerLine],
    manifest: &Value,
    kind: &str,
    arm: Option<&str>,
) -> Result<&'l LedgerLine, String> {
    let what = format!(
        "{kind}{}",
        arm.map(|a| format!(" arm {a}")).unwrap_or_default()
    );
    let e = manifest_entry(manifest, kind, arm)
        .ok_or_else(|| format!("the manifest does not list {what}"))?;
    lines
        .iter()
        .find(|l| e["line_sha256"] == l.sha256.as_str())
        .ok_or_else(|| format!("no ledger line hashes to the manifest's {what} entry"))
}

/// The base's train-side val features row (B2's identity: weights, config, tokenizer, prefix).
pub fn val_features_row<'l>(lines: &'l [LedgerLine], base: &str) -> Result<&'l Value, String> {
    let kind = format!("job-model-j4-features-{base}");
    let v: Vec<&LedgerLine> = kind_lines(lines, &kind)
        .into_iter()
        .filter(|l| l.row["split"] == "val")
        .collect();
    match v.as_slice() {
        [l] => Ok(&l.row),
        other => Err(format!(
            "{} {base} val features rows; exactly one is required",
            other.len()
        )),
    }
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The snapshot's three files must hash to the base's val features row (`prompt.base`).
pub fn check_snapshot(identity: &Value, snap: &Snapshot) -> Result<(), String> {
    for (field, path) in [
        ("weights_sha256", &snap.weights),
        ("config_sha256", &snap.config),
        ("tokenizer_sha256", &snap.tokenizer),
    ] {
        let got = hex(sha256_file(path).map_err(|e| e.to_string())?);
        if identity[field].as_str() != Some(got.as_str()) {
            return Err(format!(
                "{} hashes to {got}, not the features row's {field}",
                path.display()
            ));
        }
    }
    Ok(())
}

/// The base's supplement and cap-parity rows must pass (`heldout_features.gate`).
pub fn check_base_gate(lines: &[LedgerLine], base: &str) -> Result<(), String> {
    let s = exactly_one(lines, &format!("job-model-j4-ready-supplement-{base}"))?;
    if s.row["verdict"]["verdict"] != "pass" {
        return Err(format!("the {base} readiness supplement row is not pass"));
    }
    let c = exactly_one(lines, &format!("job-model-j4-cap-parity-{base}"))?;
    if c.row["cap_parity"] != "pass" {
        return Err(format!("the {base} cap-parity row is not pass"));
    }
    Ok(())
}

/// The step-3 build's bridge row at `base` must be `equal` and name this binary.
pub fn check_bridge(lines: &[LedgerLine], base: &str, exe: &str) -> Result<(), String> {
    let kind = bridge_kind(base);
    let b = exactly_one(lines, &kind)?;
    if b.row["verdict"] != "equal" || b.row["binary_sha256"] != exe {
        return Err(format!(
            "the {kind} row is not 'equal' for this binary ({})",
            &exe[..12.min(exe.len())]
        ));
    }
    Ok(())
}

/// A checkout's HEAD, refusing changed tracked or untracked paths (features come from clean
/// checkouts only, as `posting_features::run` requires).
pub fn clean_checkout(dir: &Path) -> Result<String, String> {
    let run = |args: &[&str]| -> Result<String, String> {
        let out = Command::new("git")
            .current_dir(dir)
            .args(args)
            .output()
            .map_err(|e| format!("git {args:?} in {}: {e}", dir.display()))?;
        if !out.status.success() {
            return Err(format!("git {args:?} failed in {}", dir.display()));
        }
        String::from_utf8(out.stdout).map_err(|e| e.to_string())
    };
    let head = run(&["rev-parse", "HEAD"])?.trim().to_owned();
    if head.len() != 40 || !head.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("{}: HEAD is not a sha", dir.display()));
    }
    if !run(&["status", "--porcelain"])?.trim().is_empty() {
        return Err(format!(
            "{} has changed paths; features are extracted from clean checkouts only",
            dir.display()
        ));
    }
    Ok(head)
}

// ---------------------------------------------------------------------------------------------
// Head freeze with its val proof (Fable's Q5 ruling).

/// A selected configuration's head-file label, as `run::Config::label` writes it.
pub fn label_of(selected: &Value) -> Result<String, String> {
    let l2 = selected["l2"].as_f64().ok_or("selected config: no l2")?;
    let w = selected["weighting"]
        .as_str()
        .filter(|w| ["none", "inverse_frequency"].contains(w))
        .ok_or("selected config: no registered weighting")?;
    match selected["family"].as_str() {
        Some("linear") => Ok(format!("linear_l2-{l2:e}_{w}")),
        Some("mlp") => {
            let lr = selected["lr"]
                .as_f64()
                .ok_or("selected config: an mlp with no lr")?;
            Ok(format!("mlp_lr-{lr:e}_l2-{l2:e}_{w}"))
        }
        _ => Err("selected config: no registered family".into()),
    }
}

/// Val rows of one slot as the trainer saw them: `x` (`n x d` as cached) and reference options.
pub struct ValSlot<'a> {
    pub slot: &'a str,
    pub n_options: usize,
    pub x: &'a [f32],
    pub refs: &'a [usize],
}

/// Prove one slot's three seed heads: each file's sha256 equals the selection row's and the
/// fits row's `head_sha256`, and its val macro-F1 recomputed through [`Head`] equals the fits
/// row's exactly. Returns the slot's frozen entry.
pub fn prove_slot(
    selection: &LedgerLine,
    fits: &Value,
    val: &ValSlot<'_>,
) -> Result<Value, String> {
    let sel = &selection.row;
    let at = |seed: &Value| {
        format!(
            "arm {} base {} slot {} seed {seed}",
            sel["arm"].as_str().unwrap_or(""),
            sel["base"].as_str().unwrap_or(""),
            val.slot
        )
    };
    let selected = &sel["selected"];
    let label = label_of(selected)?;
    let report_path = PathBuf::from(
        sel["report_path"]
            .as_str()
            .ok_or("the selection row has no report_path")?,
    );
    let report_sha = sha256_hex(
        &std::fs::read(&report_path).map_err(|e| format!("{}: {e}", report_path.display()))?,
    );
    if sel["report_sha256"] != report_sha.as_str() {
        return Err(format!(
            "{}: the report differs from its selection row",
            val.slot
        ));
    }
    let dir = report_path
        .parent()
        .ok_or("the report path has no directory")?;
    let fit = fits["fits"]
        .as_array()
        .and_then(|f| f.iter().find(|f| &f["config"] == selected))
        .ok_or_else(|| {
            format!(
                "{}: the fits row has no fit of the selected config",
                val.slot
            )
        })?;
    let per_seed = sel["per_seed"]
        .as_array()
        .ok_or("the selection row has no per_seed")?;
    let fit_seeds = fit["seeds"].as_array().ok_or("the fit has no seeds")?;
    if per_seed.len() != crate::run::SEEDS.len() || fit_seeds.len() != per_seed.len() {
        return Err(format!("{}: not three seeds", val.slot));
    }
    let mut seeds = Vec::new();
    for (ps, fs) in per_seed.iter().zip(fit_seeds) {
        let seed = &ps["seed"];
        if fs["seed"] != *seed || fs["head_sha256"] != ps["head_sha256"] {
            return Err(format!(
                "{}: the selection and fits rows disagree",
                at(seed)
            ));
        }
        let s = seed.as_u64().ok_or("a seed that is not an integer")?;
        let path = dir.join(format!("{label}_seed{s}.safetensors"));
        let (head, sha) = Head::read(&path, val.n_options)?;
        if ps["head_sha256"] != sha.as_str() {
            return Err(format!("{}: the head file differs from its row", at(seed)));
        }
        let z = head.logits(val.x)?;
        let preds: Vec<usize> = z.iter().map(|r| head.options[argmax(r)]).collect();
        let f1 = macro_f1(&preds, val.refs, val.n_options).value;
        let want = fs["val_macro_f1"]
            .as_f64()
            .ok_or_else(|| format!("{}: no recorded val_macro_f1", at(seed)))?;
        if f1.to_bits() != want.to_bits() {
            return Err(format!(
                "{}: the scorer path's val macro-F1 is not the fits row's (refused; a ruling is \
                 needed to loosen this)",
                at(seed)
            ));
        }
        seeds.push(json!({"seed": s, "head_path": path, "head_sha256": sha,
            "temperature": ps["temperature"], "beta": ps["beta"],
            "temperature_at_bound": ps["temperature_at_bound"],
            "val_macro_f1_reproduced": true}));
    }
    Ok(
        json!({"slot": val.slot, "selection_line_sha256": selection.sha256,
        "selected": selected, "label": label, "seeds": seeds,
        "thresholds_report_path": report_path, "thresholds_report_sha256": report_sha}),
    )
}

/// `job-model-j4-head-frozen-<base>` for one arm: every slot proved, then one row. Refuses if the
/// row exists or a manifest exists.
pub fn freeze_heads(
    lines: &[LedgerLine],
    base: &str,
    arm: Arm,
    slots: &[ValSlot<'_>],
    exe: &str,
) -> Result<Value, String> {
    if !kind_lines(lines, MANIFEST_KIND).is_empty() {
        return Err("the manifest exists: every frozen row is written before it".into());
    }
    let kind = head_frozen_kind(base);
    if lines
        .iter()
        .any(|l| l.row["kind"] == kind.as_str() && l.row["arm"] == arm.name())
    {
        return Err(format!("a {kind} row for arm {} exists", arm.name()));
    }
    let specs = synth_career::fixture()?;
    if slots.len() != specs.len() {
        return Err("the val proof needs every slot".into());
    }
    let mut out = Vec::new();
    let mut trainer = None;
    for (spec, v) in specs.iter().zip(slots) {
        if v.slot != spec.slot {
            return Err("val slots out of fixture order".into());
        }
        let pick = |k: String| -> Result<&LedgerLine, String> {
            let m: Vec<&LedgerLine> = lines
                .iter()
                .filter(|l| {
                    l.row["kind"] == k.as_str()
                        && l.row["arm"] == arm.name()
                        && l.row["slot"] == spec.slot.as_str()
                })
                .collect();
            match m.as_slice() {
                [l] => Ok(l),
                other => Err(format!(
                    "{} {k} rows for arm {} slot {}; exactly one is required",
                    other.len(),
                    arm.name(),
                    spec.slot
                )),
            }
        };
        let sel = pick(format!("job-model-j4-head-selection-{base}"))?;
        let fits = pick(format!("job-model-j4-head-fits-{base}"))?;
        let t = sel.row["trainer_sha256"].clone();
        match &trainer {
            None => trainer = Some(t),
            Some(have) if *have == t => {}
            Some(_) => return Err("the slots name different trainer binaries".into()),
        }
        out.push(prove_slot(sel, &fits.row, v)?);
    }
    let row = json!({"kind": kind, "arm": arm.name(), "base": base, "slots": out,
        "trainer_sha256": trainer, "proving_binary_sha256": exe,
        "proof": "each seed head re-read through head_apply::Head and applied to the base's val cache: file sha256 equal to the selection and fits rows, val macro-F1 bit-equal to the fits row (Fable's Q5 ruling)",
        "line_sha256_rule": "a frozen row is cited by the sha256 of its ledger line's bytes, newline excluded"});
    Ok(row)
}

/// `qd-heads head-freeze`: [`freeze_heads`] over the ledger as it stands, then the row appended,
/// or with `prove_only` the same proof and no write (Fable's ruling of 2026-11-15: the proof
/// before order step 4 goes through this function and leaves the ledger bytes unchanged). A
/// passed prove-only run does not stand in for the freeze's own proof.
pub fn head_freeze(
    ledger: &Path,
    base: &str,
    arm: Arm,
    slots: &[ValSlot<'_>],
    exe: &str,
    prove_only: bool,
) -> Result<Option<Value>, String> {
    let row = freeze_heads(&ledger_lines(ledger)?, base, arm, slots, exe)?;
    if prove_only {
        return Ok(None);
    }
    let row = append_row(ledger, &row)?;
    Ok(Some(row))
}

/// `job-model-j4-freeze-manifest`, once, after every frozen row: every head arm at both bases,
/// arm a, arm d at 2B; arm b, encoder_signal and the regex floor not_run; the comparators and
/// the ceiling with no configuration beyond the amendment.
pub fn manifest_row(lines: &[LedgerLine], exe: &str) -> Result<Value, String> {
    if !kind_lines(lines, MANIFEST_KIND).is_empty() {
        return Err("a manifest row exists: it is written once".into());
    }
    let mut frozen = Vec::new();
    for base in BASES {
        let kind = head_frozen_kind(base);
        for arm in HEAD_ARMS {
            let m: Vec<&LedgerLine> = kind_lines(lines, &kind)
                .into_iter()
                .filter(|l| l.row["arm"] == arm.name())
                .collect();
            let [l] = m.as_slice() else {
                return Err(format!(
                    "{} {kind} rows for arm {}; exactly one is required",
                    m.len(),
                    arm.name()
                ));
            };
            frozen.push(json!({"kind": kind, "arm": arm.name(), "base": base,
                               "line_sha256": l.sha256}));
        }
    }
    for (kind, arm, base) in [
        (crate::floors::FROZEN_KIND, "a", "base-independent"),
        (crate::zero_shot::FROZEN_KIND, "d", "2b"),
    ] {
        let l = exactly_one(lines, kind)?;
        frozen.push(json!({"kind": kind, "arm": arm, "base": base, "line_sha256": l.sha256}));
    }
    let arm_b = exactly_one(lines, ARM_B_NOT_RUN)?;
    if arm_b.row["arm_b"] != "not_run" || arm_b.row["encoder_signal"] != "not_run" {
        return Err(format!("the {ARM_B_NOT_RUN} row does not say not_run"));
    }
    let arm_a = exactly_one(lines, crate::floors::FROZEN_KIND)?;
    if arm_a.row["regex_floor"] != "not_run" {
        return Err("the arm a frozen row does not say the regex floor is not_run".into());
    }
    Ok(json!({"kind": MANIFEST_KIND, "frozen": frozen,
        "not_run": [
            {"what": "arm b", "row_line_sha256": arm_b.sha256},
            {"what": "encoder_signal", "row_line_sha256": arm_b.sha256},
            {"what": "regex floor", "row_line_sha256": arm_a.sha256}],
        "no_configuration": ["d1 comparator", "haiku comparator", "ceiling"],
        "binary_sha256": exe,
        "line_sha256_rule": "sha256 of the ledger line's bytes, newline excluded",
        "rule": "every held-out extraction, scorer and metrics command refuses without exactly one manifest row and refuses an arm it does not list (amendment_2026_11_15_j4_step_11.freeze.manifest)"}))
}

// ---------------------------------------------------------------------------------------------
// Held-out features.

/// The held-out pairs file of `set`, held to the j2 pairs row's pins.
pub fn heldout_file(build_root: &Path, j2: &Path, set: &str) -> Result<(String, Vec<u8>), String> {
    let file = format!("{}.jsonl", set_name(set)?);
    if !TEST_FILES.contains(&file.as_str()) {
        return Err(format!("{file} is not a test file"));
    }
    let rows = ledger_lines(j2)?;
    let pairs = exactly_one(&rows, "job-model-j2-pairs")?;
    let held = build_root.join("heldout").join("pairs");
    let report = pairs.row["held_report_sha256"]
        .as_str()
        .ok_or("j2 pairs row: no held_report_sha256")?;
    read_pinned(&held.join("report.json"), report)?;
    let want = pairs.row["files_heldout"][&file]["sha256"]
        .as_str()
        .ok_or_else(|| format!("j2 pairs row: no sha256 for {file}"))?;
    let bytes = read_pinned(&held.join(&file), want)?;
    Ok((file, bytes))
}

/// Rendered, cut, deduplicated texts of the eval lines, and each line's place.
pub struct Prepared {
    pub texts: Vec<Text>,
    /// (line number, feature row, byte cut, token cut), one per eval line.
    pub index: Vec<(usize, usize, bool, bool)>,
}

pub fn prepare(tok: &tokenizers::Tokenizer, lines: &[EvalLine]) -> Result<Prepared, String> {
    let mut texts: Vec<Text> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut index = Vec::with_capacity(lines.len());
    for l in lines {
        let t = render_and_cut(tok, &l.title, &l.location, &l.description)
            .map_err(|e| format!("{} line {}: {e}", l.source, l.line))?;
        let f = match at.get(&t.sha256) {
            Some(&f) => f,
            None => {
                at.insert(t.sha256.clone(), texts.len());
                texts.push(t.clone());
                texts.len() - 1
            }
        };
        index.push((l.line, f, t.byte_cut, t.token_cut));
    }
    if texts.is_empty() {
        return Err("no eval line to extract".into());
    }
    Ok(Prepared { texts, index })
}

pub struct FeatureInputs<'a> {
    pub build_root: &'a Path,
    pub ledger: &'a Path,
    pub j2_ledger: &'a Path,
    pub base: &'a str,
    pub set: &'a str,
    pub snapshot: &'a Snapshot,
    pub ojas_checkout: &'a Path,
    pub tessl_checkout: &'a Path,
}

pub fn features_dir(build_root: &Path, base: &str, set: &str) -> PathBuf {
    build_root
        .join("heldout")
        .join("features")
        .join(base)
        .join(set)
}

/// `qd-heads heldout-features`: one base, one test set, once. Returns the ledger row (already
/// appended). The cache's ids are `sha256:` of the rendered text: no key is in it.
pub fn extract(
    inp: &FeatureInputs<'_>,
    forward: Forward<'_>,
    exe: &str,
    code_commit: &str,
) -> Result<Value, String> {
    let set = set_name(inp.set)?;
    let model = model_name(inp.base)?;
    let lines = ledger_lines(inp.ledger)?;
    manifest(&lines)?;
    check_base_gate(&lines, inp.base)?;
    check_bridge(&lines, inp.base, exe)?;
    let feat = val_features_row(&lines, inp.base)?;
    let identity = feat["identity"].clone();
    check_snapshot(&identity, inp.snapshot)?;
    let kind = features_kind(inp.base);
    if lines
        .iter()
        .any(|l| l.row["kind"] == kind.as_str() && l.row["set"] == set)
    {
        return Err(format!("a {kind} row for {set} exists: extracted once"));
    }
    let out = features_dir(inp.build_root, inp.base, set);
    if out.exists() {
        return Err(format!("{} exists; look at it first", out.display()));
    }
    let ojas_head = clean_checkout(inp.ojas_checkout)?;
    let tessl_head = clean_checkout(inp.tessl_checkout)?;
    if identity["ojas_head"] != ojas_head.as_str() || identity["tessl_head"] != tessl_head.as_str()
    {
        return Err("the ojas or tessl checkout is not the one the base's features ran on".into());
    }
    let (file, bytes) = heldout_file(inp.build_root, inp.j2_ledger, set)?;
    let specs: Vec<Spec> = synth_career::fixture()?;
    let eval = eval_lines(&file, &bytes, &specs)?;
    drop(bytes);
    let tok_bytes = std::fs::read(&inp.snapshot.tokenizer)
        .map_err(|e| format!("{}: {e}", inp.snapshot.tokenizer.display()))?;
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|_| "the tokenizer does not load".to_owned())?;
    let prepared = prepare(&tok, &eval)?;
    drop(eval);
    let rows: Vec<&[u32]> = prepared.texts.iter().map(|t| t.tokens.as_slice()).collect();
    let (vectors, hidden, prefix) = forward(&rows)?;
    if vectors.len() != prepared.texts.len() || vectors.iter().any(|v| v.len() != hidden) {
        return Err("the forward returned the wrong number or width of vectors".into());
    }
    if identity["tower_prefix"] != prefix.as_str() {
        return Err("the tower prefix differs from the base's features row".into());
    }
    let counts = json!({
        "rows": prepared.index.len(),
        "distinct_texts": prepared.texts.len(),
        "byte_cut_rows": prepared.index.iter().filter(|i| i.2).count(),
        "token_cut_rows": prepared.index.iter().filter(|i| i.3).count(),
        "distinct_byte_cut": prepared.texts.iter().filter(|t| t.byte_cut).count(),
        "distinct_token_cut": prepared.texts.iter().filter(|t| t.token_cut).count(),
        "longest_full_tokens": prepared.texts.iter().map(|t| t.full_tokens).max().unwrap_or(0),
    });
    let mut report_sha = String::new();
    let mut vec_sha = String::new();
    let parent = out.parent().ok_or("the features directory has no parent")?;
    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    files::write_new_dir(&out, |dir| {
        let ids: Vec<String> = prepared
            .texts
            .iter()
            .map(|t| format!("sha256:{}", t.sha256))
            .collect();
        write_features(dir, &ids, &vectors)?;
        let lp = dir.join(qd_span_extract::cache::LAYOUT);
        let mut layout: Value =
            serde_json::from_slice(&std::fs::read(&lp).map_err(|e| e.to_string())?)
                .map_err(|e| format!("layout: {e}"))?;
        layout["j4"] = json!({"format": FEATURES_FORMAT, "split": set, "base": model,
            "text_mode": qd_prep::vani_pool::TEXT_SCREEN_MODE,
            "render": "synth_career::render(title, location, description, \"\"): screened with vani_pool::TEXT_SCREEN_MODE",
            "cut": "tokenizer.json add_special_tokens false, first 4,096 tokens kept; feature at the last kept token",
            "rows": "uniform-sample career.jd_triage lines with a Sonnet teacher reading of at least one jd slot",
            "tokenizer_sha256": identity["tokenizer_sha256"], "config_sha256": identity["config_sha256"],
            "weights_sha256": identity["weights_sha256"], "tower_prefix": prefix,
            "ojas_head": ojas_head, "tessl_head": tessl_head, "counts": counts});
        std::fs::write(&lp, format!("{layout}\n")).map_err(|e| e.to_string())?;
        let mut index = String::new();
        for (line, f, bc, tc) in &prepared.index {
            index.push_str(
                &json!({"source": file, "line": line, "feature": f, "byte_cut": bc,
                        "token_cut": tc})
                .to_string(),
            );
            index.push('\n');
        }
        files::write_synced_new(&dir.join("index.jsonl"), index.as_bytes())?;
        let report = json!({"format": FEATURES_FORMAT, "split": set, "hidden": hidden,
            "counts": counts, "binary_sha256": exe});
        let body = format!("{report}\n");
        files::write_synced_new(&dir.join("report.json"), body.as_bytes())?;
        report_sha = sha256_hex(body.as_bytes());
        for name in [
            qd_span_extract::cache::LAYOUT,
            qd_span_extract::posting::VEC,
            qd_span_extract::cache::ROWS,
            "index.jsonl",
            "report.json",
        ] {
            set_read_only(&dir.join(name))?;
        }
        vec_sha =
            hex(sha256_file(&dir.join(qd_span_extract::posting::VEC)).map_err(|e| e.to_string())?);
        Ok(())
    })?;
    let row = json!({"kind": kind, "base": model, "set": set, "dir": out,
        "report_sha256": report_sha, "vec_sha256": vec_sha, "counts": counts,
        "held_file": file, "binary_sha256": exe, "code_commit": code_commit,
        "identity": {"weights_sha256": identity["weights_sha256"],
            "config_sha256": identity["config_sha256"],
            "tokenizer_sha256": identity["tokenizer_sha256"], "tower_prefix": prefix,
            "ojas_head": ojas_head, "tessl_head": tessl_head},
        "note": "counts only; mode 0444 under heldout/, which gate::admit and fit refuse (rule 3)"});
    let row = append_row(inp.ledger, &row)?;
    Ok(row)
}

/// The bridge row at `base`: [`crate::arm_d::bridge_row`]'s comparison under this kind, with the
/// reference caches named honestly (at 0.8B they were written by cb35302e and reproduced by B2).
pub fn bridge_row(
    base: &str,
    ours: &BTreeMap<String, PathBuf>,
    theirs: &BTreeMap<String, PathBuf>,
    exe: &str,
    reference_binary: &str,
    reference_note: &str,
) -> Result<Value, String> {
    let mut row = crate::arm_d::bridge_row(ours, theirs, exe, reference_binary)?;
    let obj = row
        .as_object_mut()
        .ok_or("the bridge row is not an object")?;
    obj.remove("b2_sha256");
    obj.insert("kind".into(), json!(bridge_kind(base)));
    obj.insert("base".into(), json!(model_name(base)?));
    obj.insert("reference_binary_sha256".into(), json!(reference_binary));
    obj.insert("reference".into(), json!(reference_note));
    obj.insert(
        "rule".into(),
        json!("verdict on vec.f32 sha256 of the cap-rows fixture and the base's val cache (amendment_2026_11_15_j4_step_11.heldout_features.binary); the files' 'b2' key is the reference cache"),
    );
    Ok(row)
}
