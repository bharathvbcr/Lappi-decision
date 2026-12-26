//! The Mac-side scorer's wrapper for the job-model-lora-quick2 arm (Fable's design ruling of
//! 2026-11-19, section 3; the registration's `amendment_2026_11_19_exception_in_force_and_training_readings.
//! scoring_readings`): render, select, freeze, supplement, the held-out door, the join and the report.
//!
//! The forward is not here. It is `tools/job_lora_score.py` (MPS, bf16, no fp32 fallback), run per
//! adapter on label-free rows. This module owns what surrounds it:
//!
//! * [`render`]: val and held-out prompts as `qd-quick2-eval-rows.v1` (`{i, slot, ids, k, letters}`, no
//!   label), through `zero_shot::slot_prompts` with the empty target summary (the arm is registered
//!   bare; `read_branch` is never called). They sit under `heldout/quick2/<set>/`, a path segment every
//!   training producer refuses, with a Mac-only `index.jsonl` joining each ordinal to file, line and
//!   slot. Labels are never written; selection re-derives val references from the pinned source.
//! * [`select_epoch`] and [`freeze`]: per seed x epoch x slot val macro-F1, the epoch is the argmax of the
//!   unweighted mean of the 12 seed x slot cells (ties to the earlier epoch), per-seed per-slot
//!   temperatures by `run::calibrate` at that epoch, and the `job-model-lora-quick2-frozen` row, once.
//!   Refused unless all nine adapters match their seeds' completed ledger rows and every letter logit
//!   among a row's first K is finite.
//! * [`supplement_row`] and [`heldout_pass`]: the held-out door, one invocation per test set, all or
//!   nothing: it refuses without the J1 key, the J4 freeze manifest, the frozen row and a supplement
//!   row naming the set, and refuses an existing output, a second read and a second death.
//! * [`records_pass`] and [`report_row`]: the join with arm c's 2B records, and the comparison beside
//!   arm d (`2b/d`) and arm c (`2b/c`) through `decisions::{load, Engine, compare}`, read one way only.
//!
//! Ledgers: the J4 and J2 ledgers are read, never written; every row this module writes goes to the
//! quick2 ledger (`ledger/job-model-lora-quick2-2026-11-19.jsonl`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use qd_prep::files;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_span_extract::posting_features::{Split as FeatSplit, read_sources};
use qd_train::posting_head::metrics::{argmax, macro_f1};
use serde_json::{Value, json};

use crate::arm_d::Snapshot;
use crate::binn_heldout::{file_sha256, one_way};
use crate::heldout::{LedgerLine, exactly_one, ledger_lines, manifest, set_name};
use crate::run::{append_row, calibrate, calibrate_oof};
use crate::score::{SCORES_KIND as ARM_C_SCORES_KIND, seed_entry};
use crate::zero_shot::{EvalLine, added_ids, eval_lines, letter_ids, slot_prompts};

pub const ARM: &str = "lora_quick2";
/// The arm's label in the decisions' world, beside `2b/c` and `2b/d`.
pub const ARM_LABEL: &str = "2b/lora_quick2";
pub const FAMILY: &str = "job-model-lora-quick2";
pub const REGISTRATION_REL: &str = "campaign/job-model-lora-quick2-preregistered.json";
pub const REGISTRATION_NAME: &str = "job-model-lora-quick2-2026-11-19";
pub const READINGS_AMENDMENT: &str =
    "amendment_2026_11_19_exception_in_force_and_training_readings";
/// Versioned v2 LoRA arm registration binding (Path B, Fable ruling 2026-11-28).
pub const V2_ARM: &str = "lora_v2";
pub const V2_ARM_LABEL: &str = "2b/lora_v2";
pub const V2_FAMILY: &str = "job-model-lora-v2";
pub const V2_REGISTRATION_REL: &str = "campaign/job-model-lora-v2-preregistered.json";
pub const V2_REGISTRATION_NAME: &str = "job-model-lora-v2-2026-12-19";
pub const V2_SCORING_SECTION: &str = "scoring_readings";
pub const V2_TRAIN_KIND: &str = "job-model-lora-v2-train";
pub const V2_FROZEN_KIND: &str = "job-model-lora-v2-frozen";
pub const V2_SUPPLEMENT_KIND: &str = "job-model-lora-v2-supplement";
pub const V2_HELDOUT_KIND: &str = "job-model-lora-v2-heldout-logits";
pub const V2_DEATH_KIND: &str = "job-model-lora-v2-death";
pub const V2_SCORES_KIND: &str = "job-model-lora-v2-heldout-scores";
pub const V2_REPORT_KIND: &str = "job-model-lora-v2-report";
pub const V2_NOT_RUN_KIND: &str = "job-model-lora-v2-heldout-not-run";
/// The J1 key that admits this arm to one held-out read per test set.
pub const J1_KEY: &str = "amendment_2026_11_19_lora_quick2_supplement";
/// The J1 key that would admit the v2 arm. Quick2's ruling does not cover v2, so v2 has its own
/// key; no such amendment is in `campaign/job-model-preregistered.json` until the owner writes it.
pub const V2_J1_KEY: &str = "amendment_lora_v2_supplement";
/// The owner approvals the v2 registration must carry, each by id.
pub const V2_PREREQUISITE_IDS: [&str; 4] = [
    "v2_arm_registration",
    "training_host_ruling_12",
    "epoch_selection_on_val",
    "d1_eval_amendment_2",
];
/// The rows v2's OOF calibration is fitted on. The registration's scope also allows train;
/// `freeze` reads val alone, and the row says so.
pub const OOF_POOL: &str = "val";
pub const ROWS_FORMAT: &str = "qd-quick2-eval-rows.v1";
pub const SHARDS_FORMAT: &str = "qd-quick2-eval-shards.v1";
pub const LOGITS_FORMAT: &str = "qd-quick2-letter-logits.v1";
pub const VAL_REPORT_FORMAT: &str = "qd-quick2-val-report.v1";
pub const TRAIN_KIND: &str = "job-model-lora-quick2-train";
pub const FROZEN_KIND: &str = "job-model-lora-quick2-frozen";
pub const SUPPLEMENT_KIND: &str = "job-model-lora-quick2-supplement";
pub const HELDOUT_KIND: &str = "job-model-lora-quick2-heldout-logits";
pub const DEATH_KIND: &str = "job-model-lora-quick2-death";
pub const SCORES_KIND: &str = "job-model-lora-quick2-heldout-scores";
pub const REPORT_KIND: &str = "job-model-lora-quick2-report";
/// A held-out set declared not run after a death (the 2026-11-22 ruling); the door then refuses it.
pub const NOT_RUN_KIND: &str = "job-model-lora-quick2-heldout-not-run";
/// The ruling behind the held-out departure: Fable's choice B under the owner's "Ask fable".
pub const HELDOUT_RULING: &str =
    "AUDIT/job-model-2026-11-09/owner-ruling-2026-11-22-quick2-heldout.md";
/// The per-shard wall-clock cap the door passes: 14,400 s.
pub const PER_SHARD_CAP_S: u64 = 14_400;
/// Alias preserved for compatibility with earlier references (`test_employer` cap = 14,400 s).
pub const TEST_EMPLOYER_CAP_S: u64 = PER_SHARD_CAP_S;
/// Extended wall-clock cap for `test_time`: 12 h, the scorer's ceiling
/// (`tools/job_lora_score.py::MAX_CAP_S`; the scorer refuses any `--wall-clock-cap-s` above it),
/// so the full ~10k-row `test_time` split completes without hitting the 7,200 s default cap.
pub const TEST_TIME_CAP_S: u64 = 12 * 3600;
/// Registered total-wall-time budget for `test_time` (72 h across all three adapters).
pub const TEST_TIME_BUDGET_S: u64 = 72 * 3600;
/// Registered total-wall-time budget for `test_employer` (10 h across all three adapters).
pub const TEST_EMPLOYER_BUDGET_S: u64 = 10 * 3600;
/// Default contiguous fixed-size ordinal shard size (rows per shard).
pub const DEFAULT_SHARD_ROWS: usize = 4_000;

/// Hygiene wall-clock cap per held-out set: `test_employer` gets [`TEST_EMPLOYER_CAP_S`] and
/// `test_time` gets [`TEST_TIME_CAP_S`] (up from the old 7,200 s default cap that timed out).
pub fn heldout_cap_hygiene(set: &str) -> Option<u64> {
    match set {
        "test_employer" => Some(TEST_EMPLOYER_CAP_S),
        "test_time" => Some(TEST_TIME_CAP_S),
        _ => None,
    }
}
pub const SEEDS: [u64; 3] = [0, 1, 2];
pub const EPOCHS: [u64; 3] = [1, 2, 3];
/// A held-out read whose forward died twice is not made a third time: the arm is val-only.
pub const MAX_DEATHS: usize = 2;
pub const TEST_SETS: [&str; 2] = ["test_time", "test_employer"];
const MAX_RECORDS_BYTES: u64 = 1 << 30;
const MAX_SMALL_BYTES: u64 = 64 << 20;
const MAX_LEDGER_BYTES: u64 = 1 << 30;

fn is_sha(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Which pre-registered LoRA scoring binding is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationVersion {
    Quick2,
    V2,
}

impl RegistrationVersion {
    pub fn registration_rel(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => REGISTRATION_REL,
            RegistrationVersion::V2 => V2_REGISTRATION_REL,
        }
    }

    pub fn arm(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => ARM,
            RegistrationVersion::V2 => V2_ARM,
        }
    }

    pub fn arm_label(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => ARM_LABEL,
            RegistrationVersion::V2 => V2_ARM_LABEL,
        }
    }

    pub fn family(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => FAMILY,
            RegistrationVersion::V2 => V2_FAMILY,
        }
    }

    pub fn train_kind(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => TRAIN_KIND,
            RegistrationVersion::V2 => V2_TRAIN_KIND,
        }
    }

    pub fn frozen_kind(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => FROZEN_KIND,
            RegistrationVersion::V2 => V2_FROZEN_KIND,
        }
    }

    pub fn supplement_kind(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => SUPPLEMENT_KIND,
            RegistrationVersion::V2 => V2_SUPPLEMENT_KIND,
        }
    }

    pub fn heldout_kind(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => HELDOUT_KIND,
            RegistrationVersion::V2 => V2_HELDOUT_KIND,
        }
    }

    pub fn death_kind(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => DEATH_KIND,
            RegistrationVersion::V2 => V2_DEATH_KIND,
        }
    }

    pub fn scores_kind(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => SCORES_KIND,
            RegistrationVersion::V2 => V2_SCORES_KIND,
        }
    }

    pub fn report_kind(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => REPORT_KIND,
            RegistrationVersion::V2 => V2_REPORT_KIND,
        }
    }

    pub fn not_run_kind(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => NOT_RUN_KIND,
            RegistrationVersion::V2 => V2_NOT_RUN_KIND,
        }
    }

    /// The J1 amendment that admits this arm to its held-out reads.
    pub fn j1_key(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => J1_KEY,
            RegistrationVersion::V2 => V2_J1_KEY,
        }
    }

    pub fn is_quick(self) -> bool {
        matches!(self, RegistrationVersion::Quick2)
    }

    pub fn set_dir_segment(self) -> &'static str {
        match self {
            RegistrationVersion::Quick2 => "quick2",
            RegistrationVersion::V2 => "lora_v2",
        }
    }
}

/// The registration file, held to the readings this arm scores under.
pub struct Registration {
    pub sha256: String,
    pub label: String,
    pub data: Value,
    pub version: RegistrationVersion,
}

pub fn load_registration(path: &Path) -> Result<Registration, String> {
    let bytes = files::read_bounded(path, MAX_SMALL_BYTES, "the LoRA registration")?;
    let data: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: not JSON: {e}", path.display()))?;
    let version = if data["name"] == REGISTRATION_NAME {
        if !data[READINGS_AMENDMENT].is_object() {
            return Err(format!(
                "{READINGS_AMENDMENT} is not in the registration: its scoring readings are not in force"
            ));
        }
        RegistrationVersion::Quick2
    } else if data["name"] == V2_REGISTRATION_NAME {
        if !data[V2_SCORING_SECTION].is_object() {
            return Err(format!(
                "{V2_SCORING_SECTION} is not in the v2 registration: its scoring readings are absent"
            ));
        }
        RegistrationVersion::V2
    } else {
        return Err(format!(
            "{} is neither {REGISTRATION_NAME} nor {V2_REGISTRATION_NAME}",
            path.display()
        ));
    };
    let label = data["label_on_every_row"]
        .as_str()
        .filter(|l| !l.trim().is_empty())
        .ok_or("the registration has no label_on_every_row")?
        .to_owned();
    Ok(Registration {
        sha256: sha256_hex(&bytes),
        label,
        data,
        version,
    })
}

/// Refuse v2 ledger or held-out execution unless `prerequisites_pending_owner_approval` lists every
/// one of [`V2_PREREQUISITE_IDS`] and every item in it has status `"approved"`. A missing block, an
/// empty list or a missing id is a refusal, not a pass.
/// Quick2 registrations have no such prerequisite gate and always pass.
pub fn check_v2_prerequisites(reg: &Registration) -> Result<(), String> {
    if reg.version != RegistrationVersion::V2 {
        return Ok(());
    }
    let items = reg.data["prerequisites_pending_owner_approval"]["items"]
        .as_array()
        .ok_or(
            "refused: the v2 registration has no prerequisites_pending_owner_approval items array",
        )?;
    let missing: Vec<&str> = V2_PREREQUISITE_IDS
        .into_iter()
        .filter(|id| !items.iter().any(|item| item["id"] == *id))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "refused: v2 prerequisites missing from the registration: [{}]",
            missing.join(", ")
        ));
    }
    let mut pending = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let id = item.get("id").and_then(Value::as_str).unwrap_or("unknown");
        let status = item
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("pending_owner_approval");
        if status != "approved" {
            pending.push(format!("{id} (item {idx}: {status})"));
        }
    }
    if !pending.is_empty() {
        return Err(format!(
            "refused: v2 prerequisites pending owner approval: [{}]",
            pending.join(", ")
        ));
    }
    Ok(())
}

/// Infer the active [`RegistrationVersion`] from existing rows in a LoRA ledger.
/// Defaults to [`RegistrationVersion::Quick2`] when no v2 rows are present.
pub fn detect_version_from_ledger(rows: &[LedgerLine]) -> RegistrationVersion {
    if rows.iter().any(|l| {
        matches!(
            l.row["kind"].as_str(),
            Some(
                V2_TRAIN_KIND
                    | V2_FROZEN_KIND
                    | V2_SUPPLEMENT_KIND
                    | V2_HELDOUT_KIND
                    | V2_DEATH_KIND
                    | V2_SCORES_KIND
                    | V2_REPORT_KIND
                    | V2_NOT_RUN_KIND
            )
        )
    }) {
        RegistrationVersion::V2
    } else {
        RegistrationVersion::Quick2
    }
}

// ---------------------------------------------------------------------------------------------
// Paths.

/// `<build>/heldout/<segment>/<set>`: val too, so every training producer refuses it.
pub fn set_dir_for(build_root: &Path, version: RegistrationVersion, set: &str) -> PathBuf {
    build_root
        .join("heldout")
        .join(version.set_dir_segment())
        .join(set)
}

/// `<build>/heldout/quick2/<set>`: val too, so every training producer refuses it.
pub fn set_dir(build_root: &Path, set: &str) -> PathBuf {
    set_dir_for(build_root, RegistrationVersion::Quick2, set)
}

pub fn val_logits_dir_for(
    build_root: &Path,
    version: RegistrationVersion,
    seed: u64,
    epoch: u64,
) -> PathBuf {
    set_dir_for(build_root, version, "val")
        .join("logits")
        .join(format!("seed{seed}-epoch{epoch}"))
}

pub fn val_logits_dir(build_root: &Path, seed: u64, epoch: u64) -> PathBuf {
    val_logits_dir_for(build_root, RegistrationVersion::Quick2, seed, epoch)
}

fn sibling(dir: &Path, suffix: &str) -> PathBuf {
    PathBuf::from(format!("{}{suffix}", dir.display()))
}

fn write_new(path: &Path, bytes: &[u8], mode: u32) -> Result<(), String> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(bytes)
        .and_then(|()| f.sync_all())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
        .map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------------------------------------
// Eval lines.

/// Val's eval lines, as arm d's val run reads them: the j2 pairs row's pinned report and files.
pub fn val_lines(
    build_root: &Path,
    j2_ledger: &Path,
    specs: &[Spec],
) -> Result<(Vec<EvalLine>, String), String> {
    let rows = ledger_lines(j2_ledger)?;
    let pairs = exactly_one(&rows, "job-model-j2-pairs")?;
    let report = pairs.row["report_sha256"]
        .as_str()
        .ok_or("j2 pairs row: no report_sha256")?;
    let (sources, _) = read_sources(FeatSplit::Val, &build_root.join("pairs"), report)?;
    let mut lines = Vec::new();
    let mut pins = String::new();
    for s in &sources {
        pins.push_str(&format!("{}:{}\n", s.rel, sha256_hex(&s.bytes)));
        lines.extend(eval_lines(&s.rel, &s.bytes, specs)?);
    }
    Ok((lines, sha256_hex(pins.as_bytes())))
}

/// A test set's eval lines, from the j2 pairs row's pinned held-out file.
pub fn test_lines(
    build_root: &Path,
    j2_ledger: &Path,
    set: &str,
    specs: &[Spec],
) -> Result<(Vec<EvalLine>, String), String> {
    let (file, bytes) = crate::heldout::heldout_file(build_root, j2_ledger, set)?;
    Ok((eval_lines(&file, &bytes, specs)?, sha256_hex(&bytes)))
}

// ---------------------------------------------------------------------------------------------
// Render.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    pub i: usize,
    pub source: String,
    pub line: usize,
    /// The fixture slot name (`role_fit`); the rows carry the family (`career.jd_role_fit`).
    pub slot: String,
}

pub struct RenderInputs<'a> {
    pub set: &'a str,
    pub lines: &'a [EvalLine],
    pub specs: &'a [Spec],
    pub tok: &'a tokenizers::Tokenizer,
    pub registration: &'a Registration,
    pub base_safetensors_sha256: &'a str,
    pub tokenizer_json_sha256: &'a str,
    pub source_sha256: &'a str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardInfo {
    pub index: usize,
    pub start: usize,
    pub end: usize,
    pub rows: usize,
    pub dir: PathBuf,
    pub manifest_sha256: String,
    pub rows_sha256: String,
}

pub struct Rendered {
    pub dir: PathBuf,
    pub manifest_sha256: String,
    pub rows: usize,
    pub by_slot: BTreeMap<String, usize>,
    pub shards: Vec<ShardInfo>,
}

/// Render `inp.lines` into `out` (a set directory under a held-out segment, which must not exist),
/// through a sibling `.partial` renamed once. Every eval line with a reading for a slot gets that
/// slot's bare prompt; a refused prompt refuses the render.
pub fn render(inp: &RenderInputs<'_>, out: &Path) -> Result<Rendered, String> {
    render_sharded(inp, out, None)
}

/// Render `inp.lines` into `out`, optionally also emitting contiguous fixed-size ordinal shards
/// under `out/shards/shard-XXXX/`, each re-based to 0-based ordinals with its own `manifest.json`
/// and `rows.jsonl` (label-free, `EVAL_ROW_KEYS` only) so every shard passes `admit_eval_rows`.
pub fn render_sharded(
    inp: &RenderInputs<'_>,
    out: &Path,
    shard_rows: Option<usize>,
) -> Result<Rendered, String> {
    // The positive predicate: a marker segment and no '..' (refuse_training_input reads any error
    // as held-out, and 'heldout/../plain' would pass it).
    qd_prep::heldout::check_held_out_path(out).map_err(|e| format!("the rows directory: {e}"))?;
    if let Some(0) = shard_rows {
        return Err("shard_rows must be positive".into());
    }
    if out.exists() {
        return Err(format!("{} exists: rendered once", out.display()));
    }
    let partial = sibling(out, ".partial");
    if partial.exists() {
        return Err(format!(
            "{} exists from an interrupted render; look at it first",
            partial.display()
        ));
    }
    let rendered = render_into(inp, &partial, shard_rows);
    match rendered {
        Ok(mut r) => {
            std::fs::rename(&partial, out).map_err(|e| format!("{}: {e}", out.display()))?;
            for s in &mut r.shards {
                if let Ok(rel) = s.dir.strip_prefix(&partial) {
                    s.dir = out.join(rel);
                }
            }
            r.dir = out.to_path_buf();
            Ok(r)
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&partial);
            Err(e)
        }
    }
}

/// Unified render path supporting explicit prompt template and description redaction parity
/// between job-matching training and evaluation.
pub fn render_into_unified(
    inp: &RenderInputs<'_>,
    dir: &Path,
    prompt_mode: &crate::zero_shot::PromptMode,
    redaction: crate::zero_shot::RedactionMode,
) -> Result<Rendered, String> {
    let letters = letter_ids(inp.tok)?;
    let added = added_ids(inp.tok);
    let mut rows = String::new();
    let mut index = String::new();
    let mut by_slot = BTreeMap::new();
    let mut max_len = 0usize;
    let mut n = 0usize;
    for spec in inp.specs {
        let k = spec.options.len();
        let (prompts, counts) = crate::zero_shot::slot_prompts_unified(
            inp.tok,
            &added,
            spec,
            inp.lines,
            prompt_mode,
            redaction,
        )?;
        for (li, p) in prompts {
            max_len = max_len.max(p.ids.len());
            rows.push_str(
                &json!({"i": n, "slot": spec.task, "ids": p.ids, "k": k, "letters": &letters[..k]})
                    .to_string(),
            );
            rows.push('\n');
            index.push_str(
                &json!({"i": n, "source": inp.lines[li].source, "line": inp.lines[li].line,
                        "slot": spec.slot})
                .to_string(),
            );
            index.push('\n');
            n += 1;
        }
        by_slot.insert(spec.slot.clone(), counts.rows);
    }
    if n == 0 {
        return Err("no eval prompt".into());
    }
    let prompt_desc = match prompt_mode {
        crate::zero_shot::PromptMode::Bare => "bare: empty target summary, as registered",
        crate::zero_shot::PromptMode::Summary(_) => "summary: verified target summary prepended",
    };
    let text_desc = match redaction {
        crate::zero_shot::RedactionMode::Raw => "raw eval descriptions (train rows were redacted)",
        crate::zero_shot::RedactionMode::Redact => {
            "redacted eval descriptions (unified with train redaction)"
        }
    };
    let reg_rel = inp.registration.version.registration_rel();
    let manifest = format!(
        "{}\n",
        json!({"format": ROWS_FORMAT, "rows_scope": "eval", "set": inp.set,
            "registration": reg_rel, "registration_sha256": inp.registration.sha256,
            "prompt": prompt_desc,
            "prompt_mode": prompt_mode.label(),
            "text": text_desc,
            "redaction": redaction.as_str(),
            "pins": {"base_safetensors_sha256": inp.base_safetensors_sha256,
                     "tokenizer_json_sha256": inp.tokenizer_json_sha256},
            "source_sha256": inp.source_sha256,
            "counts": {"rows": n, "by_slot": by_slot, "max_len": max_len},
            "files": [{"name": "rows.jsonl", "sha256": sha256_hex(rows.as_bytes()),
                       "bytes": rows.len()}]})
    );
    let rows_dir = dir.join("rows");
    std::fs::create_dir_all(&rows_dir).map_err(|e| format!("{}: {e}", rows_dir.display()))?;
    write_new(&rows_dir.join("rows.jsonl"), rows.as_bytes(), 0o444)?;
    write_new(&rows_dir.join("manifest.json"), manifest.as_bytes(), 0o444)?;
    write_new(&dir.join("index.jsonl"), index.as_bytes(), 0o400)?;
    Ok(Rendered {
        dir: dir.to_path_buf(),
        manifest_sha256: sha256_hex(manifest.as_bytes()),
        rows: n,
        by_slot,
        shards: Vec::new(),
    })
}

struct PromptRow {
    slot_name: String,
    task: String,
    ids: Vec<u32>,
    k: usize,
    letters: Vec<u32>,
}

fn render_into(
    inp: &RenderInputs<'_>,
    dir: &Path,
    shard_rows: Option<usize>,
) -> Result<Rendered, String> {
    let letters = letter_ids(inp.tok)?;
    let added = added_ids(inp.tok);
    let mut rows = String::new();
    let mut index = String::new();
    let mut by_slot = BTreeMap::new();
    let mut max_len = 0usize;
    let mut n = 0usize;
    let mut prompt_rows: Vec<PromptRow> = Vec::new();
    for spec in inp.specs {
        let k = spec.options.len();
        // The bare prompt: summary "" (the registered render; arm d's rows were summary-verified).
        let (prompts, counts) = slot_prompts(inp.tok, &added, spec, inp.lines, "")?;
        for (li, p) in prompts {
            max_len = max_len.max(p.ids.len());
            rows.push_str(
                &json!({"i": n, "slot": spec.task, "ids": p.ids, "k": k, "letters": &letters[..k]})
                    .to_string(),
            );
            rows.push('\n');
            index.push_str(
                &json!({"i": n, "source": inp.lines[li].source, "line": inp.lines[li].line,
                        "slot": spec.slot})
                .to_string(),
            );
            index.push('\n');
            if shard_rows.is_some() {
                prompt_rows.push(PromptRow {
                    slot_name: spec.slot.clone(),
                    task: spec.task.clone(),
                    ids: p.ids,
                    k,
                    letters: letters[..k].to_vec(),
                });
            }
            n += 1;
        }
        by_slot.insert(spec.slot.clone(), counts.rows);
    }
    if n == 0 {
        return Err("no eval prompt".into());
    }
    let reg_rel = inp.registration.version.registration_rel();
    let manifest = format!(
        "{}\n",
        json!({"format": ROWS_FORMAT, "rows_scope": "eval", "set": inp.set,
            "registration": reg_rel, "registration_sha256": inp.registration.sha256,
            "prompt": "bare: empty target summary, as registered",
            "text_mode": qd_prep::vani_pool::TEXT_SCREEN_MODE,
            "text": "eval descriptions screened with vani_pool::TEXT_SCREEN_MODE (matching train)",
            "pins": {"base_safetensors_sha256": inp.base_safetensors_sha256,
                     "tokenizer_json_sha256": inp.tokenizer_json_sha256},
            "source_sha256": inp.source_sha256,
            "counts": {"rows": n, "by_slot": by_slot, "max_len": max_len},
            "files": [{"name": "rows.jsonl", "sha256": sha256_hex(rows.as_bytes()),
                       "bytes": rows.len()}]})
    );
    let manifest_sha256 = sha256_hex(manifest.as_bytes());
    let rows_dir = dir.join("rows");
    std::fs::create_dir_all(&rows_dir).map_err(|e| format!("{}: {e}", rows_dir.display()))?;
    write_new(&rows_dir.join("rows.jsonl"), rows.as_bytes(), 0o444)?;
    write_new(&rows_dir.join("manifest.json"), manifest.as_bytes(), 0o444)?;
    // Mac-only: the join key from ordinals to places. It carries no label.
    write_new(&dir.join("index.jsonl"), index.as_bytes(), 0o400)?;
    let mut shards = Vec::new();
    if let Some(sr) = shard_rows {
        let shards_root = dir.join("shards");
        qd_prep::heldout::check_held_out_path(&shards_root)
            .map_err(|e| format!("the shards directory: {e}"))?;
        std::fs::create_dir_all(&shards_root)
            .map_err(|e| format!("{}: {e}", shards_root.display()))?;
        let total_shards = n.div_ceil(sr);
        let mut plan_entries = Vec::with_capacity(total_shards);
        for (shard_idx, chunk) in prompt_rows.chunks(sr).enumerate() {
            let start = shard_idx * sr;
            let end = start + chunk.len();
            let shard_dir = shards_root.join(format!("shard-{shard_idx:04}"));
            qd_prep::heldout::check_held_out_path(&shard_dir)
                .map_err(|e| format!("shard {shard_idx} directory: {e}"))?;
            std::fs::create_dir_all(&shard_dir)
                .map_err(|e| format!("{}: {e}", shard_dir.display()))?;
            let mut shard_rows_body = String::new();
            let mut shard_by_slot: BTreeMap<String, usize> = BTreeMap::new();
            let mut shard_max_len = 0usize;
            for (local_i, pr) in chunk.iter().enumerate() {
                shard_max_len = shard_max_len.max(pr.ids.len());
                *shard_by_slot.entry(pr.slot_name.clone()).or_default() += 1;
                shard_rows_body.push_str(
                    &json!({"i": local_i, "slot": pr.task, "ids": pr.ids,
                            "k": pr.k, "letters": pr.letters})
                    .to_string(),
                );
                shard_rows_body.push('\n');
            }
            let shard_rows_sha = sha256_hex(shard_rows_body.as_bytes());
            let shard_manifest = format!(
                "{}\n",
                json!({"format": ROWS_FORMAT, "rows_scope": "eval", "set": inp.set,
                    "registration": reg_rel, "registration_sha256": inp.registration.sha256,
                    "prompt": "bare: empty target summary, as registered",
                    "text_mode": qd_prep::vani_pool::TEXT_SCREEN_MODE,
                    "text": "eval descriptions screened with vani_pool::TEXT_SCREEN_MODE (matching train)",
                    "pins": {"base_safetensors_sha256": inp.base_safetensors_sha256,
                             "tokenizer_json_sha256": inp.tokenizer_json_sha256},
                    "source_sha256": inp.source_sha256,
                    "shard": {"index": shard_idx, "of": total_shards, "start": start, "end": end,
                              "parent_manifest_sha256": manifest_sha256},
                    "counts": {"rows": chunk.len(), "by_slot": shard_by_slot, "max_len": shard_max_len},
                    "files": [{"name": "rows.jsonl", "sha256": shard_rows_sha,
                               "bytes": shard_rows_body.len()}]})
            );
            let shard_manifest_sha = sha256_hex(shard_manifest.as_bytes());
            write_new(
                &shard_dir.join("rows.jsonl"),
                shard_rows_body.as_bytes(),
                0o444,
            )?;
            write_new(
                &shard_dir.join("manifest.json"),
                shard_manifest.as_bytes(),
                0o444,
            )?;
            plan_entries.push(json!({
                "index": shard_idx,
                "start": start,
                "end": end,
                "rows": chunk.len(),
                "manifest_sha256": shard_manifest_sha,
                "rows_sha256": shard_rows_sha,
            }));
            shards.push(ShardInfo {
                index: shard_idx,
                start,
                end,
                rows: chunk.len(),
                dir: shard_dir,
                manifest_sha256: shard_manifest_sha,
                rows_sha256: shard_rows_sha,
            });
        }
        let plan = format!(
            "{}\n",
            json!({
                "format": SHARDS_FORMAT,
                "set": inp.set,
                "parent_manifest_sha256": manifest_sha256,
                "shard_rows": sr,
                "total_rows": n,
                "shards": plan_entries,
            })
        );
        write_new(&shards_root.join("shards.json"), plan.as_bytes(), 0o444)?;
    }
    Ok(Rendered {
        dir: dir.to_path_buf(),
        manifest_sha256,
        rows: n,
        by_slot,
        shards,
    })
}

/// Read and verify an existing sharded render directory (used on resume).
pub fn read_shards_plan(
    dir: &Path,
    expected_parent_manifest_sha256: &str,
    expected_total_rows: usize,
    expected_shard_rows: usize,
) -> Result<Vec<ShardInfo>, String> {
    let shards_root = dir.join("shards");
    let plan_path = shards_root.join("shards.json");
    let body = files::read_bounded(&plan_path, MAX_SMALL_BYTES, "shards plan")?;
    let v: Value = serde_json::from_slice(&body)
        .map_err(|e| format!("{}: not JSON: {e}", plan_path.display()))?;
    if v["format"] != SHARDS_FORMAT {
        return Err(format!(
            "{}: format is not {SHARDS_FORMAT}",
            plan_path.display()
        ));
    }
    if v["parent_manifest_sha256"] != expected_parent_manifest_sha256 {
        return Err("shards plan parent_manifest_sha256 does not match rows manifest".into());
    }
    if v["total_rows"] != expected_total_rows {
        return Err("shards plan total_rows does not match rendered rows".into());
    }
    if v["shard_rows"] != expected_shard_rows {
        return Err("shards plan shard_rows does not match policy".into());
    }
    let arr = v["shards"]
        .as_array()
        .ok_or("shards plan lists no shards")?;
    if arr.is_empty() {
        return Err("shards plan is empty".into());
    }
    let mut shards = Vec::with_capacity(arr.len());
    let mut cursor = 0usize;
    for (idx, item) in arr.iter().enumerate() {
        let s_idx = item["index"].as_u64().ok_or("shard entry missing index")? as usize;
        let start = item["start"].as_u64().ok_or("shard entry missing start")? as usize;
        let end = item["end"].as_u64().ok_or("shard entry missing end")? as usize;
        let rows = item["rows"].as_u64().ok_or("shard entry missing rows")? as usize;
        let man_sha = item["manifest_sha256"]
            .as_str()
            .filter(|s| is_sha(s))
            .ok_or("shard entry missing manifest_sha256")?
            .to_owned();
        let rows_sha = item["rows_sha256"]
            .as_str()
            .filter(|s| is_sha(s))
            .ok_or("shard entry missing rows_sha256")?
            .to_owned();
        if s_idx != idx || start != cursor || end <= start || end - start != rows {
            return Err(format!(
                "shard {idx}: non-contiguous ordinal range {start}..{end}"
            ));
        }
        let shard_dir = shards_root.join(format!("shard-{idx:04}"));
        let got_man = file_sha256(&shard_dir.join("manifest.json"))?;
        if got_man != man_sha {
            return Err(format!("shard {idx}: manifest.json digest mismatch"));
        }
        let got_rows = file_sha256(&shard_dir.join("rows.jsonl"))?;
        if got_rows != rows_sha {
            return Err(format!("shard {idx}: rows.jsonl digest mismatch"));
        }
        cursor = end;
        shards.push(ShardInfo {
            index: idx,
            start,
            end,
            rows,
            dir: shard_dir,
            manifest_sha256: man_sha,
            rows_sha256: rows_sha,
        });
    }
    if cursor != expected_total_rows {
        return Err(format!(
            "shards plan covers {cursor} rows, not {expected_total_rows}"
        ));
    }
    Ok(shards)
}

pub fn read_index(dir: &Path) -> Result<Vec<IndexEntry>, String> {
    let body = files::read_bounded(&dir.join("index.jsonl"), MAX_RECORDS_BYTES, "quick2 index")?;
    let text = std::str::from_utf8(&body).map_err(|_| "quick2 index: not UTF-8".to_owned())?;
    text.lines()
        .enumerate()
        .map(|(n, l)| {
            let v: Value =
                serde_json::from_str(l).map_err(|_| format!("index line {}: not JSON", n + 1))?;
            let bad = || format!("index line {}: a field is missing", n + 1);
            let e = IndexEntry {
                i: v["i"].as_u64().ok_or_else(bad)? as usize,
                source: v["source"].as_str().ok_or_else(bad)?.to_owned(),
                line: v["line"].as_u64().ok_or_else(bad)? as usize,
                slot: v["slot"].as_str().ok_or_else(bad)?.to_owned(),
            };
            if e.i != n {
                return Err(format!(
                    "index line {}: ordinal {} out of order",
                    n + 1,
                    e.i
                ));
            }
            Ok(e)
        })
        .collect()
}

fn slot_of<'a>(specs: &'a [Spec], slot: &str) -> Result<&'a Spec, String> {
    specs
        .iter()
        .find(|s| s.slot == slot)
        .ok_or_else(|| format!("an index slot {slot:?} outside the fixture"))
}

// ---------------------------------------------------------------------------------------------
// Logits.

/// One forward's letter logits (first K per row, all finite) and the files' hashes.
pub struct Logits {
    pub rows: Vec<Vec<f64>>,
    pub logits_sha256: String,
    pub env_sha256: String,
    pub env: Value,
}

/// Read one scorer output directory, held to the rows it scored (`rows_manifest_sha256`, the order
/// of `index`) and the adapter it loaded. A non-finite value among a row's first K refuses.
pub fn read_logits(
    dir: &Path,
    rows_manifest_sha256: &str,
    adapter_sha256: &str,
    seed: u64,
    index: &[IndexEntry],
    specs: &[Spec],
) -> Result<Logits, String> {
    let meta: Value = serde_json::from_slice(&files::read_bounded(
        &dir.join("index.json"),
        MAX_SMALL_BYTES,
        "logits index",
    )?)
    .map_err(|e| format!("{}: {e}", dir.display()))?;
    let ks: Vec<usize> = index
        .iter()
        .map(|e| slot_of(specs, &e.slot).map(|s| s.options.len()))
        .collect::<Result<_, _>>()?;
    let n = index.len();
    let kmax = ks.iter().copied().max().unwrap_or(0);
    let want = |what: &str, ok: bool| -> Result<(), String> {
        if ok {
            Ok(())
        } else {
            Err(format!("{}: {what}", dir.display()))
        }
    };
    want("format", meta["format"] == LOGITS_FORMAT)?;
    want("n is not the rendered rows", meta["n"] == n)?;
    want("kmax", meta["kmax"] == kmax)?;
    want("k per row", meta["k"] == json!(ks))?;
    want(
        "slots per row",
        meta["slots"]
            == json!(
                index
                    .iter()
                    .map(|e| slot_of(specs, &e.slot).map(|s| s.task.clone()))
                    .collect::<Result<Vec<_>, _>>()?
            ),
    )?;
    want(
        "ordinals",
        meta["ordinals"] == json!((0..n).collect::<Vec<_>>()),
    )?;
    want(
        "rows_manifest_sha256 is not the rendered rows'",
        meta["rows_manifest_sha256"] == rows_manifest_sha256,
    )?;
    want(
        "adapter_sha256 is not the pinned adapter's",
        meta["adapter_sha256"] == adapter_sha256,
    )?;
    want("seed", meta["seed"] == seed)?;
    want("dtype is not bf16", meta["dtype"] == "bf16")?;
    want("device is not mps", meta["device"] == "mps")?;
    let path = dir.join("logits.f32");
    let body = files::read_bounded(&path, MAX_RECORDS_BYTES, "letter logits")?;
    if body.len() != n * kmax * 4 {
        return Err(format!(
            "{}: {} bytes, not rows x kmax x 4 = {}",
            path.display(),
            body.len(),
            n * kmax * 4
        ));
    }
    let mut rows = Vec::with_capacity(n);
    for (i, &k) in ks.iter().enumerate() {
        let mut z = Vec::with_capacity(k);
        for j in 0..k {
            let at = (i * kmax + j) * 4;
            let v = f32::from_le_bytes([body[at], body[at + 1], body[at + 2], body[at + 3]]);
            if !v.is_finite() {
                return Err(format!(
                    "{}: row {i}: a non-finite letter logit among the first {k}",
                    path.display()
                ));
            }
            z.push(f64::from(v));
        }
        rows.push(z);
    }
    let env_body = files::read_bounded(&dir.join("env.json"), MAX_SMALL_BYTES, "scorer env")?;
    let env: Value = serde_json::from_slice(&env_body)
        .map_err(|e| format!("{}/env.json: {e}", dir.display()))?;
    Ok(Logits {
        rows,
        logits_sha256: sha256_hex(&body),
        env_sha256: sha256_hex(&env_body),
        env,
    })
}

/// Summary of comparing sharded vs unsharded logits on the same eval set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParitySummary {
    pub rows: usize,
    pub argmax_flips: usize,
    pub max_abs_diff: f64,
}

/// Compare two `Logits` structs row-by-row over each row's first `k` options, counting argmax
/// flips and computing the maximum absolute logit difference.
pub fn compare_logits_parity(
    baseline: &Logits,
    candidate: &Logits,
) -> Result<ParitySummary, String> {
    if baseline.rows.len() != candidate.rows.len() {
        return Err(format!(
            "parity row count mismatch: {} vs {}",
            baseline.rows.len(),
            candidate.rows.len()
        ));
    }
    let mut argmax_flips = 0usize;
    let mut max_abs_diff = 0.0f64;
    for (i, (b, c)) in baseline.rows.iter().zip(&candidate.rows).enumerate() {
        if b.len() != c.len() {
            return Err(format!(
                "parity row {i}: k mismatch ({} vs {})",
                b.len(),
                c.len()
            ));
        }
        if argmax(b) != argmax(c) {
            argmax_flips += 1;
        }
        for (&bv, &cv) in b.iter().zip(c) {
            let diff = (bv - cv).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
        }
    }
    Ok(ParitySummary {
        rows: baseline.rows.len(),
        argmax_flips,
        max_abs_diff,
    })
}

/// Re-base a slice of the canonical index to 0-based contiguous ordinals for one shard.
fn rebased_shard_index(slice: &[IndexEntry]) -> Vec<IndexEntry> {
    slice
        .iter()
        .enumerate()
        .map(|(local_i, e)| IndexEntry {
            i: local_i,
            source: e.source.clone(),
            line: e.line,
            slot: e.slot.clone(),
        })
        .collect()
}

fn read_forward_wall_s(dir: &Path, fallback_s: f64) -> Result<f64, String> {
    let meta: Value = serde_json::from_slice(&files::read_bounded(
        &dir.join("index.json"),
        MAX_SMALL_BYTES,
        "logits index",
    )?)
    .map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(meta["forward_wall_s"]
        .as_f64()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(fallback_s))
}

/// Stitch verified per-shard outputs under `seed_dir/shards/shard-XXXX/` into the canonical
/// `qd-quick2-letter-logits.v1` layout (`logits.f32`, `index.json`, `env.json`) directly under
/// `seed_dir`, and re-verify the stitched result with `read_logits`.
#[allow(clippy::too_many_arguments)]
pub fn stitch_seed_logits(
    seed_dir: &Path,
    shards: &[ShardInfo],
    canonical_rows_manifest_sha256: &str,
    adapter_sha256: &str,
    seed: u64,
    index: &[IndexEntry],
    specs: &[Spec],
    expected_env_sha256: &str,
    seed_forward_wall_s: f64,
) -> Result<Logits, String> {
    if shards.is_empty() {
        return Err("cannot stitch zero shards".into());
    }
    let ks: Vec<usize> = index
        .iter()
        .map(|e| slot_of(specs, &e.slot).map(|s| s.options.len()))
        .collect::<Result<_, _>>()?;
    let tasks: Vec<String> = index
        .iter()
        .map(|e| slot_of(specs, &e.slot).map(|s| s.task.clone()))
        .collect::<Result<_, _>>()?;
    let n = index.len();
    let global_kmax = ks.iter().copied().max().unwrap_or(0);
    let mut stitched_bytes = Vec::with_capacity(n * global_kmax * 4);
    let mut env_bytes: Option<Vec<u8>> = None;
    let mut shard_manifest_shas = Vec::with_capacity(shards.len());
    let mut shard_logits_shas = Vec::with_capacity(shards.len());
    let mut cursor = 0usize;

    for shard in shards {
        if shard.start != cursor || shard.end > n || shard.end - shard.start != shard.rows {
            return Err(format!(
                "shard {}: invalid ordinal range {}..{} for {n} rows",
                shard.index, shard.start, shard.end
            ));
        }
        let shard_out = seed_dir
            .join("shards")
            .join(format!("shard-{:04}", shard.index));
        let shard_idx = rebased_shard_index(&index[shard.start..shard.end]);
        let l = read_logits(
            &shard_out,
            &shard.manifest_sha256,
            adapter_sha256,
            seed,
            &shard_idx,
            specs,
        )?;
        if l.env_sha256 != expected_env_sha256 {
            return Err(format!(
                "seed {seed} shard {}: the forward's environment is not the frozen row's",
                shard.index
            ));
        }
        if env_bytes.is_none() {
            env_bytes = Some(files::read_bounded(
                &shard_out.join("env.json"),
                MAX_SMALL_BYTES,
                "shard scorer env",
            )?);
        }
        let shard_ks = &ks[shard.start..shard.end];
        let shard_kmax = shard_ks.iter().copied().max().unwrap_or(0);
        let raw = files::read_bounded(
            &shard_out.join("logits.f32"),
            MAX_RECORDS_BYTES,
            "shard letter logits",
        )?;
        for (local_i, &k) in shard_ks.iter().enumerate() {
            let row_off = local_i * shard_kmax * 4;
            stitched_bytes.extend_from_slice(&raw[row_off..row_off + k * 4]);
            for _ in k..global_kmax {
                stitched_bytes.extend_from_slice(&f32::NEG_INFINITY.to_le_bytes());
            }
        }
        shard_manifest_shas.push(shard.manifest_sha256.clone());
        shard_logits_shas.push(l.logits_sha256);
        cursor = shard.end;
    }
    if cursor != n {
        return Err(format!("stitched {cursor} rows, expected {n}"));
    }
    let env_bytes = env_bytes.ok_or("no shard env.json")?;
    let meta = json!({
        "format": LOGITS_FORMAT,
        "n": n,
        "kmax": global_kmax,
        "k": ks,
        "slots": tasks,
        "ordinals": (0..n).collect::<Vec<_>>(),
        "rows_manifest_sha256": canonical_rows_manifest_sha256,
        "adapter_sha256": adapter_sha256,
        "seed": seed,
        "dtype": "bf16",
        "device": "mps",
        "forward_wall_s": seed_forward_wall_s,
        "sharded": true,
        "shard_count": shards.len(),
        "shard_manifest_sha256s": shard_manifest_shas,
        "shard_logits_sha256s": shard_logits_shas,
    });
    write_new(&seed_dir.join("logits.f32"), &stitched_bytes, 0o444)?;
    write_new(
        &seed_dir.join("index.json"),
        meta.to_string().as_bytes(),
        0o444,
    )?;
    write_new(&seed_dir.join("env.json"), &env_bytes, 0o444)?;
    read_logits(
        seed_dir,
        canonical_rows_manifest_sha256,
        adapter_sha256,
        seed,
        index,
        specs,
    )
}

// ---------------------------------------------------------------------------------------------
// Adapters.

/// The adapters by (seed, epoch).
pub type PinMap = BTreeMap<(u64, u64), AdapterPin>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterPin {
    pub seed: u64,
    pub epoch: u64,
    pub file: String,
    pub sha256: String,
    pub path: PathBuf,
}

/// The nine adapters, held to the quick2 ledger: exactly one completed train row per seed on this
/// registration, all on one rows manifest, each listing epochs 1, 2 and 3 with a sha256, and the
/// files under `adapters_dir/seed<S>/` hashing to those. Returns the pins and the shared train rows
/// manifest sha256.
pub fn adapter_pins(
    q2: &[LedgerLine],
    reg: &Registration,
    adapters_dir: &Path,
) -> Result<(PinMap, String), String> {
    let train_kind = reg.version.train_kind();
    let mut pins = BTreeMap::new();
    let mut manifest_sha: Option<String> = None;
    for seed in SEEDS {
        let done: Vec<&LedgerLine> = q2
            .iter()
            .filter(|l| {
                l.row["kind"] == train_kind
                    && l.row["status"] == "completed"
                    && l.row["rows_scope"] == "train"
                    && l.row["seed"] == seed
                    && l.row["registration"]["sha256"] == reg.sha256.as_str()
            })
            .collect();
        let [row] = done.as_slice() else {
            return Err(format!(
                "{} completed {train_kind} rows for seed {seed} on this registration; exactly one \
                 is required",
                done.len()
            ));
        };
        let row = &row.row;
        if row["termination"] != "steps_exhausted" {
            return Err(format!(
                "seed {seed}: the completed row did not exhaust its steps"
            ));
        }
        let m = row["rows_manifest_sha256"]
            .as_str()
            .filter(|m| is_sha(m))
            .ok_or_else(|| format!("seed {seed}: no rows_manifest_sha256"))?;
        match &manifest_sha {
            None => manifest_sha = Some(m.to_owned()),
            Some(prev) if prev == m => {}
            Some(_) => return Err("the seeds trained on different rows manifests".into()),
        }
        let listed = row["adapters"]
            .as_array()
            .ok_or("a completed row lists no adapters")?;
        let epochs: Vec<Option<u64>> = listed.iter().map(|a| a["epoch"].as_u64()).collect();
        if epochs != EPOCHS.iter().map(|&e| Some(e)).collect::<Vec<_>>() {
            return Err(format!(
                "seed {seed}: the adapters are not epochs 1, 2 and 3"
            ));
        }
        for a in listed {
            let epoch = a["epoch"].as_u64().unwrap_or(0);
            let file = a["file"]
                .as_str()
                .ok_or_else(|| format!("seed {seed} epoch {epoch}: no file"))?
                .to_owned();
            if file != format!("adapter-epoch{epoch}.safetensors") {
                return Err(format!(
                    "seed {seed} epoch {epoch}: unexpected file name {file:?}"
                ));
            }
            let sha = a["sha256"]
                .as_str()
                .filter(|s| is_sha(s))
                .ok_or_else(|| format!("seed {seed} epoch {epoch}: no sha256"))?
                .to_owned();
            let path = adapters_dir.join(format!("seed{seed}")).join(&file);
            let got = file_sha256(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if got != sha {
                return Err(format!(
                    "{} hashes to {got}, not its completed row's {sha}",
                    path.display()
                ));
            }
            pins.insert(
                (seed, epoch),
                AdapterPin {
                    seed,
                    epoch,
                    file,
                    sha256: sha,
                    path,
                },
            );
        }
    }
    Ok((pins, manifest_sha.unwrap_or_default()))
}

// ---------------------------------------------------------------------------------------------
// Selection.

/// The epoch by the unweighted mean of the seed x slot cells (`SEEDS` then `slots` order, so the
/// sums are fixed), ties to the earlier epoch (a later epoch must be strictly greater). Every cell
/// must be present and finite. Returns the epoch and every epoch's mean.
pub fn select_epoch(
    cells: &BTreeMap<(u64, u64, String), f64>,
    slots: &[String],
) -> Result<(u64, BTreeMap<u64, f64>), String> {
    let mut means = BTreeMap::new();
    let mut best: Option<(u64, f64)> = None;
    for epoch in EPOCHS {
        let mut sum = 0.0;
        let mut n = 0usize;
        for seed in SEEDS {
            for slot in slots {
                let v = cells
                    .get(&(seed, epoch, slot.clone()))
                    .copied()
                    .ok_or_else(|| {
                        format!("no val macro-F1 cell for seed {seed} epoch {epoch} {slot}")
                    })?;
                if !v.is_finite() {
                    return Err(format!(
                        "the val macro-F1 of seed {seed} epoch {epoch} {slot} is not defined"
                    ));
                }
                sum += v;
                n += 1;
            }
        }
        let mean = sum / n as f64;
        means.insert(epoch, mean);
        if best.is_none_or(|(_, b)| mean > b) {
            best = Some((epoch, mean));
        }
    }
    let (epoch, _) = best.ok_or("no epoch")?;
    Ok((epoch, means))
}

/// What selection read: the val rows' manifest, every forward's logits and the val references.
pub struct ValRead {
    pub rows_manifest_sha256: String,
    pub index: Vec<IndexEntry>,
    pub refs: Vec<usize>,
    pub logits: BTreeMap<(u64, u64), Logits>,
}

/// Read val for a specific [`RegistrationVersion`]: the rendered rows' manifest, the index,
/// the references re-derived from the pinned source (the index carries none) and the nine
/// forwards, each held to its adapter.
pub fn read_val_for(
    build_root: &Path,
    version: RegistrationVersion,
    lines: &[EvalLine],
    specs: &[Spec],
    pins: &PinMap,
) -> Result<ValRead, String> {
    let dir = set_dir_for(build_root, version, "val");
    let manifest = files::read_bounded(
        &dir.join("rows").join("manifest.json"),
        MAX_SMALL_BYTES,
        "val rows manifest",
    )?;
    let rows_manifest_sha256 = sha256_hex(&manifest);
    let index = read_index(&dir)?;
    let at: HashMap<(&str, usize), &EvalLine> = lines
        .iter()
        .map(|l| ((l.source.as_str(), l.line), l))
        .collect();
    let refs = index
        .iter()
        .map(|e| {
            at.get(&(e.source.as_str(), e.line))
                .and_then(|l| l.refs.get(&e.slot))
                .copied()
                .ok_or_else(|| format!("index ordinal {}: no reference in the pinned source", e.i))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut logits = BTreeMap::new();
    for ((seed, epoch), pin) in pins {
        let l = read_logits(
            &val_logits_dir_for(build_root, version, *seed, *epoch),
            &rows_manifest_sha256,
            &pin.sha256,
            *seed,
            &index,
            specs,
        )?;
        logits.insert((*seed, *epoch), l);
    }
    Ok(ValRead {
        rows_manifest_sha256,
        index,
        refs,
        logits,
    })
}

/// Read val: the rendered rows' manifest, the index, the references re-derived from the pinned
/// source (the index carries none) and the nine forwards, each held to its adapter.
pub fn read_val(
    build_root: &Path,
    lines: &[EvalLine],
    specs: &[Spec],
    pins: &PinMap,
) -> Result<ValRead, String> {
    read_val_for(build_root, RegistrationVersion::Quick2, lines, specs, pins)
}

/// The 36 seed x epoch x slot val macro-F1 cells (argmax over the slot's K logits).
pub fn val_cells(
    val: &ValRead,
    specs: &[Spec],
) -> Result<BTreeMap<(u64, u64, String), f64>, String> {
    let mut cells = BTreeMap::new();
    for ((seed, epoch), l) in &val.logits {
        for spec in specs {
            let k = spec.options.len();
            let (mut preds, mut refs) = (Vec::new(), Vec::new());
            for (e, (z, &r)) in val.index.iter().zip(l.rows.iter().zip(&val.refs)) {
                if e.slot == spec.slot {
                    preds.push(argmax(z));
                    refs.push(r);
                }
            }
            if preds.is_empty() {
                return Err(format!("no val row for {}", spec.slot));
            }
            cells.insert(
                (*seed, *epoch, spec.slot.clone()),
                macro_f1(&preds, &refs, k).value,
            );
        }
    }
    Ok(cells)
}

pub struct Selection {
    pub epoch: u64,
    pub means: BTreeMap<u64, f64>,
    pub cells: BTreeMap<(u64, u64, String), f64>,
}

pub struct SelectInputs<'a> {
    pub build_root: &'a Path,
    pub j2_ledger: &'a Path,
    pub q2_ledger: &'a Path,
    pub registration: &'a Path,
    pub adapters_dir: &'a Path,
}

fn q2_lines(path: &Path) -> Result<Vec<LedgerLine>, String> {
    let bytes = files::read_bounded(path, MAX_LEDGER_BYTES, "the quick2 ledger")?;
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

/// Select from the nine val forwards (read-only): pins, val read, cells, epoch.
pub fn select(inp: &SelectInputs<'_>) -> Result<(Selection, ValRead, PinMap), String> {
    let reg = load_registration(inp.registration)?;
    let lines = q2_lines(inp.q2_ledger)?;
    let (pins, _) = adapter_pins(&lines, &reg, inp.adapters_dir)?;
    let specs = synth_career::fixture()?;
    let (eval, _) = val_lines(inp.build_root, inp.j2_ledger, &specs)?;
    let val = read_val_for(inp.build_root, reg.version, &eval, &specs, &pins)?;
    let cells = val_cells(&val, &specs)?;
    let slots: Vec<String> = specs.iter().map(|s| s.slot.clone()).collect();
    let (epoch, means) = select_epoch(&cells, &slots)?;
    Ok((
        Selection {
            epoch,
            means,
            cells,
        },
        val,
        pins,
    ))
}

/// Everything `freeze` writes beyond the selection.
pub struct FreezeInputs<'a> {
    pub select: &'a SelectInputs<'a>,
    pub scorer_sha256: &'a str,
    pub exe_sha256: &'a str,
    pub code_commit: &'a str,
}

/// `job-model-lora-quick2-frozen`, once: select, calibrate the selected epoch per seed and slot,
/// write the val report (aggregates only), and return the row (appended). The nine forwards must
/// share one scorer environment (`env.json`), which the row carries and the held-out door holds
/// every read to.
pub fn freeze(inp: &FreezeInputs<'_>) -> Result<Value, String> {
    let q2 = inp.select.q2_ledger;
    let reg = load_registration(inp.select.registration)?;
    check_v2_prerequisites(&reg)?;
    let v = reg.version;
    let frozen_kind = v.frozen_kind();
    if q2_lines(q2)?.iter().any(|l| l.row["kind"] == frozen_kind) {
        return Err(format!("a {frozen_kind} row exists: it is written once"));
    }
    let oof_cfg = &reg.data["split_and_validation"]["oof_fallback"];
    let use_oof = v == RegistrationVersion::V2 && oof_cfg["enabled"] == true;
    let (oof_k_folds, oof_min_positives) = if use_oof {
        if oof_cfg["scope"] != "train_plus_val_only" {
            return Err("v2 OOF calibration refused: scope must be train_plus_val_only".into());
        }
        if oof_cfg["held_out_leakage"] != "forbidden" {
            return Err("v2 OOF calibration refused: held_out_leakage must be forbidden".into());
        }
        let k_folds = oof_cfg["k_folds"].as_u64().unwrap_or(5) as usize;
        let min_pos = reg.data["split_and_validation"]["min_val_positives_per_class"]
            .as_u64()
            .unwrap_or(crate::metrics::MIN_POSITIVES as u64) as usize;
        (k_folds, min_pos)
    } else {
        (0, 0)
    };
    let (sel, val, pins) = select(inp.select)?;
    let specs = synth_career::fixture()?;
    let mut envs = val.logits.values().map(|l| (&l.env_sha256, &l.env));
    let (env_sha256, env) = envs.next().ok_or("no val forward")?;
    if envs.any(|(s, _)| s != env_sha256) {
        return Err("the nine val forwards ran in different scorer environments".into());
    }
    if env["scorer_sha256"] != inp.scorer_sha256 {
        return Err("the val forwards were not run by this scorer file".into());
    }
    let mut temperatures = serde_json::Map::new();
    let mut report_slots = serde_json::Map::new();
    let mut unattainable = 0usize;
    for spec in &specs {
        let k = spec.options.len();
        let options: Vec<usize> = (0..k).collect();
        let mut per_seed = Vec::new();
        for seed in SEEDS {
            let l = val
                .logits
                .get(&(seed, sel.epoch))
                .ok_or("a selected forward is missing")?;
            let (mut zs, mut refs) = (Vec::new(), Vec::new());
            for (e, (z, &r)) in val.index.iter().zip(l.rows.iter().zip(&val.refs)) {
                if e.slot == spec.slot {
                    zs.push(z.clone());
                    refs.push(r);
                }
            }
            let (c, oof_meta) = if use_oof {
                let oof = calibrate_oof(
                    &zs,
                    &options,
                    &refs,
                    k,
                    oof_k_folds,
                    oof_min_positives,
                    crate::metrics::BOOTSTRAP_SEED ^ seed,
                )?;
                let meta = json!({
                    "enabled": true,
                    "k_folds": oof.k_folds,
                    "stratified": true,
                    "registered_scope": "train_plus_val_only",
                    "pool": OOF_POOL,
                    "min_positives": oof.min_positives,
                    "class_counts": oof.class_counts,
                });
                (oof.calibration, Some(meta))
            } else {
                (calibrate(&zs, &options, &refs, k)?, None)
            };
            unattainable += c
                .classes
                .iter()
                .filter(|x| x["precision_unattainable_on_val"] == true)
                .count();
            let t = json!({"t": c.temperature.t, "beta": c.temperature.beta,
                "at_bound": c.temperature.at_bound, "rows": c.temperature.rows,
                "excluded": c.temperature.excluded});
            temperatures
                .entry(seed.to_string())
                .or_insert_with(|| json!({}))[&spec.slot] = t.clone();
            let mut seed_entry = crate::calib_report::per_seed_val_report_json(
                seed,
                t,
                c.macro_f1,
                &c.per_option_f1,
                &c.classes,
                c.report.as_ref(),
                &c.dual_thresholds,
            );
            if let Some(meta) = oof_meta {
                seed_entry["oof"] = meta;
            }
            per_seed.push(seed_entry);
        }
        report_slots.insert(spec.slot.clone(), json!({"per_seed": per_seed}));
    }
    let report = format!(
        "{}\n",
        json!({"format": VAL_REPORT_FORMAT, "epoch": sel.epoch, "slots": report_slots,
            "oof_calibration": use_oof,
            "label_provenance": crate::calib_report::teacher_agreement_provenance(),
            "note": "aggregates only: no per-row prediction, label or row id; classes by option index in fixture order; val is at most 91 labelled lines per slot, so every recall@0.90 may carry precision_unattainable_on_val"})
    );
    let dir = set_dir_for(inp.select.build_root, v, "val");
    let report_path = dir.join("report.json");
    write_new(&report_path, report.as_bytes(), 0o444)?;
    let chosen: Vec<Value> = SEEDS
        .iter()
        .map(|&s| {
            let p = &pins[&(s, sel.epoch)];
            json!({"seed": s, "epoch": sel.epoch, "file": p.file, "sha256": p.sha256})
        })
        .collect();
    let all: Vec<Value> = pins
        .values()
        .map(|p| json!({"seed": p.seed, "epoch": p.epoch, "sha256": p.sha256}))
        .collect();
    let forwards: Vec<Value> = val
        .logits
        .iter()
        .map(|((s, e), l)| json!({"seed": s, "epoch": e, "logits_sha256": l.logits_sha256}))
        .collect();
    let cells: Vec<Value> = sel
        .cells
        .iter()
        .map(|((s, e, slot), v)| json!({"seed": s, "epoch": e, "slot": slot, "val_macro_f1": v}))
        .collect();
    let mut row = json!({"kind": frozen_kind, "family": v.family(), "quick": v.is_quick(),
        "label": reg.label, "arm": v.arm(),
        "registration": {"path": v.registration_rel(), "sha256": reg.sha256},
        "epoch": sel.epoch, "epoch_means": sel.means.iter().map(|(e, m)| (e.to_string(), *m)).collect::<BTreeMap<_, _>>(),
        "selection_rule": "unweighted mean of val macro-F1 over 3 seeds x 4 slots; ties to the earlier epoch",
        "cells": cells, "adapters": chosen, "all_adapters": all,
        "val_forwards": forwards, "val_rows_manifest_sha256": val.rows_manifest_sha256,
        "temperatures": temperatures, "report_path": report_path, "report_sha256": sha256_hex(report.as_bytes()),
        "precision_unattainable_on_val": unattainable,
        "scorer_sha256": inp.scorer_sha256, "env": env, "env_sha256": env_sha256,
        "prompt": "bare (empty target summary), as registered",
        "binary_sha256": inp.exe_sha256, "code_commit": inp.code_commit,
        "note": "frozen before any held-out read; val only"});
    if use_oof {
        row["oof_calibration"] = json!({
            "enabled": true,
            "k_folds": oof_k_folds,
            "stratified": true,
            "registered_scope": "train_plus_val_only",
            "pool": OOF_POOL,
            "min_positives": oof_min_positives,
        });
    }
    let row = append_row(q2, &row)?;
    Ok(row)
}

// ---------------------------------------------------------------------------------------------
// The supplement row.

fn j1_key_present(j1: &Path, key: &str) -> Result<(), String> {
    let pre: Value = serde_json::from_slice(&files::read_bounded(
        j1,
        MAX_SMALL_BYTES,
        "the J1 pre-registration",
    )?)
    .map_err(|e| format!("{}: not JSON: {e}", j1.display()))?;
    if pre[key].is_object() {
        Ok(())
    } else {
        Err(format!(
            "refused: {key} is not in {}: without it the arm is val-only",
            j1.display()
        ))
    }
}

/// Versioned supplement row builder, once, after the frozen row and with the J1 key.
pub fn supplement_row_for(
    q2: &[LedgerLine],
    j4: &[LedgerLine],
    j1: &Path,
    version: RegistrationVersion,
) -> Result<Value, String> {
    j1_key_present(j1, version.j1_key())?;
    let supplement_kind = version.supplement_kind();
    let frozen_kind = version.frozen_kind();
    let arm = version.arm();
    if q2.iter().any(|l| l.row["kind"] == supplement_kind) {
        return Err(format!(
            "a {supplement_kind} row exists: it is written once"
        ));
    }
    let man = manifest(j4)?;
    let frozen = exactly_one(q2, frozen_kind)
        .map_err(|e| format!("the supplement follows the frozen row: {e}"))?;
    Ok(
        json!({"kind": supplement_kind, "arm": arm, "label": frozen.row["label"],
        "frozen_line_sha256": frozen.sha256, "manifest_line_sha256": man.sha256,
        "sets": TEST_SETS, "admits": [arm], "j1_key": version.j1_key(),
        "note": format!("extends amendment_2026_11_15_j4_step_11.freeze.manifest for {arm} only; one read per test set; read by no J4 decision")}),
    )
}

/// `job-model-lora-quick2-supplement` (or v2 equivalent inferred from `q2`), once, after the
/// frozen row and with the J1 key: it names the frozen row, the J4 manifest row and the two test
/// sets, and admits this arm and nothing else.
pub fn supplement_row(q2: &[LedgerLine], j4: &[LedgerLine], j1: &Path) -> Result<Value, String> {
    let version = detect_version_from_ledger(q2);
    supplement_row_for(q2, j4, j1, version)
}

// ---------------------------------------------------------------------------------------------
// The scorer: one adapter over one rows directory.

pub struct ScoreRequest<'a> {
    pub rows_dir: &'a Path,
    pub adapter: &'a Path,
    pub adapter_sha256: &'a str,
    pub seed: u64,
    pub out: &'a Path,
    /// `--wall-clock-cap-s` for the scorer; `None` leaves the scorer's own default.
    pub wall_clock_cap_s: Option<u64>,
}

/// Resolve the held-out wall-clock cap with an explicit override or the extended `test_time` cap.
pub fn heldout_cap_with_override(set: &str, override_cap_s: Option<u64>) -> Option<u64> {
    if let Some(cap) = override_cap_s {
        return Some(cap);
    }
    match set {
        "test_employer" => Some(TEST_EMPLOYER_CAP_S),
        "test_time" => Some(TEST_TIME_CAP_S),
        _ => None,
    }
}

/// Per-set sharding and wall-clock policy enforced by the held-out door.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldoutPolicy {
    pub shard_rows: usize,
    pub per_shard_cap_s: u64,
    pub total_wall_budget_s: u64,
}

/// Options for `heldout_pass_with_options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldoutOptions {
    pub policy: HeldoutPolicy,
    pub resume: bool,
}

/// Per-set shard and wall-clock policy: 14,400 s per-shard cap and registered total-wall-time
/// budget (72 h for `test_time`, 10 h for `test_employer`).
pub fn heldout_policy(set: &str) -> Result<HeldoutPolicy, String> {
    match set_name(set)? {
        "test_time" => Ok(HeldoutPolicy {
            shard_rows: DEFAULT_SHARD_ROWS,
            per_shard_cap_s: PER_SHARD_CAP_S,
            total_wall_budget_s: TEST_TIME_BUDGET_S,
        }),
        "test_employer" => Ok(HeldoutPolicy {
            shard_rows: DEFAULT_SHARD_ROWS,
            per_shard_cap_s: PER_SHARD_CAP_S,
            total_wall_budget_s: TEST_EMPLOYER_BUDGET_S,
        }),
        other => Err(format!("unexpected test set {other:?}")),
    }
}

/// Project total forward wall time across all `num_seeds` adapters from seed 0 shard 0's runtime:
/// `P = num_seeds * first_shard_wall_s * total_rows / first_shard_rows`.
pub fn project_total_wall_s(
    first_shard_wall_s: f64,
    first_shard_rows: usize,
    total_rows: usize,
    num_seeds: usize,
) -> Result<f64, String> {
    if !first_shard_wall_s.is_finite() || first_shard_wall_s < 0.0 {
        return Err(format!("invalid first_shard_wall_s: {first_shard_wall_s}"));
    }
    if first_shard_rows == 0 || total_rows < first_shard_rows || num_seeds == 0 {
        return Err(format!(
            "invalid projection counts: first_shard_rows={first_shard_rows}, total_rows={total_rows}, num_seeds={num_seeds}"
        ));
    }
    Ok((num_seeds as f64) * first_shard_wall_s * (total_rows as f64) / (first_shard_rows as f64))
}

/// The departure text on a row forwarded under the sharded per-set policy.
fn departure(policy: &HeldoutPolicy) -> String {
    format!(
        "departure: {HELDOUT_RULING} (Fable under the owner's 'Ask fable'): the door passed --wall-clock-cap-s {} per shard (shard_rows={}, total_wall_budget_s={}); scorer and driver byte-identical to the frozen pins; not the registered identical retry",
        policy.per_shard_cap_s, policy.shard_rows, policy.total_wall_budget_s
    )
}

/// Adds the per-shard cap and total budget to a row, and for quick2 the departure they are run
/// under. That ruling covers quick2 alone, so a v2 row never cites it.
fn disclose_policy(row: &mut Value, policy: &HeldoutPolicy, version: RegistrationVersion) {
    row["wall_clock_cap_s"] = json!(policy.per_shard_cap_s);
    row["total_wall_budget_s"] = json!(policy.total_wall_budget_s);
    row["shard_rows"] = json!(policy.shard_rows);
    if version == RegistrationVersion::Quick2 {
        row["departure"] = json!(departure(policy));
    }
}

/// The forward, behind a trait so every refusal and the all-or-nothing rule run without a model.
pub trait Scorer {
    fn score(&self, req: &ScoreRequest<'_>) -> Result<(), String>;

    /// Score with an optional resumable checkpoint directory (`--checkpoint-dir`).
    fn score_with_checkpoint(
        &self,
        req: &ScoreRequest<'_>,
        _checkpoint_dir: Option<&Path>,
    ) -> Result<(), String> {
        self.score(req)
    }
}

/// `tools/job_lora_score.py` run as a child process (the Mac lock is held by the caller).
pub struct ProcessScorer {
    pub python: PathBuf,
    pub script: PathBuf,
    pub registration: PathBuf,
    pub base: PathBuf,
}

impl ProcessScorer {
    fn run_child(
        &self,
        req: &ScoreRequest<'_>,
        checkpoint_dir: Option<&Path>,
    ) -> Result<(), String> {
        let mut cmd = Command::new(&self.python);
        cmd.arg(&self.script)
            .arg("--registration")
            .arg(&self.registration)
            .arg("--rows-dir")
            .arg(req.rows_dir)
            .arg("--base")
            .arg(&self.base)
            .arg("--adapter")
            .arg(req.adapter)
            .arg("--adapter-sha256")
            .arg(req.adapter_sha256)
            .arg("--seed")
            .arg(req.seed.to_string())
            .arg("--out")
            .arg(req.out);
        if let Some(cap) = req.wall_clock_cap_s {
            cmd.arg("--wall-clock-cap-s").arg(cap.to_string());
        }
        if let Some(ckpt) = checkpoint_dir {
            cmd.arg("--checkpoint-dir").arg(ckpt);
        }
        let out = cmd
            .output()
            .map_err(|e| format!("{}: {e}", self.python.display()))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!(
                "the scorer failed for seed {}: {}",
                req.seed,
                String::from_utf8_lossy(&out.stderr).trim()
            ))
        }
    }
}

impl Scorer for ProcessScorer {
    fn score(&self, req: &ScoreRequest<'_>) -> Result<(), String> {
        self.run_child(req, None)
    }

    fn score_with_checkpoint(
        &self,
        req: &ScoreRequest<'_>,
        checkpoint_dir: Option<&Path>,
    ) -> Result<(), String> {
        self.run_child(req, checkpoint_dir)
    }
}

// ---------------------------------------------------------------------------------------------
// The held-out door.

pub struct HeldoutInputs<'a> {
    pub build_root: &'a Path,
    pub j4_ledger: &'a Path,
    pub j2_ledger: &'a Path,
    pub q2_ledger: &'a Path,
    pub registration: &'a Path,
    pub j1: &'a Path,
    pub adapters_dir: &'a Path,
    pub snapshot: &'a Snapshot,
    pub set: &'a str,
    pub scorer_sha256: &'a str,
    pub exe_sha256: &'a str,
    pub code_commit: &'a str,
}

fn deaths_for(q2: &[LedgerLine], set: &str, version: RegistrationVersion) -> usize {
    let death_kind = version.death_kind();
    q2.iter()
        .filter(|l| l.row["kind"] == death_kind && l.row["set"] == set)
        .count()
}

/// One held-out read of one test set: every selected adapter's forward, or nothing. Returns the
/// `job-model-lora-quick2-heldout-logits` row (appended). A forward that dies moves the whole set
/// directory aside, writes a death row and refuses; one identical retry is allowed, and a second
/// death makes the arm val-only for this set.
pub fn heldout_pass(inp: &HeldoutInputs<'_>, scorer: &dyn Scorer) -> Result<Value, String> {
    let set = set_name(inp.set)?;
    let policy = heldout_policy(set)?;
    heldout_pass_with_options(
        inp,
        scorer,
        HeldoutOptions {
            policy,
            resume: false,
        },
    )
}

/// Sharded and optionally resumable held-out pass with explicit `HeldoutOptions`.
pub fn heldout_pass_with_options(
    inp: &HeldoutInputs<'_>,
    scorer: &dyn Scorer,
    opts: HeldoutOptions,
) -> Result<Value, String> {
    let set = set_name(inp.set)?;
    let policy = opts.policy;
    if policy.shard_rows == 0 {
        return Err("policy shard_rows must be positive".into());
    }
    if policy.per_shard_cap_s == 0 || policy.per_shard_cap_s > PER_SHARD_CAP_S {
        return Err(format!(
            "policy per_shard_cap_s must be in 1..={PER_SHARD_CAP_S}"
        ));
    }
    if policy.total_wall_budget_s == 0 {
        return Err("policy total_wall_budget_s must be positive".into());
    }
    let reg = load_registration(inp.registration)?;
    j1_key_present(inp.j1, reg.version.j1_key())?;
    check_v2_prerequisites(&reg)?;
    let v = reg.version;
    let frozen_kind = v.frozen_kind();
    let supplement_kind = v.supplement_kind();
    let death_kind = v.death_kind();
    let heldout_kind = v.heldout_kind();
    let not_run_kind = v.not_run_kind();
    let arm = v.arm();
    let j4 = ledger_lines(inp.j4_ledger)?;
    let man = manifest(&j4)?;
    let q2 = q2_lines(inp.q2_ledger)?;
    let frozen = exactly_one(&q2, frozen_kind)
        .map_err(|e| format!("a held-out read needs the frozen row: {e}"))?;
    let supplement = exactly_one(&q2, supplement_kind)
        .map_err(|e| format!("a held-out read needs the supplement row: {e}"))?;
    if supplement.row["frozen_line_sha256"] != frozen.sha256.as_str()
        || supplement.row["manifest_line_sha256"] != man.sha256.as_str()
        || !supplement.row["sets"]
            .as_array()
            .is_some_and(|s| s.iter().any(|x| x == set))
    {
        return Err(format!(
            "the supplement row does not name this frozen row, the J4 manifest and {set}"
        ));
    }
    if frozen.row["registration"]["sha256"] != reg.sha256.as_str() {
        return Err("the frozen row names another registration file".into());
    }
    if frozen.row["scorer_sha256"] != inp.scorer_sha256 {
        return Err("the frozen row names another scorer file".into());
    }
    let died = deaths_for(&q2, set, v);
    if died >= MAX_DEATHS {
        return Err(format!(
            "{died} {death_kind} rows for {set}: the arm is val-only for this set"
        ));
    }
    if q2.iter().any(|l| {
        l.row["kind"] == death_kind
            && l.row["set"] == set
            && !l.row["wall_clock_cap_s"].is_null()
            && l.row["error"]
                .as_str()
                .is_some_and(|e| e.contains("wall-clock cap"))
    }) {
        return Err(match v {
            RegistrationVersion::Quick2 => format!(
                "{set} died at the departure's wall-clock cap: no retry and no further raise ({HELDOUT_RULING}); declare it not run"
            ),
            RegistrationVersion::V2 => {
                format!("{set} died at the wall-clock cap: no retry; v2 needs its own owner ruling")
            }
        });
    }
    if q2
        .iter()
        .any(|l| l.row["kind"] == heldout_kind && l.row["set"] == set)
    {
        return Err(format!("a {heldout_kind} row for {set} exists: read once"));
    }
    if q2
        .iter()
        .any(|l| l.row["kind"] == not_run_kind && l.row["set"] == set)
    {
        return Err(format!(
            "{set} is declared not run (a {not_run_kind} row exists): it is not read"
        ));
    }
    let out = set_dir_for(inp.build_root, v, set);
    let partial = sibling(&out, ".partial");
    if out.exists() {
        return Err(format!("{} exists: one read per test set", out.display()));
    }
    if partial.exists() && !opts.resume {
        return Err(format!(
            "{} exists from an interrupted read; inspect and move it aside by hand",
            partial.display()
        ));
    }
    let (pins, _) = adapter_pins(&q2, &reg, inp.adapters_dir)?;
    let epoch = frozen.row["epoch"]
        .as_u64()
        .ok_or("the frozen row has no epoch")?;
    let chosen = frozen.row["adapters"]
        .as_array()
        .ok_or("the frozen row lists no adapters")?;
    let mut selected = Vec::new();
    for seed in SEEDS {
        let want = chosen
            .iter()
            .find(|a| a["seed"] == seed && a["epoch"] == epoch)
            .and_then(|a| a["sha256"].as_str())
            .ok_or_else(|| format!("the frozen row names no seed {seed} adapter"))?;
        let pin = pins
            .get(&(seed, epoch))
            .ok_or_else(|| format!("no seed {seed} epoch {epoch} adapter pin"))?;
        if pin.sha256 != want {
            return Err(format!(
                "seed {seed}: the completed row's epoch {epoch} adapter is not the frozen row's"
            ));
        }
        selected.push(pin.clone());
    }
    let specs = synth_career::fixture()?;
    let (weights, tok_sha) = base_pins(&j4, &reg, inp.snapshot)?;
    let tok = tokenizers::Tokenizer::from_file(&inp.snapshot.tokenizer)
        .map_err(|_| "the tokenizer does not load".to_owned())?;
    let (lines, source_sha256) = test_lines(inp.build_root, inp.j2_ledger, set, &specs)?;
    let rendered = if partial.exists() && opts.resume {
        let man_bytes = files::read_bounded(
            &partial.join("rows").join("manifest.json"),
            MAX_SMALL_BYTES,
            "resumed rows manifest",
        )?;
        let man_v: Value = serde_json::from_slice(&man_bytes)
            .map_err(|e| format!("resumed rows manifest: {e}"))?;
        if man_v["set"] != set
            || man_v["registration_sha256"] != reg.sha256.as_str()
            || man_v["source_sha256"] != source_sha256.as_str()
            || man_v["pins"]["base_safetensors_sha256"] != weights.as_str()
            || man_v["pins"]["tokenizer_json_sha256"] != tok_sha.as_str()
        {
            return Err("resumed partial directory does not match current set and pins".into());
        }
        let manifest_sha256 = sha256_hex(&man_bytes);
        let rows_count = man_v["counts"]["rows"]
            .as_u64()
            .ok_or("resumed rows manifest has no counts.rows")? as usize;
        let by_slot: BTreeMap<String, usize> = man_v["counts"]["by_slot"]
            .as_object()
            .ok_or("resumed rows manifest has no counts.by_slot")?
            .iter()
            .map(|(k, v)| {
                Ok((
                    k.clone(),
                    v.as_u64().ok_or("resumed by_slot count not u64")? as usize,
                ))
            })
            .collect::<Result<_, String>>()?;
        let shards = read_shards_plan(&partial, &manifest_sha256, rows_count, policy.shard_rows)?;
        Rendered {
            dir: partial.clone(),
            manifest_sha256,
            rows: rows_count,
            by_slot,
            shards,
        }
    } else {
        render_sharded(
            &RenderInputs {
                set,
                lines: &lines,
                specs: &specs,
                tok: &tok,
                registration: &reg,
                base_safetensors_sha256: &weights,
                tokenizer_json_sha256: &tok_sha,
                source_sha256: &source_sha256,
            },
            &partial,
            Some(policy.shard_rows),
        )
        .map_err(|e| format!("render: {e}"))?
    };
    let frozen_env_sha = frozen.row["env_sha256"].as_str().unwrap_or("");
    let mut projected_total_wall_s: Option<f64> = None;
    let mut total_forward_wall_s: f64 = 0.0;
    let forwards = (|| -> Result<Vec<Value>, String> {
        let index = read_index(&partial)?;
        let mut done = Vec::new();
        for pin in &selected {
            let seed_dir = partial.join("logits").join(format!("seed{}", pin.seed));
            let mut seed_wall_s = 0.0f64;
            for shard in &rendered.shards {
                let shard_out = seed_dir
                    .join("shards")
                    .join(format!("shard-{:04}", shard.index));
                let shard_idx = rebased_shard_index(&index[shard.start..shard.end]);
                let shard_wall_s = if opts.resume && shard_out.exists() {
                    let l = read_logits(
                        &shard_out,
                        &shard.manifest_sha256,
                        &pin.sha256,
                        pin.seed,
                        &shard_idx,
                        &specs,
                    )?;
                    if l.env_sha256 != frozen_env_sha {
                        return Err(format!(
                            "seed {} shard {}: the forward's environment is not the frozen row's",
                            pin.seed, shard.index
                        ));
                    }
                    read_forward_wall_s(&shard_out, 0.0)?
                } else {
                    let shard_ckpt = seed_dir
                        .join("checkpoints")
                        .join(format!("shard-{:04}", shard.index));
                    let t0 = Instant::now();
                    scorer.score_with_checkpoint(
                        &ScoreRequest {
                            rows_dir: &shard.dir,
                            adapter: &pin.path,
                            adapter_sha256: &pin.sha256,
                            seed: pin.seed,
                            out: &shard_out,
                            wall_clock_cap_s: Some(policy.per_shard_cap_s),
                        },
                        Some(&shard_ckpt),
                    )?;
                    let measured = t0.elapsed().as_secs_f64();
                    let l = read_logits(
                        &shard_out,
                        &shard.manifest_sha256,
                        &pin.sha256,
                        pin.seed,
                        &shard_idx,
                        &specs,
                    )?;
                    if l.env_sha256 != frozen_env_sha {
                        return Err(format!(
                            "seed {} shard {}: the forward's environment is not the frozen row's",
                            pin.seed, shard.index
                        ));
                    }
                    read_forward_wall_s(&shard_out, measured)?
                };
                seed_wall_s += shard_wall_s;
                total_forward_wall_s += shard_wall_s;
                if pin.seed == SEEDS[0] && shard.index == 0 {
                    let proj =
                        project_total_wall_s(shard_wall_s, shard.rows, rendered.rows, SEEDS.len())?;
                    projected_total_wall_s = Some(proj);
                    if proj > policy.total_wall_budget_s as f64 {
                        return Err(format!(
                            "projected total wall time {proj:.1}s exceeds registered budget {}s (seed 0 shard 0: {shard_wall_s:.1}s for {}/{} rows)",
                            policy.total_wall_budget_s, shard.rows, rendered.rows
                        ));
                    }
                }
                if total_forward_wall_s > policy.total_wall_budget_s as f64 {
                    return Err(format!(
                        "total forward wall time {total_forward_wall_s:.1}s exceeds registered budget {}s",
                        policy.total_wall_budget_s
                    ));
                }
            }
            let l = if opts.resume && seed_dir.join("logits.f32").exists() {
                let existing = read_logits(
                    &seed_dir,
                    &rendered.manifest_sha256,
                    &pin.sha256,
                    pin.seed,
                    &index,
                    &specs,
                )?;
                if existing.env_sha256 != frozen_env_sha {
                    return Err(format!(
                        "seed {}: the forward's environment is not the frozen row's",
                        pin.seed
                    ));
                }
                existing
            } else {
                stitch_seed_logits(
                    &seed_dir,
                    &rendered.shards,
                    &rendered.manifest_sha256,
                    &pin.sha256,
                    pin.seed,
                    &index,
                    &specs,
                    frozen_env_sha,
                    seed_wall_s,
                )?
            };
            done.push(json!({
                "seed": pin.seed,
                "epoch": pin.epoch,
                "adapter_sha256": pin.sha256,
                "logits_sha256": l.logits_sha256,
                "env_sha256": l.env_sha256,
                "forward_wall_s": seed_wall_s,
            }));
        }
        Ok(done)
    })();
    let shard_manifest_shas: Vec<String> = rendered
        .shards
        .iter()
        .map(|s| s.manifest_sha256.clone())
        .collect();
    let forwards = match forwards {
        Ok(f) => f,
        Err(e) => {
            let aside = sibling(&out, &format!(".dead-{}", died + 1));
            std::fs::rename(&partial, &aside)
                .map_err(|re| format!("{e}; and moving the partial aside failed: {re}"))?;
            let mut row = json!({
                "kind": death_kind,
                "arm": arm,
                "set": set,
                "death": died + 1,
                "of": MAX_DEATHS,
                "error": e,
                "moved_to": aside,
                "frozen_line_sha256": frozen.sha256,
                "scorer_sha256": inp.scorer_sha256,
                "label": frozen.row["label"],
                "shard_count": rendered.shards.len(),
                "shard_manifest_sha256s": shard_manifest_shas,
                "projected_total_wall_s": projected_total_wall_s,
                "total_forward_wall_s": total_forward_wall_s,
                "note": "a death is not a read; at the departure's cap there is no retry (declare the set not run); from any other cause one identical retry, then val-only",
            });
            disclose_policy(&mut row, &policy, v);
            append_row(inp.q2_ledger, &row)?;
            return Err(format!(
                "forward died ({} of {MAX_DEATHS}); the partial is at {}: {e}",
                died + 1,
                aside.display()
            ));
        }
    };
    let index_sha256 = file_sha256(&partial.join("index.jsonl"))?;
    std::fs::rename(&partial, &out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut row = json!({
        "kind": heldout_kind,
        "arm": arm,
        "quick": v.is_quick(),
        "set": set,
        "format": LOGITS_FORMAT,
        "dir": out,
        "rows": rendered.rows,
        "by_slot": rendered.by_slot,
        "rows_manifest_sha256": rendered.manifest_sha256,
        "index_sha256": index_sha256,
        "shard_count": rendered.shards.len(),
        "shard_manifest_sha256s": shard_manifest_shas,
        "projected_total_wall_s": projected_total_wall_s,
        "total_forward_wall_s": total_forward_wall_s,
        "forwards": forwards,
        "epoch": epoch,
        "frozen_line_sha256": frozen.sha256,
        "supplement_line_sha256": supplement.sha256,
        "manifest_line_sha256": man.sha256,
        "scorer_sha256": inp.scorer_sha256,
        "binary_sha256": inp.exe_sha256,
        "code_commit": inp.code_commit,
        "label": frozen.row["label"],
        "note": format!("counts and sha256 only; logits mode as written under heldout/{}/, never committed, printed or copied off the Mac", v.set_dir_segment()),
    });
    disclose_policy(&mut row, &policy, v);
    let row = append_row(inp.q2_ledger, &row)?;
    Ok(row)
}

/// Versioned not-run declaration builder.
pub fn not_run_row_for(
    q2: &[LedgerLine],
    set: &str,
    ruling: &Path,
    version: RegistrationVersion,
) -> Result<Value, String> {
    let set = set_name(set)?;
    let frozen_kind = version.frozen_kind();
    let not_run_kind = version.not_run_kind();
    let heldout_kind = version.heldout_kind();
    let scores_kind = version.scores_kind();
    let frozen = exactly_one(q2, frozen_kind)
        .map_err(|e| format!("a not-run declaration follows the frozen row: {e}"))?;
    let of_set = |kind: &str| {
        q2.iter()
            .filter(|l| l.row["kind"] == kind && l.row["set"] == set)
            .count()
    };
    if of_set(not_run_kind) > 0 {
        return Err(format!(
            "a {not_run_kind} row for {set} exists: it is written once"
        ));
    }
    if of_set(heldout_kind) > 0 || of_set(scores_kind) > 0 {
        return Err(format!(
            "{set} was read: a read set is never declared not run"
        ));
    }
    let died = deaths_for(q2, set, version);
    if died == 0 {
        return Err(format!(
            "{set} has no death row: only a set whose forward died is declared not run"
        ));
    }
    if version != RegistrationVersion::Quick2 {
        return Err(format!(
            "refused: {HELDOUT_RULING} covers quick2 only; {} has no ruling that lets a set go unread",
            version.arm()
        ));
    }
    let name = Path::new(HELDOUT_RULING).file_name();
    if ruling.file_name() != name {
        return Err(format!(
            "{} is not the ruling ({HELDOUT_RULING})",
            ruling.display()
        ));
    }
    let body = files::read_bounded(ruling, MAX_SMALL_BYTES, "the ruling")?;
    Ok(
        json!({"kind": not_run_kind, "arm": version.arm(), "quick": version.is_quick(), "set": set, "deaths": died,
        "of": MAX_DEATHS, "frozen_line_sha256": frozen.sha256, "label": frozen.row["label"],
        "reason": format!("not run: death {died} of {MAX_DEATHS}, retry not taken by the ruling; no {set} logit of this arm exists"),
        "ruling": {"path": HELDOUT_RULING, "sha256": sha256_hex(&body)}}),
    )
}

/// `qd-heads quick2 not-run`: declares a held-out set not run (the 2026-11-22 ruling), once per
/// set, only for a set with at least one death row and no read. The door then refuses the set and
/// the report lists it under `not_run`. Returns the row; the caller adds the commit and binary.
pub fn not_run_row(q2: &[LedgerLine], set: &str, ruling: &Path) -> Result<Value, String> {
    let version = detect_version_from_ledger(q2);
    not_run_row_for(q2, set, ruling, version)
}

// ---------------------------------------------------------------------------------------------
// The join.

pub fn records_dir_for(build_root: &Path, version: RegistrationVersion, set: &str) -> PathBuf {
    build_root
        .join("heldout")
        .join("scores")
        .join(format!("2b-{}", version.arm()))
        .join(set)
}

pub fn records_dir(build_root: &Path, set: &str) -> PathBuf {
    records_dir_for(build_root, RegistrationVersion::Quick2, set)
}

fn index_sha(records: &[Value]) -> Result<String, String> {
    let mut s = String::new();
    for r in records {
        let row = r["row"].as_u64().ok_or("a record has no row")?;
        let slot = r["slot"].as_str().ok_or("a record has no slot")?;
        s.push_str(&format!("{row}\t{slot}\n"));
    }
    Ok(sha256_hex(s.as_bytes()))
}

pub struct RecordsInputs<'a> {
    pub build_root: &'a Path,
    pub j4_ledger: &'a Path,
    pub q2_ledger: &'a Path,
    pub set: &'a str,
    pub exe_sha256: &'a str,
    pub code_commit: &'a str,
}

/// `qd-heads quick2-records`: the join, once per test set. Row identity, cluster and reference come
/// from arm c's 2B records; the index must map exactly their (line, slot) set.
pub fn records_pass(inp: &RecordsInputs<'_>) -> Result<Value, String> {
    let set = set_name(inp.set)?;
    let q2 = q2_lines(inp.q2_ledger)?;
    let v = detect_version_from_ledger(&q2);
    let scores_kind = v.scores_kind();
    let frozen_kind = v.frozen_kind();
    let heldout_kind = v.heldout_kind();
    if q2
        .iter()
        .any(|l| l.row["kind"] == scores_kind && l.row["set"] == set)
    {
        return Err(format!("a {scores_kind} row for {set} exists: joined once"));
    }
    let frozen = exactly_one(&q2, frozen_kind)?;
    let lg: Vec<&LedgerLine> = q2
        .iter()
        .filter(|l| l.row["kind"] == heldout_kind && l.row["set"] == set)
        .collect();
    let [lg] = lg.as_slice() else {
        return Err(format!(
            "{} {heldout_kind} rows for {set}; exactly one is required",
            lg.len()
        ));
    };
    if lg.row["frozen_line_sha256"] != frozen.sha256.as_str() {
        return Err("the logits row names another frozen row".into());
    }
    let specs = synth_career::fixture()?;
    let dir = set_dir_for(inp.build_root, v, set);
    if file_sha256(&dir.join("index.jsonl"))? != lg.row["index_sha256"].as_str().unwrap_or("") {
        return Err("the index differs from its logits row".into());
    }
    let index = read_index(&dir)?;
    let rows_sha = lg.row["rows_manifest_sha256"].as_str().unwrap_or("");
    let mut by_seed: BTreeMap<u64, Logits> = BTreeMap::new();
    for f in lg.row["forwards"]
        .as_array()
        .ok_or("the logits row has no forwards")?
    {
        let seed = f["seed"].as_u64().ok_or("a forward has no seed")?;
        let l = read_logits(
            &dir.join("logits").join(format!("seed{seed}")),
            rows_sha,
            f["adapter_sha256"].as_str().unwrap_or(""),
            seed,
            &index,
            &specs,
        )?;
        if f["logits_sha256"] != l.logits_sha256.as_str() {
            return Err(format!("seed {seed}: the logits differ from their row"));
        }
        by_seed.insert(seed, l);
    }
    if by_seed.keys().copied().collect::<Vec<_>>() != SEEDS {
        return Err("the logits row does not hold seeds 0, 1 and 2".into());
    }
    // Arm c's 2B records at this set: row identity, cluster and reference.
    let j4 = ledger_lines(inp.j4_ledger)?;
    let c: Vec<&LedgerLine> = j4
        .iter()
        .filter(|l| {
            l.row["kind"] == ARM_C_SCORES_KIND
                && l.row["arm"] == "c"
                && l.row["base"] == "2b"
                && l.row["set"] == set
        })
        .collect();
    let [c] = c.as_slice() else {
        return Err(format!(
            "{} arm c {ARM_C_SCORES_KIND} rows for 2b {set}; exactly one is required",
            c.len()
        ));
    };
    let c_path = PathBuf::from(
        c.row["records_path"]
            .as_str()
            .ok_or("arm c's row has no records_path")?,
    );
    let c_body = files::read_bounded(&c_path, MAX_RECORDS_BYTES, "arm c records")?;
    if c.row["records_sha256"] != sha256_hex(&c_body).as_str() {
        return Err("arm c's records differ from their scores row".into());
    }
    let c_text = String::from_utf8(c_body).map_err(|_| "arm c records: not UTF-8".to_owned())?;
    let c_records: Vec<Value> = c_text
        .lines()
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).map_err(|_| format!("arm c record {}: not JSON", i + 1))
        })
        .collect::<Result<_, _>>()?;
    let row_index_sha256 = index_sha(&c_records)?;
    if c.row["row_index_sha256"] != row_index_sha256.as_str() {
        return Err("arm c's record rows differ from its row_index_sha256".into());
    }
    let file = format!("{set}.jsonl");
    let mut ordinal_of: HashMap<(usize, String), usize> = HashMap::new();
    for e in &index {
        if e.source != file {
            return Err(format!(
                "index ordinal {}: source {:?} is not {file}",
                e.i, e.source
            ));
        }
        if ordinal_of.insert((e.line, e.slot.clone()), e.i).is_some() {
            return Err(format!("index ordinal {}: (line, slot) repeats", e.i));
        }
    }
    let record_keys: BTreeSet<(usize, String)> = c_records
        .iter()
        .map(|r| {
            Ok((
                r["line"].as_u64().ok_or("a record has no line")? as usize,
                r["slot"].as_str().ok_or("a record has no slot")?.to_owned(),
            ))
        })
        .collect::<Result<_, String>>()?;
    if record_keys != ordinal_of.keys().cloned().collect::<BTreeSet<_>>() {
        return Err(
            "the index does not map exactly the (line, slot) set of arm c's records".into(),
        );
    }
    let mut body = String::new();
    let mut ties = 0usize;
    let mut per_slot: BTreeMap<String, usize> = BTreeMap::new();
    let mut clusters: BTreeSet<String> = BTreeSet::new();
    for r in &c_records {
        let slot = r["slot"].as_str().ok_or("a record has no slot")?;
        let line = r["line"].as_u64().ok_or("a record has no line")? as usize;
        let spec = slot_of(&specs, slot)?;
        let k = spec.options.len();
        let options: Vec<usize> = (0..k).collect();
        let i = ordinal_of[&(line, slot.to_owned())];
        let mut seeds = Vec::new();
        for (seed, l) in &by_seed {
            let beta = frozen.row["temperatures"][seed.to_string()][slot]["beta"]
                .as_f64()
                .filter(|b| b.is_finite() && *b > 0.0)
                .ok_or_else(|| format!("seed {seed} {slot}: no positive beta in the frozen row"))?;
            let e = seed_entry(*seed, &l.rows[i], &options, k, beta);
            if e["tie"] == true {
                ties += 1;
            }
            seeds.push(e);
        }
        let mut m = r
            .as_object()
            .ok_or("a record that is not an object")?
            .clone();
        m.insert("seeds".into(), json!(seeds));
        body.push_str(&Value::Object(m).to_string());
        body.push('\n');
        *per_slot.entry(slot.to_owned()).or_default() += 1;
        if let Some(cl) = r["cluster_id"].as_str() {
            clusters.insert(cl.to_owned());
        }
    }
    let out_dir = records_dir_for(inp.build_root, v, set);
    let final_path = out_dir.join("records.jsonl");
    let partial = out_dir.join("records.jsonl.partial");
    if final_path.exists() {
        return Err(format!("{} exists: joined once", final_path.display()));
    }
    if partial.exists() {
        std::fs::remove_file(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    }
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    write_new(&partial, body.as_bytes(), 0o400)?;
    std::fs::rename(&partial, &final_path).map_err(|e| format!("{}: {e}", final_path.display()))?;
    let row = json!({"kind": scores_kind, "arm": v.arm(), "quick": v.is_quick(), "base": "2b", "set": set,
        "records_path": final_path, "records_sha256": sha256_hex(body.as_bytes()),
        "row_index_sha256": row_index_sha256, "eval_lines": c.row["eval_lines"],
        "records": c_records.len(), "records_by_slot": per_slot, "clusters": clusters.len(),
        "top1_ties": ties, "label": frozen.row["label"],
        "meta": {"arm_c_scores_line_sha256": c.sha256, "logits_line_sha256": lg.sha256,
                 "frozen_line_sha256": frozen.sha256},
        "binary_sha256": inp.exe_sha256, "code_commit": inp.code_commit,
        "note": "counts only; records mode 0400 under heldout/scores/, never committed, printed or copied off the Mac"});
    let row = append_row(inp.q2_ledger, &row)?;
    Ok(row)
}

// ---------------------------------------------------------------------------------------------
// The report.

/// `qd-heads quick2-report`: the registered comparisons on both test cells beside arm d (`2b/d`) and
/// arm c (`2b/c`), from the J4 world and this arm's records, read one way only. Once.
pub fn report_row(
    j4_ledger: &Path,
    q2_ledger: &Path,
    build_root: &Path,
    exe_sha256: &str,
    code_commit: &str,
) -> Result<Value, String> {
    use crate::decisions::{
        Engine, Metric, Restrict, SETS, Side, compare, load, report_json, slot_thresholds,
        test_cells,
    };
    let q2 = q2_lines(q2_ledger)?;
    let v = detect_version_from_ledger(&q2);
    let report_kind = v.report_kind();
    let frozen_kind = v.frozen_kind();
    let scores_kind = v.scores_kind();
    let not_run_kind = v.not_run_kind();
    let heldout_kind = v.heldout_kind();
    let arm = v.arm();
    let arm_label = v.arm_label();
    if q2.iter().any(|l| l.row["kind"] == report_kind) {
        return Err(format!("a {report_kind} row exists: it is written once"));
    }
    let frozen = exactly_one(&q2, frozen_kind)?;
    let mut score_rows: Vec<(&str, &LedgerLine)> = Vec::new();
    let mut not_run = Vec::new();
    for set in SETS {
        let of_set = |kind: &str| -> Vec<&LedgerLine> {
            q2.iter()
                .filter(|l| l.row["kind"] == kind && l.row["set"] == set)
                .collect()
        };
        match (
            of_set(scores_kind).as_slice(),
            of_set(not_run_kind).as_slice(),
        ) {
            ([l], []) => score_rows.push((set, l)),
            ([], [d]) => {
                if d.row["frozen_line_sha256"] != frozen.sha256.as_str() {
                    return Err(format!("the {set} not-run row names another frozen row"));
                }
                let died = deaths_for(&q2, set, v);
                if died == 0 {
                    return Err(format!("{set} is declared not run but has no death row"));
                }
                not_run.push(json!({"set": set, "deaths": died, "of": MAX_DEATHS,
                    "reason": d.row["reason"], "ruling": d.row["ruling"],
                    "not_run_line_sha256": d.sha256}));
            }
            ([], ds @ [_, _, ..]) => {
                return Err(format!(
                    "{} {not_run_kind} rows for {set}; at most one is allowed",
                    ds.len()
                ));
            }
            ([_, ..], [_, ..]) => {
                return Err(format!(
                    "{set} has both a {scores_kind} row and a {not_run_kind} row"
                ));
            }
            (m, _) => {
                return Err(format!(
                    "{} {scores_kind} rows for {set}; exactly one is required",
                    m.len()
                ));
            }
        }
    }
    if score_rows.is_empty() {
        return Err("no set was read: the arm is val-only and has no report row".into());
    }
    let read: Vec<&str> = score_rows.iter().map(|(s, _)| *s).collect();
    let mut w = load(j4_ledger, build_root)?;
    let rep = report_json(
        Path::new(frozen.row["report_path"].as_str().ok_or("no report_path")?),
        &frozen.row["report_sha256"],
    )?;
    let mut per = BTreeMap::new();
    for spec in &w.specs {
        let seeds: Vec<&Value> = SEEDS
            .iter()
            .map(|s| {
                rep["slots"][&spec.slot]["per_seed"]
                    .as_array()
                    .and_then(|p| p.iter().find(|p| p["seed"] == *s))
                    .map(|p| &p["thresholds"])
                    .ok_or_else(|| format!("{} seed {s}: no thresholds", spec.slot))
            })
            .collect::<Result<_, _>>()?;
        per.insert(spec.slot.clone(), slot_thresholds(&seeds, spec)?);
    }
    w.thresholds.insert(arm_label.to_owned(), per);
    let mut prov = serde_json::Map::new();
    for (set, l) in score_rows {
        if l.row["meta"]["frozen_line_sha256"] != frozen.sha256.as_str() {
            return Err(format!("the {set} records name another frozen row"));
        }
        let path = PathBuf::from(l.row["records_path"].as_str().ok_or("no records_path")?);
        let body = files::read_bounded(&path, MAX_RECORDS_BYTES, "quick2 records")?;
        if l.row["records_sha256"] != sha256_hex(&body).as_str() {
            return Err(format!("{} differs from its row", path.display()));
        }
        let text = String::from_utf8(body).map_err(|_| "quick2 records: not UTF-8".to_owned())?;
        let (rows, seeds) = crate::metrics::parse_arm(&text, arm_label)?;
        let sd = w
            .sets
            .get_mut(set)
            .ok_or_else(|| format!("no J4 records for {set}"))?;
        if rows != sd.rows {
            return Err(format!(
                "{arm_label} {set}: its record rows differ from the comparators'"
            ));
        }
        sd.arms.insert(arm_label.to_owned(), seeds);
        prov.insert(format!("{arm_label}/{set}"), json!(l.sha256));
    }
    let specs = w.specs.clone();
    let mut e = Engine::new(&w)?;
    let me = Side::Arm(arm_label.to_owned());
    let mut primary = Vec::new();
    let mut slot_ece = Vec::new();
    for spec in &specs {
        for (cell, set) in test_cells().into_iter().filter(|(_, s)| read.contains(s)) {
            let (pt, _, _) = e.point(&me, spec, cell, Restrict::All, false)?;
            slot_ece.push(crate::calib_report::slot_ece_gate_json(
                &spec.slot,
                set,
                pt.ece_ew15_cal,
                pt.ece_em15_cal,
                crate::calib_report::MAX_CALIBRATED_ECE_GATE,
            ));
            for metric in [Metric::MacroF1, Metric::EceCal] {
                for against in ["2b/c", "2b/d"] {
                    let c = compare(
                        &mut e,
                        &me,
                        &Side::Arm(against.to_owned()),
                        spec,
                        cell,
                        Restrict::All,
                        false,
                        metric,
                    )?;
                    primary.push(json!({"slot": spec.slot, "set": set, "against": against,
                        "reading": one_way(&c), "comparison": c}));
                }
            }
        }
    }
    let mut labels = json!({
        "quick": frozen.row["label"],
        "prompt": format!("bare prompt (empty target summary) versus arm d's {} prompt: every comparison with arm d is bare vs arm d's summary prompt", w.arm_d_branch),
        "role_fit_labels": "role_fit labels were read under the summary; this arm scored the bare prompt",
        "arm_d_position_bias": "arm d's first-letter position bias makes 'above arm d' a weak bar",
        "text_mode": qd_prep::vani_pool::TEXT_SCREEN_MODE,
        "text": "eval and train descriptions both screened with vani_pool::TEXT_SCREEN_MODE",
        "gate": "the synthetic gate does not bound real postings",
        "reading": "above beyond the registered floor stands; within or below reads 'not shown', never worse",
        "teacher_agreement": "all macro-F1 and ECE numbers are teacher agreement against Sonnet/Haiku labels, not owner ground truth (0 per-slot owner labels; 0 committed d1-ultra metric rows)",
    });
    let departed = !not_run.is_empty()
        || q2
            .iter()
            .any(|l| l.row["kind"] == heldout_kind && l.row.get("departure").is_some());
    if departed {
        labels["departure"] = json!(format!(
            "departure: {HELDOUT_RULING} (Fable under the owner's 'Ask fable'): test_employer forwarded under --wall-clock-cap-s {TEST_EMPLOYER_CAP_S}; a set with a death may be declared not run; scorer and driver byte-identical to the frozen pins; the held-out rows' binary and commit differ from the frozen row's"
        ));
    }
    let row = json!({"kind": report_kind, "family": v.family(), "arm": arm, "quick": v.is_quick(),
        "label": frozen.row["label"],
        "labels": labels, "epoch": frozen.row["epoch"], "primary": primary, "not_run": not_run,
        "slot_ece": slot_ece, "ece_gate": crate::calib_report::MAX_CALIBRATED_ECE_GATE,
        "label_provenance": crate::calib_report::teacher_agreement_provenance(),
        "against": ["2b/c", "2b/d"], "provenance": prov, "frozen_line_sha256": frozen.sha256,
        "j4_provenance": w.provenance, "binary_sha256": exe_sha256, "code_commit": code_commit,
        "secondary": "report-only; read by no J4 decision",
        "note": "seed-mean macro-F1 and ECE per slot and cell with intervals; no per-class number"});
    let row = append_row(q2_ledger, &row)?;
    Ok(row)
}

// ---------------------------------------------------------------------------------------------
// Command line (`qd-heads quick2 <command>`).

#[derive(clap::Args, Clone)]
pub struct Common {
    #[arg(long)]
    pub build_root: PathBuf,
    /// The J4 ledger: read, never written (manifest, features identity, arm c and arm d records).
    #[arg(long)]
    pub j4_ledger: PathBuf,
    #[arg(long)]
    pub j2_ledger: PathBuf,
    /// The quick2 ledger: the only file this arm's commands write to.
    #[arg(long)]
    pub ledger: PathBuf,
    #[arg(long)]
    pub registration: PathBuf,
}

#[derive(clap::Subcommand)]
pub enum Cmd {
    /// Render val into label-free rows under heldout/quick2/val/ (held-out sets render only
    /// inside `heldout`, after the door). Prints counts only.
    Render {
        #[command(flatten)]
        c: Common,
        #[arg(long)]
        snapshot: PathBuf,
    },
    /// Read the nine val forwards and print the selected epoch and each epoch's mean (val only).
    Select {
        #[command(flatten)]
        c: Common,
        #[arg(long)]
        adapters_dir: PathBuf,
    },
    /// The frozen row, once: selection, per-seed per-slot temperatures, the val report.
    Freeze {
        #[command(flatten)]
        c: Common,
        #[arg(long)]
        adapters_dir: PathBuf,
        /// tools/job_lora_score.py, hashed into the row.
        #[arg(long)]
        scorer: PathBuf,
    },
    /// The supplement row, once, after the frozen row and the J1 key.
    Supplement {
        #[command(flatten)]
        c: Common,
        #[arg(long)]
        j1: PathBuf,
    },
    /// One held-out read of one test set: the only entry to a lora_quick2 held-out read.
    Heldout {
        #[command(flatten)]
        c: Common,
        #[arg(long)]
        set: String,
        #[arg(long)]
        j1: PathBuf,
        #[arg(long)]
        adapters_dir: PathBuf,
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        scorer: PathBuf,
        #[arg(long)]
        python: PathBuf,
        /// Optional override for contiguous shard size (defaults to policy DEFAULT_SHARD_ROWS).
        #[arg(long)]
        shard_rows: Option<usize>,
        /// Optional override for total forward wall-clock budget in seconds.
        #[arg(long)]
        total_wall_budget_s: Option<u64>,
        /// Resume from an existing verified `.partial` directory, skipping completed shards.
        #[arg(long, default_value_t = false)]
        resume: bool,
    },
    /// Join one test set's logits to arm c's records, once.
    Records {
        #[command(flatten)]
        c: Common,
        #[arg(long)]
        set: String,
    },
    /// Declare a held-out set not run after a death, once (the 2026-11-22 ruling); the door then
    /// refuses it and the report lists it under not_run.
    NotRun {
        #[command(flatten)]
        c: Common,
        #[arg(long)]
        set: String,
        /// The AUDIT ruling file, hashed into the row.
        #[arg(long)]
        ruling: PathBuf,
    },
    /// The report row, once: each primary comparison's reading (above or not shown).
    Report {
        #[command(flatten)]
        c: Common,
    },
}

fn repo_of(ledger: &Path) -> Result<PathBuf, String> {
    ledger
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| format!("{}: not under <repo>/ledger", ledger.display()))
}

/// The snapshot's identity held to the J4 features row, and the registration's base: the pins every
/// rows manifest carries.
fn base_pins(
    j4: &[LedgerLine],
    reg: &Registration,
    snapshot: &Snapshot,
) -> Result<(String, String), String> {
    let features = crate::heldout::val_features_row(j4, "2b")?;
    crate::heldout::check_snapshot(&features["identity"], snapshot)?;
    let weights = features["identity"]["weights_sha256"]
        .as_str()
        .unwrap_or("");
    if reg.data["base"]["safetensors_sha256"] != weights {
        return Err("the snapshot is not the registration's base".into());
    }
    let tok = features["identity"]["tokenizer_sha256"]
        .as_str()
        .unwrap_or("");
    Ok((weights.to_owned(), tok.to_owned()))
}

/// `render` for val only: the label-free rows and the Mac-only index.
pub fn render_val(c: &Common, snapshot: &Snapshot) -> Result<Rendered, String> {
    let reg = load_registration(&c.registration)?;
    check_v2_prerequisites(&reg)?;
    let j4 = ledger_lines(&c.j4_ledger)?;
    let (weights, tok_sha) = base_pins(&j4, &reg, snapshot)?;
    let specs = synth_career::fixture()?;
    let tok = tokenizers::Tokenizer::from_file(&snapshot.tokenizer)
        .map_err(|_| "the tokenizer does not load".to_owned())?;
    let (lines, source_sha256) = val_lines(&c.build_root, &c.j2_ledger, &specs)?;
    render(
        &RenderInputs {
            set: "val",
            lines: &lines,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &weights,
            tokenizer_json_sha256: &tok_sha,
            source_sha256: &source_sha256,
        },
        &set_dir_for(&c.build_root, reg.version, "val"),
    )
}

pub fn run(cmd: Cmd) -> Result<(), String> {
    let exe = crate::run::current_exe_sha256();
    match cmd {
        Cmd::Render { c, snapshot } => {
            let r = render_val(&c, &Snapshot::in_dir(&snapshot))?;
            println!(
                "rendered val: {} rows {:?} at {}",
                r.rows,
                r.by_slot,
                r.dir.display()
            );
            Ok(())
        }
        Cmd::Select { c, adapters_dir } => {
            let (sel, _, _) = select(&SelectInputs {
                build_root: &c.build_root,
                j2_ledger: &c.j2_ledger,
                q2_ledger: &c.ledger,
                registration: &c.registration,
                adapters_dir: &adapters_dir,
            })?;
            println!("selected epoch {} of {:?}", sel.epoch, sel.means);
            Ok(())
        }
        Cmd::Freeze {
            c,
            adapters_dir,
            scorer,
        } => {
            let sel = SelectInputs {
                build_root: &c.build_root,
                j2_ledger: &c.j2_ledger,
                q2_ledger: &c.ledger,
                registration: &c.registration,
                adapters_dir: &adapters_dir,
            };
            let row = freeze(&FreezeInputs {
                select: &sel,
                scorer_sha256: &file_sha256(&scorer)?,
                exe_sha256: &exe?,
                code_commit: &crate::clean_head(&repo_of(&c.ledger)?)?,
            })?;
            println!(
                "wrote {} at epoch {}",
                row["kind"].as_str().unwrap_or(FROZEN_KIND),
                row["epoch"]
            );
            Ok(())
        }
        Cmd::Supplement { c, j1 } => {
            let reg = load_registration(&c.registration)?;
            check_v2_prerequisites(&reg)?;
            let mut row = supplement_row_for(
                &q2_lines(&c.ledger)?,
                &ledger_lines(&c.j4_ledger)?,
                &j1,
                reg.version,
            )?;
            row["code_commit"] = json!(crate::clean_head(&repo_of(&c.ledger)?)?);
            row["binary_sha256"] = json!(exe?);
            append_row(&c.ledger, &row)?;
            println!("wrote {}", reg.version.supplement_kind());
            Ok(())
        }
        Cmd::Heldout {
            c,
            set,
            j1,
            adapters_dir,
            snapshot,
            scorer,
            python,
            shard_rows,
            total_wall_budget_s,
            resume,
        } => {
            let snap = Snapshot::in_dir(&snapshot);
            let scorer_sha256 = file_sha256(&scorer)?;
            let mut policy = heldout_policy(&set)?;
            if let Some(sr) = shard_rows {
                policy.shard_rows = sr;
            }
            if let Some(budget) = total_wall_budget_s {
                policy.total_wall_budget_s = budget;
            }
            let row = heldout_pass_with_options(
                &HeldoutInputs {
                    build_root: &c.build_root,
                    j4_ledger: &c.j4_ledger,
                    j2_ledger: &c.j2_ledger,
                    q2_ledger: &c.ledger,
                    registration: &c.registration,
                    j1: &j1,
                    adapters_dir: &adapters_dir,
                    snapshot: &snap,
                    set: &set,
                    scorer_sha256: &scorer_sha256,
                    exe_sha256: &exe?,
                    code_commit: &crate::clean_head(&repo_of(&c.ledger)?)?,
                },
                &ProcessScorer {
                    python,
                    script: scorer,
                    registration: c.registration.clone(),
                    base: snapshot,
                },
                HeldoutOptions { policy, resume },
            )?;
            println!(
                "read {}: {} rows, {} shards, {} forwards",
                row["set"], row["rows"], row["shard_count"], 3
            );
            Ok(())
        }
        Cmd::Records { c, set } => {
            let row = records_pass(&RecordsInputs {
                build_root: &c.build_root,
                j4_ledger: &c.j4_ledger,
                q2_ledger: &c.ledger,
                set: &set,
                exe_sha256: &exe?,
                code_commit: &crate::clean_head(&repo_of(&c.ledger)?)?,
            })?;
            println!(
                "joined {}: {} records over {} clusters",
                row["set"], row["records"], row["clusters"]
            );
            Ok(())
        }
        Cmd::NotRun { c, set, ruling } => {
            let reg = load_registration(&c.registration)?;
            let mut row = not_run_row_for(&q2_lines(&c.ledger)?, &set, &ruling, reg.version)?;
            row["code_commit"] = json!(crate::clean_head(&repo_of(&c.ledger)?)?);
            row["binary_sha256"] = json!(exe?);
            append_row(&c.ledger, &row)?;
            println!("wrote {} for {}", reg.version.not_run_kind(), row["set"]);
            Ok(())
        }
        Cmd::Report { c } => {
            let row = report_row(
                &c.j4_ledger,
                &c.ledger,
                &c.build_root,
                &exe?,
                &crate::clean_head(&repo_of(&c.ledger)?)?,
            )?;
            for p in row["primary"].as_array().into_iter().flatten() {
                println!(
                    "{} {} {} vs {}: {} (underpowered {}, floor {})",
                    p["slot"].as_str().unwrap_or(""),
                    p["set"].as_str().unwrap_or(""),
                    p["comparison"]["metric"].as_str().unwrap_or(""),
                    p["against"].as_str().unwrap_or(""),
                    p["reading"].as_str().unwrap_or(""),
                    p["comparison"]["underpowered"],
                    p["comparison"]["floor"]
                );
            }
            for n in row["not_run"].as_array().into_iter().flatten() {
                println!(
                    "{}: {}",
                    n["set"].as_str().unwrap_or(""),
                    n["reason"].as_str().unwrap_or("")
                );
            }
            Ok(())
        }
    }
}
