//! `qd-train-data`'s checks: **no benchmark target is in the train set** (the human's Q1 ruling,
//! 2026-10-17, `AUDIT/harden-2026-10-17/human-ruling-2026-10-17.md`; mistakes M6/M7/M8, the v5r
//! shards that trained on MMLU and CLINC test items).
//!
//! A train set is a shard set (a directory: `header.json`, token ids, no text) or an
//! `examples.jsonl` (text). Four tiers, each a [`TriState`], and the verdict is their
//! [`aggregate`]: any hit is `FAILED`; otherwise any tier that could not run makes it `NOT_RUN`;
//! only all four ran and clean is `PASS`. A tier that could not run is never a pass, and the
//! coverage block says how many targets no tier could scan, never presenting a capped coverage as
//! complete.
//!
//! * `forbidden_family`: rows of a family the v6 rules empty of training rows
//!   ([`FORBIDDEN_FAMILIES`], Fable's R2: MMLU at zero). From the train manifest's entries (shard
//!   set) or the examples. No text needed.
//! * `clinc_digest`: a CLINC row's id carries the blake2b-8 digest of its stripped utterance
//!   (`qd_data.mixture.clinc_keys`); a target whose digest equals one is that very utterance. Exact,
//!   any length, no text needed, so a shard set can be checked for CLINC test items.
//! * `ngram`: word 8-gram containment of every target in each example, through qd-prep's
//!   positive-controlled scan ([`qd_prep::pool::scan`]): a scan that cannot demonstrate a planted
//!   hit is refused (`NOT_RUN`), never reported as zero hits. Needs text.
//! * `exact_short`: targets under n words have no n-gram, so the scan cannot see them (2,454 of
//!   CLINC's 5,500 test items, `GAP-CLINC-TEST-TARGETS-8GRAM-BLIND-2026-10-06`). Under the owner's
//!   ruling of 2026-10-19 (`AUDIT/harden-2026-10-17/human-ruling-2026-10-19.md`) a row is a hit
//!   only when its WHOLE strip-v2 text, normalised, equals a short target. The matcher is
//!   [`qd_prep::exact_short`], the one `qd-prep containment` (the builder) runs, so the gate and
//!   the builder cannot disagree. `--examples` must be the strip-v2 text (the exporter's
//!   `stripped.jsonl`); on unstripped prompts a whole-text match cannot happen by construction.
//!   Own planted-copy control. Needs text.
//!
//! What this does not establish: a *paraphrase* of a short target. A target equal to one line
//! inside a longer text is not a hit; the coverage block counts those rows and distinct targets
//! (`short_embedded_rows`, `short_embedded_targets`) so that residual is a number.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use qd_prep::blake2b::Keyed;
use qd_prep::code_screen::{CodeRefusal, screen_code};
use qd_prep::containment::ATTESTATION_VERSION;
use qd_prep::decisions::{Candidate, Gold, TargetSet};
use qd_prep::exact_short::{ShortTargets, code_tokens, token_count};
use qd_prep::heldout::refuse_training_input;
use qd_prep::pool;
use qd_prep::sha256::sha256_hex;
use serde::Deserialize;
use serde_json::{Value, json};

pub use crate::tristate::{TriState, aggregate};

use crate::pool_policy::{
    DEFAULT_POLICY_REL_PATH, J5_AGREED_ROWS_SHA256, PolicyContract, RunTarget, STOPPED_EXCEPTIONS,
    VaniRow, Visibility, check_cloud_train_rows, check_run_target, evaluate_manifest_profile,
    is_disallowed_domain, is_disallowed_provenance, is_exact_vani_agreed, is_known_domain,
    is_known_provenance, is_private_only_licence, is_synthetic_by_rule_licence, is_vani_agreed,
    merge_targets, parse_visibility,
};

/// The exit code of a verdict that found a benchmark target in the train set.
pub const EXIT_FAILED: u8 = 1;
/// The exit code of a verdict that could not be reached (the Makefile's `NOT_RUN`).
pub const EXIT_NOT_RUN: u8 = 3;

/// The rule's word n and containment threshold (`qd_train.replay.DEFAULT_N`, `DEFAULT_THRESHOLD`).
pub const DEFAULT_N: u32 = 8;
pub const DEFAULT_THRESHOLD: f64 = 0.5;
/// Families v6 trains on zero rows of (`real_tokenizer_pipeline.V6_EMPTY_TRAIN_FAMILY`).
pub const FORBIDDEN_FAMILIES: [&str; 1] = ["knowledge.multiple_choice"];
/// The CLINC source whose row ids carry the utterance digest.
pub const CLINC_SOURCE: &str = "clinc/clinc_oos";
/// Schema identifier of the versioned benchmark target manifest (`data/targets/*.json`).
pub const TARGET_MANIFEST_SCHEMA: &str = "qd-benchmark-targets/v1";
/// Schema version of the versioned benchmark target manifest.
pub const TARGET_MANIFEST_VERSION: u64 = 1;
/// Benchmark suites every active target manifest must register and require.
pub const REQUIRED_MANIFEST_SUITES: [&str; 14] = [
    "MMLU",
    "CLINC",
    "SWE-bench",
    "SWE-bench_Lite",
    "Loc-Bench_V1",
    "HumanEval",
    "MBPP",
    "BigCodeBench",
    "LiveCodeBench",
    "CyberSecEval",
    "SecCodePLT",
    "CVEBench",
    "CodeReviewer",
    "TSSB-3M",
];
/// Most hit ids named per tier.
pub const SAMPLE_IDS: usize = 8;
/// Most planted copies the `exact_short` control plants (the n-gram control has qd-prep's bound).
pub const EXACT_CONTROL_MAX: usize = 4096;
/// Bound decontamination sidecar written into every training shard directory.
pub const DECONTAM_SIDECAR_NAME: &str = "decontam_sidecar.json";
/// Expected prefix of `exact_short_rule` in the sidecar (matches `qd_prep::exact_short`).
pub const EXACT_SHORT_RULE_PREFIX: &str = "exact-short-v2:";
/// Bound on the train manifest read.
const MAX_MANIFEST_BYTES: u64 = 8 << 30;

#[derive(Clone, Debug)]
pub struct Inputs {
    /// A shard set directory, or an `examples.jsonl`.
    pub train: PathBuf,
    /// The text of the rows, for a shard set (which holds none). Optional for a directory.
    pub examples: Option<PathBuf>,
    /// The train manifest; default `<set>/../../data/pool/train.json` for a shard set.
    pub manifest: Option<PathBuf>,
    /// Versioned benchmark target manifest (`qd-benchmark-targets/v1`). When set, every required
    /// suite in [`REQUIRED_MANIFEST_SUITES`] must be present and SHA-256 verified or the check
    /// returns `NotRun`.
    pub target_manifest: Option<PathBuf>,
    /// Optional directory resolving relative target JSONL files in `target_manifest`
    /// (default: the manifest's parent directory).
    pub target_dir: Option<PathBuf>,
    /// `NAME=FILE` target sets, `{"id", "text"}` JSONL.
    pub targets: Vec<(String, PathBuf)>,
    pub forbid_families: Vec<String>,
    pub n: u32,
    pub threshold: f64,
    pub threads: usize,
    /// Where the run trains (`--run-target`). `None` is unstated, which refuses any `vani-agreed`
    /// row ([`tier_mac_only`]).
    pub run_target: Option<RunTarget>,
    /// Optional training policy profile name (`--profile`). When set (or when `policy_path` is
    /// set, or the train manifest records `training_profile`), the `training_profile` tier
    /// evaluates every entry against the shared JSON policy contract and fails closed if missing,
    /// unknown, or violated.
    pub profile: Option<String>,
    /// Path to the shared JSON training policy contract (`--policy`); defaults to
    /// `docs/training-policy.json`.
    pub policy_path: Option<PathBuf>,
}

/// One tier's result: its tri-state, how many train rows it found, and a few of their ids.
#[derive(Clone, Debug)]
pub struct Tier {
    pub name: &'static str,
    pub state: TriState,
    pub hits: u64,
    pub sample_ids: Vec<String>,
}

impl Tier {
    fn ran(name: &'static str, hits: u64, ids: Vec<String>, detail: String) -> Self {
        let sample_ids = ids.into_iter().take(SAMPLE_IDS).collect();
        let state = if hits == 0 {
            TriState::pass(detail)
        } else {
            TriState::fail(detail)
        };
        Tier {
            name,
            state,
            hits,
            sample_ids,
        }
    }

    fn not_run(name: &'static str, reason: impl Into<String>) -> Self {
        Tier {
            name,
            state: TriState::not_run(reason),
            hits: 0,
            sample_ids: Vec::new(),
        }
    }
}

/// How much of the target set some tier could scan. `unscanned` is what no tier that ran covers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    pub target_sets: usize,
    pub targets: usize,
    /// Targets with at least n words: the n-gram tier's.
    pub ngram_scannable: usize,
    /// Targets under n words (and at least one): the exact tier's, and only its.
    pub short: usize,
    /// Targets with no word at all: nothing can match them.
    pub no_words: usize,
    /// Targets no tier that ran could scan.
    pub unscanned: usize,
    /// The exact tier's residual (owner ruling 2026-10-19): train rows that hold a short target
    /// as one line inside a longer text. Not hits; counted so the residual is a number.
    pub short_embedded_rows: u64,
    /// Distinct short targets among those embedded matches.
    pub short_embedded_targets: u64,
}

#[derive(Clone, Debug)]
pub struct Verdict {
    pub tiers: Vec<Tier>,
    pub coverage: Coverage,
    pub overall: TriState,
    pub target_sha256: BTreeMap<String, String>,
    pub suite_coverage: BTreeMap<String, usize>,
}

impl Verdict {
    pub fn exit_code(&self) -> u8 {
        match &self.overall {
            TriState::Ran { passed: true, .. } => 0,
            TriState::Ran { passed: false, .. } => EXIT_FAILED,
            TriState::NotRun { .. } => EXIT_NOT_RUN,
        }
    }

    pub fn result_line(&self) -> String {
        match &self.overall {
            TriState::Ran { passed: true, .. } => {
                "RESULT: PASS - every tier ran and no benchmark target is in the train set.".into()
            }
            TriState::Ran { passed: false, .. } => {
                "RESULT: FAILED - a benchmark target is in the train set.".into()
            }
            TriState::NotRun { .. } => {
                "RESULT: NotRun - nothing was found, but a tier could not run.".into()
            }
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "overall": serde_json::to_value(&self.overall).unwrap_or(Value::Null),
            "tiers": self.tiers.iter().map(|t| json!({
                "tier": t.name,
                "state": serde_json::to_value(&t.state).unwrap_or(Value::Null),
                "hits": t.hits, "sample_ids": t.sample_ids,
            })).collect::<Vec<_>>(),
            "coverage": {
                "target_sets": self.coverage.target_sets, "targets": self.coverage.targets,
                "ngram_scannable": self.coverage.ngram_scannable, "short": self.coverage.short,
                "no_words": self.coverage.no_words, "unscanned": self.coverage.unscanned,
                "short_embedded_rows": self.coverage.short_embedded_rows,
                "short_embedded_targets": self.coverage.short_embedded_targets,
            },
            "target_sha256": self.target_sha256,
            "suite_coverage": self.suite_coverage,
        })
    }
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
pub struct TargetManifestEntry {
    pub name: String,
    pub suite: String,
    pub category: String,
    pub source_id: String,
    pub split: String,
    pub acquisition_origin: String,
    pub extraction_profile: String,
    pub file: String,
    pub sha256: String,
    #[serde(default = "default_true")]
    pub required: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TargetManifest {
    pub schema: String,
    pub version: u64,
    pub targets: Vec<TargetManifestEntry>,
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && !s.bytes().all(|b| b == b'0')
}

/// Load and validate a `qd-benchmark-targets/v1` JSON manifest, verifying that every suite in
/// [`REQUIRED_MANIFEST_SUITES`] is registered and marked `required: true`.
pub fn load_target_manifest(path: &Path) -> Result<TargetManifest, String> {
    let manifest: TargetManifest = read_json(path)?;
    if manifest.schema != TARGET_MANIFEST_SCHEMA {
        return Err(format!(
            "{}: target manifest schema is {:?}, expected {:?}",
            path.display(),
            manifest.schema,
            TARGET_MANIFEST_SCHEMA
        ));
    }
    if manifest.version != TARGET_MANIFEST_VERSION {
        return Err(format!(
            "{}: target manifest version is {}, expected {}",
            path.display(),
            manifest.version,
            TARGET_MANIFEST_VERSION
        ));
    }
    if manifest.targets.is_empty() {
        return Err(format!(
            "{}: target manifest has no targets",
            path.display()
        ));
    }
    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    let mut required_suites: BTreeSet<&str> = BTreeSet::new();
    for entry in &manifest.targets {
        if entry.name.trim().is_empty()
            || entry.suite.trim().is_empty()
            || entry.category.trim().is_empty()
            || entry.source_id.trim().is_empty()
            || entry.acquisition_origin.trim().is_empty()
            || entry.extraction_profile.trim().is_empty()
            || entry.file.trim().is_empty()
        {
            return Err(format!(
                "{}: target entry {:?} has an empty required metadata field",
                path.display(),
                entry.name
            ));
        }
        if !seen_names.insert(entry.name.as_str()) {
            return Err(format!(
                "{}: duplicate target name {:?}",
                path.display(),
                entry.name
            ));
        }
        if !is_sha256_hex(&entry.sha256) || entry.sha256.bytes().all(|b| b == b'0') {
            return Err(format!(
                "{}: target {:?} has invalid or all-zero placeholder sha256 {:?}",
                path.display(),
                entry.name,
                entry.sha256
            ));
        }
        if entry.required {
            required_suites.insert(entry.suite.as_str());
        }
    }
    let missing: Vec<&str> = REQUIRED_MANIFEST_SUITES
        .iter()
        .copied()
        .filter(|s| !required_suites.contains(s))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{}: target manifest is missing required benchmark suite(s): {missing:?}",
            path.display()
        ));
    }
    Ok(manifest)
}

type LoadedManifestTargets = (
    Vec<TargetSet>,
    BTreeMap<String, String>,
    BTreeMap<String, usize>,
    String,
);

fn load_manifest_targets(
    manifest_path: &Path,
    target_dir: Option<&Path>,
    cli_targets: &[(String, PathBuf)],
) -> Result<LoadedManifestTargets, String> {
    let manifest = load_target_manifest(manifest_path)?;
    let base_dir = target_dir.map(Path::to_path_buf).unwrap_or_else(|| {
        manifest_path
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    });
    let mut overrides: BTreeMap<&str, &Path> = BTreeMap::new();
    for (name, path) in cli_targets {
        if overrides.insert(name.as_str(), path.as_path()).is_some() {
            return Err(format!("--target {name:?} supplied twice"));
        }
    }
    let mut targets: Vec<TargetSet> = Vec::new();
    let mut target_sha256: BTreeMap<String, String> = BTreeMap::new();
    let mut suite_coverage: BTreeMap<String, usize> = BTreeMap::new();
    let mut manifest_names: BTreeSet<String> = BTreeSet::new();

    for entry in &manifest.targets {
        if !entry.required {
            continue;
        }
        manifest_names.insert(entry.name.clone());
        let path = match overrides.get(entry.name.as_str()) {
            Some(p) => (*p).to_path_buf(),
            None => {
                let rel = Path::new(&entry.file);
                if rel.is_absolute() {
                    rel.to_path_buf()
                } else {
                    base_dir.join(rel)
                }
            }
        };
        let (set, lines) = pool::read_target_file(&entry.name, &path).map_err(|reason| {
            format!(
                "required target {:?} (suite {}) at {}: {reason}",
                entry.name,
                entry.suite,
                path.display()
            )
        })?;
        if lines.sha256 != entry.sha256 {
            return Err(format!(
                "required target {:?} (suite {}) at {} sha256 {} does not match manifest pin {}",
                entry.name,
                entry.suite,
                path.display(),
                lines.sha256,
                entry.sha256
            ));
        }
        *suite_coverage.entry(entry.suite.clone()).or_default() += set.1.len();
        target_sha256.insert(entry.name.clone(), lines.sha256);
        targets.push(set);
    }

    for (name, path) in cli_targets {
        if manifest_names.contains(name) {
            continue;
        }
        let (set, lines) = pool::read_target_file(name, path)
            .map_err(|reason| format!("cannot read target set {name}: {reason}"))?;
        target_sha256.insert(name.clone(), lines.sha256);
        targets.push(set);
    }

    let detail = format!(
        "verified {} manifest target set(s) across {} required suite(s) from {}",
        manifest_names.len(),
        suite_coverage.len(),
        manifest_path.display()
    );
    Ok((targets, target_sha256, suite_coverage, detail))
}

/// A train row's identity as the manifest-level tiers read it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    id: String,
    source_id: String,
    family_id: String,
    licence_id: Option<String>,
    domain: Option<String>,
    provenance: Option<String>,
    /// The row is a `vani-agreed` row ([`is_vani_agreed`]).
    vani_agreed: bool,
    /// Every field of it that names `vani-agreed` names exactly that, no sub-source
    /// ([`is_exact_vani_agreed`]); only the `cloud-train-rows` exception reads this.
    exact_vani: bool,
}

#[derive(Deserialize)]
struct ManifestEntry {
    row_id: String,
    source_id: String,
    family_id: String,
    /// Optional: older manifests have neither. `source_id` alone already names a vani-agreed row.
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    licence_id: Option<String>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    provenance: Option<String>,
}

#[derive(Deserialize)]
struct Manifest {
    data_snapshot_hash: String,
    n_rows: u64,
    entries: Vec<ManifestEntry>,
    /// Where the run this manifest feeds trains, when the manifest says (`"mac"` or `"cloud"`).
    #[serde(default)]
    run_target: Option<String>,
    #[serde(default)]
    adapter_visibility: Option<Value>,
    #[serde(default)]
    admitted_sources_by_human: BTreeMap<String, String>,
}

#[derive(Default)]
struct ManifestMeta {
    run_target: Option<String>,
    adapter_visibility: Option<Value>,
    admitted_sources: BTreeSet<String>,
}

#[derive(Deserialize)]
struct Header {
    data_snapshot_hash: String,
}

#[derive(Deserialize)]
struct DecontamSidecar {
    version: u32,
    attestation_version: u32,
    data_snapshot_hash: String,
    exclusions_sha256: String,
    attestation_sha256: String,
    exact_short_rule: String,
    clean: bool,
    examples_file: String,
    examples_sha256: String,
    #[serde(default)]
    task_holdout_content_disjoint: Option<Value>,
}

/// Validate `decontam_sidecar.json` inside a shard directory against `header.json`, verify
/// `task_holdout_content_disjoint`, verify the bundled `examples_file` sha256, and return its
/// resolved path. Any missing or invalid artifact fails closed.
fn verify_shard_sidecar(shard_dir: &Path) -> Result<(PathBuf, String), String> {
    let header_path = shard_dir.join("header.json");
    let header: Header = read_json(&header_path)?;
    let sidecar_path = shard_dir.join(DECONTAM_SIDECAR_NAME);
    let sidecar: DecontamSidecar = read_json(&sidecar_path).map_err(|e| {
        format!(
            "missing or unreadable decontamination sidecar {DECONTAM_SIDECAR_NAME} ({e}); \
             rebuild the shard set with --exclude-identity-keys"
        )
    })?;
    if sidecar.version < 1 {
        return Err(format!(
            "{}: invalid sidecar version {}",
            sidecar_path.display(),
            sidecar.version
        ));
    }
    if sidecar.attestation_version < ATTESTATION_VERSION {
        return Err(format!(
            "{}: attestation_version {} is older than required version {ATTESTATION_VERSION}; \
             old v6 attestations cannot satisfy this gate",
            sidecar_path.display(),
            sidecar.attestation_version
        ));
    }
    if !sidecar.clean {
        return Err(format!(
            "{}: decontamination attestation is not clean",
            sidecar_path.display()
        ));
    }
    if sidecar.data_snapshot_hash != header.data_snapshot_hash {
        return Err(format!(
            "{}: data_snapshot_hash {} does not match {} ({})",
            sidecar_path.display(),
            sidecar.data_snapshot_hash,
            header_path.display(),
            header.data_snapshot_hash
        ));
    }
    if sidecar.exclusions_sha256.is_empty() || sidecar.attestation_sha256.is_empty() {
        return Err(format!(
            "{}: exclusions_sha256 and attestation_sha256 must be non-empty",
            sidecar_path.display()
        ));
    }
    if !sidecar
        .exact_short_rule
        .starts_with(EXACT_SHORT_RULE_PREFIX)
    {
        return Err(format!(
            "{}: exact_short_rule {:?} does not start with {:?}",
            sidecar_path.display(),
            sidecar.exact_short_rule,
            EXACT_SHORT_RULE_PREFIX
        ));
    }
    match &sidecar.task_holdout_content_disjoint {
        None => {
            return Err(format!(
                "{}: task_holdout_content_disjoint check is missing",
                sidecar_path.display()
            ));
        }
        Some(val) => {
            let state = val.get("state").and_then(Value::as_str).unwrap_or("");
            let passed = val.get("passed").and_then(Value::as_bool);
            if state == "ran" && passed == Some(false) {
                return Err(format!(
                    "{}: task_holdout_content_disjoint failed ({val})",
                    sidecar_path.display()
                ));
            }
            if state != "ran" && state != "not_run" {
                return Err(format!(
                    "{}: task_holdout_content_disjoint has invalid state ({val})",
                    sidecar_path.display()
                ));
            }
        }
    }
    let rel = Path::new(&sidecar.examples_file);
    if rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "{}: examples_file {:?} must be a relative path inside the shard directory",
            sidecar_path.display(),
            sidecar.examples_file
        ));
    }
    let examples_path = shard_dir.join(rel);
    let raw = std::fs::read(&examples_path).map_err(|e| {
        format!(
            "{}: bundled examples file {} unreadable ({e})",
            sidecar_path.display(),
            examples_path.display()
        )
    })?;
    let got_sha = sha256_hex(&raw);
    if got_sha != sidecar.examples_sha256 {
        return Err(format!(
            "{}: {} sha256 {} does not match pinned {}",
            sidecar_path.display(),
            examples_path.display(),
            got_sha,
            sidecar.examples_sha256
        ));
    }
    let detail = format!(
        "verified {DECONTAM_SIDECAR_NAME} (attestation v{}, exclusions {}, examples {})",
        sidecar.attestation_version,
        &sidecar.exclusions_sha256[..sidecar.exclusions_sha256.len().min(12)],
        sidecar.examples_file
    );
    Ok((examples_path, detail))
}

/// The train manifest of a shard set and whether its hash is the header's. Every refusal is a
/// reason string: the manifest-level tiers are then `NOT_RUN`, never silently clean.
fn read_manifest(
    set: &Path,
    explicit: Option<&Path>,
) -> Result<(Vec<Entry>, ManifestMeta, Value), String> {
    let header_path = set.join("header.json");
    let header: Header = read_json(&header_path)?;
    let manifest_path = match explicit {
        Some(p) => p.to_path_buf(),
        None => set
            .parent()
            .and_then(Path::parent)
            .map(|root| root.join("data").join("pool").join("train.json"))
            .ok_or_else(|| {
                format!(
                    "{}: no parent to find data/pool/train.json from",
                    set.display()
                )
            })?,
    };
    let raw_doc: Value = read_json(&manifest_path)?;
    let manifest: Manifest = serde_json::from_value(raw_doc.clone())
        .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    if manifest.data_snapshot_hash != header.data_snapshot_hash {
        return Err(format!(
            "{} records data_snapshot_hash {} but {} pins {}: not this shard set's manifest",
            manifest_path.display(),
            manifest.data_snapshot_hash,
            header_path.display(),
            header.data_snapshot_hash
        ));
    }
    if manifest.n_rows != manifest.entries.len() as u64 {
        return Err(format!(
            "{}: n_rows {} but {} entries",
            manifest_path.display(),
            manifest.n_rows,
            manifest.entries.len()
        ));
    }
    let meta = ManifestMeta {
        run_target: manifest.run_target,
        adapter_visibility: manifest.adapter_visibility,
        admitted_sources: manifest
            .admitted_sources_by_human
            .into_iter()
            .filter_map(|(k, v)| (!v.trim().is_empty()).then_some(k))
            .collect(),
    };
    let entries = manifest
        .entries
        .into_iter()
        .map(|e| Entry {
            vani_agreed: is_vani_agreed(&e.source_id)
                || e.source.as_deref().is_some_and(is_vani_agreed)
                || e.licence_id.as_deref().is_some_and(is_vani_agreed),
            exact_vani: is_exact_vani_agreed(
                std::iter::once(e.source_id.as_str())
                    .chain(e.source.as_deref())
                    .chain(e.licence_id.as_deref()),
            ),
            id: e.row_id,
            source_id: e.source_id,
            family_id: e.family_id,
            licence_id: e.licence_id,
            domain: e.domain,
            provenance: e.provenance,
        })
        .collect();
    Ok((entries, meta, raw_doc))
}

/// Synthesize a manifest JSON object from an `examples.jsonl` file so `evaluate_manifest_profile`
/// can evaluate it identically to a train manifest.
fn manifest_doc_from_examples_jsonl(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut entries = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("{}:{}: {e}", path.display(), idx + 1))?;
        let mut obj = serde_json::Map::new();
        if let Some(id) = v
            .get("row_id")
            .or_else(|| v.get("id"))
            .and_then(Value::as_str)
        {
            obj.insert("row_id".into(), Value::String(id.to_owned()));
        }
        if let Some(src) = v.get("source_id").and_then(Value::as_str) {
            obj.insert("source_id".into(), Value::String(src.to_owned()));
        }
        if let Some(lic) = v
            .get("licence_id")
            .or_else(|| v.get("licence"))
            .and_then(Value::as_str)
        {
            obj.insert("licence_id".into(), Value::String(lic.to_owned()));
        }
        entries.push(Value::Object(obj));
    }
    Ok(json!({ "entries": entries }))
}

/// Evaluate the train manifest against the selected training profile in the shared policy
/// contract. Fails closed when the profile is missing, unknown, unreadable, or violated.
fn tier_training_profile(
    manifest_doc: Option<&Value>,
    why: &str,
    cli_profile: Option<&str>,
    policy_path: Option<&Path>,
) -> Tier {
    let name = "training_profile";
    let Some(doc) = manifest_doc else {
        return Tier::not_run(name, why.to_owned());
    };
    let manifest_profile = match doc.get("training_profile").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(other) => {
            return Tier::ran(
                name,
                1,
                Vec::new(),
                format!("manifest training_profile must be a string, got {other}"),
            );
        }
    };
    let active_profile = match (cli_profile, manifest_profile) {
        (Some(cli), Some(man)) if cli != man => {
            return Tier::ran(
                name,
                1,
                Vec::new(),
                format!("CLI --profile {cli:?} disagrees with manifest training_profile {man:?}"),
            );
        }
        (Some(cli), _) => cli,
        (None, Some(man)) => man,
        (None, None) => {
            return Tier::ran(
                name,
                1,
                Vec::new(),
                "no training profile specified (--profile or manifest training_profile); failing closed"
                    .into(),
            );
        }
    };
    let path = policy_path.unwrap_or_else(|| Path::new(DEFAULT_POLICY_REL_PATH));
    let contract = match PolicyContract::load(path) {
        Ok(c) => c,
        Err(e) => {
            return Tier::not_run(
                name,
                format!("cannot load training policy {}: {e}", path.display()),
            );
        }
    };
    match evaluate_manifest_profile(&contract, active_profile, doc, None) {
        Ok(findings) if findings.is_clean() => Tier::ran(name, 0, Vec::new(), findings.describe()),
        Ok(findings) => Tier::ran(
            name,
            findings.total_violations(),
            findings.sample_ids(),
            findings.describe(),
        ),
        Err(e) => Tier::ran(name, 1, Vec::new(), e.to_string()),
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if len > MAX_MANIFEST_BYTES {
        return Err(format!(
            "{}: {len} bytes; the bound is {MAX_MANIFEST_BYTES}",
            path.display()
        ));
    }
    serde_json::from_reader(BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))
}

/// `qd_data.mixture.clinc_keys`'s digest: blake2b with an 8-byte output of the stripped
/// utterance, as lowercase hex.
pub fn clinc_digest(utterance: &str) -> Result<String, String> {
    let hasher = Keyed::new(&[], 8)?;
    Ok(hasher
        .digest(utterance.trim().as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// The digest segment of a CLINC row id, `clinc:<family>:<digest>:<index>`.
fn clinc_row_digest(row_id: &str) -> Option<&str> {
    let mut parts = row_id.split(':');
    (parts.next()? == "clinc").then_some(())?;
    let _family = parts.next()?;
    let digest = parts.next()?;
    (digest.len() == 16).then_some(digest)
}

/// Rows of a forbidden family among `entries`.
fn tier_forbidden_family(entries: Option<&[Entry]>, why: &str, forbid: &[String]) -> Tier {
    let name = "forbidden_family";
    let Some(entries) = entries else {
        return Tier::not_run(name, why.to_owned());
    };
    let hit: Vec<&Entry> = entries
        .iter()
        .filter(|e| forbid.contains(&e.family_id))
        .collect();
    Tier::ran(
        name,
        hit.len() as u64,
        hit.iter().map(|e| e.id.clone()).collect(),
        format!(
            "{} of {} train rows are in {forbid:?} (v6 trains on none of them)",
            hit.len(),
            entries.len()
        ),
    )
}

/// CLINC rows whose utterance digest is a target's.
fn tier_clinc_digest(
    entries: Option<&[Entry]>,
    why: &str,
    targets: &[TargetSet],
) -> Result<Tier, String> {
    let name = "clinc_digest";
    let Some(entries) = entries else {
        return Ok(Tier::not_run(name, why.to_owned()));
    };
    let mut by_digest: HashSet<String> = HashSet::new();
    for (_, rows) in targets {
        for (_, text) in rows {
            by_digest.insert(clinc_digest(text)?);
        }
    }
    let clinc: Vec<&Entry> = entries
        .iter()
        .filter(|e| e.source_id == CLINC_SOURCE)
        .collect();
    let hit: Vec<&Entry> = clinc
        .iter()
        .copied()
        .filter(|e| clinc_row_digest(&e.id).is_some_and(|d| by_digest.contains(d)))
        .collect();
    Ok(Tier::ran(
        name,
        hit.len() as u64,
        hit.iter().map(|e| e.id.clone()).collect(),
        format!(
            "{} of {} CLINC train rows are a target utterance (digest match, any length)",
            hit.len(),
            clinc.len()
        ),
    ))
}

/// Target sets with at least one row of n or more tokens: the n-gram tier's.
fn ngram_targets(targets: &[TargetSet], n: usize) -> Vec<TargetSet> {
    targets
        .iter()
        .filter(|(_, rows)| rows.iter().any(|(_, t)| token_count(t) >= n))
        .cloned()
        .collect()
}

fn tier_ngram(
    examples: Option<&[pool::ExampleText]>,
    why: &str,
    targets: &[TargetSet],
    inputs: &Inputs,
) -> Tier {
    let name = "ngram";
    let Some(examples) = examples else {
        return Tier::not_run(name, why.to_owned());
    };
    let usable = ngram_targets(targets, inputs.n as usize);
    if usable.is_empty() {
        return Tier::ran(
            name,
            0,
            Vec::new(),
            format!(
                "0 targets have {} or more tokens; all targets are scanned by exact_short",
                inputs.n
            ),
        );
    }
    let candidates: Vec<Candidate> = examples
        .iter()
        .map(|e| Candidate {
            id: e.id.clone(),
            source_id: "qd-train-data",
            family_id: e.family_id.clone(),
            stratum: String::new(),
            group_key: e.id.clone(),
            licence: String::new(),
            context: e.text.clone(),
            question: String::new(),
            slot_name: String::new(),
            options: Vec::new(),
            gold: Gold::Noul,
            label_basis: "",
            split: "train",
        })
        .collect();
    let tool = json!({"tool": "qd-train-data"});
    let scanned = match pool::scan(
        inputs.n,
        inputs.threshold,
        &tool,
        "train-examples",
        &candidates,
        &usable,
        inputs.threads,
    ) {
        Ok(s) => s,
        Err(reason) => return Tier::not_run(name, reason),
    };
    let kept: HashSet<&str> = scanned.clean.iter().map(|c| c.id.as_str()).collect();
    let hit: Vec<String> = candidates
        .iter()
        .filter(|c| !kept.contains(c.id.as_str()))
        .map(|c| c.id.clone())
        .collect();
    let control = scanned.report["positive_control"].clone();
    Tier::ran(
        name,
        hit.len() as u64,
        hit.clone(),
        format!(
            "{} of {} train rows contain a target at word {}-gram containment >= {}; by target {}; \
             positive control {control}",
            hit.len(),
            candidates.len(),
            inputs.n,
            inputs.threshold,
            scanned.report["excluded_by_target"]
        ),
    )
}

/// What the `cloud-train-rows` exception reads besides the rows: the export manifest the run
/// states (`--manifest`) and the pool pin it must carry. Absent for every other target.
struct Exception {
    manifest: Result<Value, String>,
    pool_pin: &'static str,
}

/// The export manifest of a `cloud-train-rows` run, read from `--manifest` as JSON. The train
/// and manifest paths are first held to the training-input rule (no held-out path segment): the
/// exception admits train rows only, and a path that says otherwise is refused. Any failure is an
/// `Err`, which the tier reports as a refusal, never as a pass.
fn read_exception(inputs: &Inputs) -> Exception {
    let manifest = (|| {
        refuse_training_input(&inputs.train, "--train")?;
        let path = inputs
            .manifest
            .as_deref()
            .ok_or("a cloud-train-rows run needs its export manifest (--manifest FILE)")?;
        refuse_training_input(path, "--manifest")?;
        read_json::<Value>(path)
    })();
    Exception {
        manifest,
        pool_pin: J5_AGREED_ROWS_SHA256,
    }
}

/// Ruling 12 (owner, 2026-10-20): real Vani rows never leave the Mac. Rows of the `vani-agreed`
/// source in a pool whose run is not stated to train on the Mac are a hit. The run's target is
/// the command line's (`--run-target`) and the manifest's own `run_target`; either saying `cloud`
/// is a cloud run, and an unstated target is read as not-Mac. Rows that cannot be read make the
/// tier `NOT_RUN`, never clean.
///
/// The one exception is `--run-target cloud-train-rows:<id>` ([`check_cloud_train_rows`]): it is
/// judged on the rows' exact sources, their families and the export manifest, and every failure of
/// that judgment is a hit (at least one), so a refused exception can never read as a pass.
fn tier_mac_only(
    entries: Option<&[Entry]>,
    why: &str,
    flag: Option<RunTarget>,
    manifest: Option<&str>,
    exception: Option<&Exception>,
) -> Tier {
    let name = "mac_only";
    let Some(entries) = entries else {
        return Tier::not_run(name, why.to_owned());
    };
    let declared = match manifest.map(RunTarget::parse).transpose() {
        Ok(t) => t,
        Err(e) => return Tier::not_run(name, format!("the train manifest's run_target: {e}")),
    };
    let hit: Vec<&Entry> = entries.iter().filter(|e| e.vani_agreed).collect();
    let refused = |detail: String| {
        Tier::ran(
            name,
            hit.len().max(1) as u64,
            hit.iter().map(|e| e.id.clone()).collect(),
            detail,
        )
    };
    let target = match merge_targets(flag, declared) {
        Ok(t) => t,
        Err(detail) => return refused(detail),
    };
    if let Some(RunTarget::CloudTrainRows { exception: id }) = &target {
        let Some(ex) = exception else {
            return refused("a cloud-train-rows run was not given its export manifest".into());
        };
        let manifest = match &ex.manifest {
            Ok(m) => m,
            Err(e) => return refused(format!("the export manifest: {e}")),
        };
        let rows: Vec<VaniRow> = hit
            .iter()
            .map(|e| VaniRow {
                id: e.id.clone(),
                exact_source: e.exact_vani,
                family_id: e.family_id.clone(),
            })
            .collect();
        return match check_cloud_train_rows(
            id,
            &rows,
            Some(manifest),
            ex.pool_pin,
            STOPPED_EXCEPTIONS,
        ) {
            Ok(detail) => Tier::ran(name, 0, Vec::new(), detail),
            Err(detail) => refused(detail),
        };
    }
    match check_run_target(hit.len() as u64, target) {
        Ok(detail) => Tier::ran(name, 0, Vec::new(), detail),
        Err(detail) => Tier::ran(
            name,
            hit.len() as u64,
            hit.iter().map(|e| e.id.clone()).collect(),
            detail,
        ),
    }
}

/// What the exact tier left as a residual: rows in which a short target is one line inside a
/// longer text (not a hit under the owner's whole-text rule, 2026-10-19), and how many distinct
/// short targets those rows hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Embedded {
    pub rows: u64,
    pub targets: u64,
}

/// The unified code-aware short-target tier over the train rows. One matcher with `qd-prep`:
/// [`qd_prep::exact_short::ShortTargets`]. Both whole-text matches AND embedded line/code-kgram
/// matches (e.g. `a != b` or `x <= y` inside a longer file) are hard gate failures.
fn tier_exact_short(
    examples: Option<&[pool::ExampleText]>,
    why: &str,
    targets: &[TargetSet],
    n: usize,
    threshold: f64,
) -> (Tier, Embedded) {
    let name = "exact_short";
    let Some(examples) = examples else {
        return (Tier::not_run(name, why.to_owned()), Embedded::default());
    };
    let flat: Vec<&str> = targets
        .iter()
        .flat_map(|(_, rows)| rows.iter().map(|(_, text)| text.as_str()))
        .collect();
    let short = ShortTargets::build(flat.iter().copied().enumerate(), n);
    if short.is_empty() {
        return (
            Tier::ran(
                name,
                0,
                Vec::new(),
                format!("no target is shorter than {n} tokens"),
            ),
            Embedded::default(),
        );
    }
    // Positive control: each (bounded) distinct short target planted BOTH directly AND embedded
    // inside a multi-line wrapper must be matched (covering both prose and short operator-only
    // code patches).
    let keys: Vec<&str> = short.iter().map(|(k, _)| k).collect();
    let planted: Vec<&str> = if keys.len() <= EXACT_CONTROL_MAX {
        keys
    } else {
        (0..EXACT_CONTROL_MAX)
            .map(|k| keys[k * keys.len() / EXACT_CONTROL_MAX])
            .collect()
    };
    let missed: Vec<&&str> = planted
        .iter()
        .filter(|k| {
            let wrapped = format!("fn wrapper() {{\n{}\n}}", k);
            short.whole(k).is_none() || short.match_rows(&wrapped, threshold).is_empty()
        })
        .take(SAMPLE_IDS)
        .collect();
    if !missed.is_empty() {
        return (
            Tier::not_run(
                name,
                format!(
                    "positive control: planted short targets were not matched, first {missed:?}"
                ),
            ),
            Embedded::default(),
        );
    }
    let mut hit_ids = Vec::new();
    let mut embedded = Embedded::default();
    let mut embedded_targets: BTreeSet<&str> = BTreeSet::new();
    for e in examples {
        if short.whole(&e.text).is_some() {
            hit_ids.push(e.id.clone());
            continue;
        }
        let matched = short.match_rows(&e.text, threshold);
        if !matched.is_empty() {
            hit_ids.push(e.id.clone());
            embedded.rows += 1;
            embedded_targets.extend(short.embedded(&e.text));
        }
    }
    embedded.targets = embedded_targets.len() as u64;
    (
        Tier::ran(
            name,
            hit_ids.len() as u64,
            hit_ids.clone(),
            format!(
                "{} of {} train rows match a short target (whole or embedded code/line match; \
                 {} embedded rows across {} distinct targets); positive control planted {} of {} \
                 distinct short targets",
                hit_ids.len(),
                examples.len(),
                embedded.rows,
                embedded.targets,
                planted.len(),
                short.distinct(),
            ),
        ),
        embedded,
    )
}

/// The secret and PII screening tier over `examples.jsonl` (`--examples`). Runs a planted-positive
/// self-check before scanning every train row with [`qd_prep::code_screen::screen_code`]; fails
/// closed (`NOT_RUN`) if text is absent or the planted-positive control fails.
fn tier_secret_pii_screen(examples: Option<&[pool::ExampleText]>, why: &str) -> Tier {
    tier_secret_pii_screen_with(examples, why, screen_code)
}

fn tier_secret_pii_screen_with<F>(
    examples: Option<&[pool::ExampleText]>,
    why: &str,
    screen: F,
) -> Tier
where
    F: Fn(&str) -> Option<CodeRefusal>,
{
    let name = "secret_pii_screen";
    let Some(examples) = examples else {
        return Tier::not_run(name, why.to_owned());
    };
    let secret_probe = format!("token = \"{}{}\"", "ghp_", "0123456789abcdef");
    let email_probe = "contact alice@example.com";
    let phone_probe = "support (415) 555-1234";
    if !matches!(screen(&secret_probe), Some(CodeRefusal::SecretLike(_)))
        || !matches!(screen(email_probe), Some(CodeRefusal::PiiEmail))
        || !matches!(screen(phone_probe), Some(CodeRefusal::PiiPhone))
    {
        return Tier::not_run(
            name,
            "positive control: planted secret/PII probe was not matched by code_screen",
        );
    }
    let mut hit_ids = Vec::new();
    let (mut secret_hits, mut email_hits, mut phone_hits) = (0u64, 0u64, 0u64);
    for e in examples {
        if let Some(refusal) = screen(&e.text) {
            match refusal {
                CodeRefusal::SecretLike(_) => secret_hits += 1,
                CodeRefusal::PiiEmail => email_hits += 1,
                CodeRefusal::PiiPhone => phone_hits += 1,
            }
            hit_ids.push(e.id.clone());
        }
    }
    Tier::ran(
        name,
        hit_ids.len() as u64,
        hit_ids.clone(),
        format!(
            "{} of {} train rows matched the secret/PII screen (secret_like={}, pii_email={}, \
             pii_phone={}); positive control passed",
            hit_ids.len(),
            examples.len(),
            secret_hits,
            email_hits,
            phone_hits
        ),
    )
}

/// Fail-closed domain and provenance gate mirroring `qd_data.sources` and `pool_policy`:
/// - Missing or empty `domain` or `provenance` metadata on any entry makes the tier `NOT_RUN`
///   (never silently cleared).
/// - Unknown or disallowed `domain` / `provenance`, or `synthetic-by-rule` without an explicit
///   `admitted_sources_by_human` opt-in for that source, fails the tier with offending row ids.
fn tier_domain_provenance(
    entries: Option<&[Entry]>,
    why: &str,
    admitted_sources: &BTreeSet<String>,
) -> Tier {
    let name = "domain_provenance";
    let Some(entries) = entries else {
        return Tier::not_run(name, why.to_owned());
    };
    let mut missing = Vec::new();
    let mut hit_ids = Vec::new();
    let (mut bad_domain, mut bad_prov, mut bad_synth) = (0u64, 0u64, 0u64);
    for e in entries {
        let domain = e.domain.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let prov = e
            .provenance
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let (Some(d), Some(p)) = (domain, prov) else {
            missing.push(e.id.clone());
            continue;
        };
        let opted_in = admitted_sources.contains(&e.source_id);
        let mut row_failed = false;
        if !is_known_domain(d) || (is_disallowed_domain(d) && !opted_in) {
            bad_domain += 1;
            row_failed = true;
        }
        if !is_known_provenance(p) || (is_disallowed_provenance(p) && !opted_in) {
            bad_prov += 1;
            row_failed = true;
        }
        if e.licence_id
            .as_deref()
            .is_some_and(is_synthetic_by_rule_licence)
            && !opted_in
        {
            bad_synth += 1;
            row_failed = true;
        }
        if row_failed {
            hit_ids.push(e.id.clone());
        }
    }
    if !hit_ids.is_empty() {
        return Tier::ran(
            name,
            hit_ids.len() as u64,
            hit_ids,
            format!(
                "{} of {} train rows failed domain/provenance gates (disallowed_domain={bad_domain}, \
                 disallowed_provenance={bad_prov}, synthetic_without_opt_in={bad_synth}, \
                 missing_metadata={})",
                bad_domain.max(bad_prov).max(bad_synth),
                entries.len(),
                missing.len()
            ),
        );
    }
    if !missing.is_empty() {
        let sample: Vec<&str> = missing
            .iter()
            .take(SAMPLE_IDS)
            .map(String::as_str)
            .collect();
        return Tier::not_run(
            name,
            format!(
                "{} of {} train manifest entries lack domain or provenance metadata (first {:?}); \
                 refusing to clear unlabelled provenance",
                missing.len(),
                entries.len(),
                sample
            ),
        );
    }
    Tier::ran(
        name,
        0,
        Vec::new(),
        format!(
            "all {} train rows passed domain and provenance gates",
            entries.len()
        ),
    )
}

/// Fail-closed adapter-visibility gate mirroring `pool_policy::check_visibility`:
/// an absent `adapter_visibility` field reads as `public`; an unrecognised value or an entry
/// missing `licence_id` makes the tier `NOT_RUN`.
fn tier_adapter_visibility(
    entries: Option<&[Entry]>,
    why: &str,
    visibility_raw: Option<&Value>,
) -> Tier {
    let name = "adapter_visibility";
    let Some(entries) = entries else {
        return Tier::not_run(name, why.to_owned());
    };
    let visibility = match parse_visibility(visibility_raw) {
        Ok(v) => v,
        Err(e) => return Tier::not_run(name, format!("adapter_visibility: {e}")),
    };
    let mut missing_licence = Vec::new();
    let mut restricted_ids = Vec::new();
    for e in entries {
        let Some(lic) = e
            .licence_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            missing_licence.push(e.id.clone());
            continue;
        };
        if visibility == Visibility::Public && (is_private_only_licence(lic) || e.vani_agreed) {
            restricted_ids.push(e.id.clone());
        }
    }
    if !restricted_ids.is_empty() {
        return Tier::ran(
            name,
            restricted_ids.len() as u64,
            restricted_ids.clone(),
            format!(
                "adapter_visibility is public (or absent, which reads as public), and {} of {} \
                 train rows carry a private-only licence or vani-agreed source",
                restricted_ids.len(),
                entries.len()
            ),
        );
    }
    if !missing_licence.is_empty() {
        let sample: Vec<&str> = missing_licence
            .iter()
            .take(SAMPLE_IDS)
            .map(String::as_str)
            .collect();
        return Tier::not_run(
            name,
            format!(
                "{} of {} train manifest entries lack licence_id (first {:?}); refusing to clear \
                 adapter_visibility without per-row licences",
                missing_licence.len(),
                entries.len(),
                sample
            ),
        );
    }
    Tier::ran(
        name,
        0,
        Vec::new(),
        format!(
            "adapter_visibility is {} and all {} train rows are admissible",
            match visibility {
                Visibility::Public => "public",
                Visibility::Private => "private",
            },
            entries.len()
        ),
    )
}

/// Run every tier and combine them. Inputs that cannot be read make every tier that needs them
/// `NOT_RUN` with the reason; a target set that cannot be read makes the target tiers (and the
/// overall verdict unless a ran tier failed) `NOT_RUN`.
pub fn check(inputs: &Inputs) -> Verdict {
    let n = inputs.n as usize;
    let mut target_sha256 = BTreeMap::new();
    let mut suite_coverage = BTreeMap::new();
    let mut targets: Vec<TargetSet> = Vec::new();
    let mut manifest_tier: Option<Tier> = None;
    let mut target_why: Option<String> = None;

    if let Some(manifest_path) = &inputs.target_manifest {
        match load_manifest_targets(manifest_path, inputs.target_dir.as_deref(), &inputs.targets) {
            Ok((loaded, shas, suites, detail)) => {
                targets = loaded;
                target_sha256 = shas;
                suite_coverage = suites;
                manifest_tier = Some(Tier::ran("target_manifest", 0, Vec::new(), detail));
            }
            Err(reason) => {
                manifest_tier = Some(Tier::not_run("target_manifest", reason.clone()));
                target_why = Some(reason);
            }
        }
    } else {
        for (name, path) in &inputs.targets {
            match pool::read_target_file(name, path) {
                Ok((set, lines)) => {
                    target_sha256.insert(name.clone(), lines.sha256.clone());
                    targets.push(set);
                }
                Err(reason) => {
                    return not_run_verdict(format!("cannot read target set {name}: {reason}"));
                }
            }
        }
        if targets.is_empty() {
            return not_run_verdict(
                "no target set given: a check against nothing is not a check".into(),
            );
        }
    }
    let is_dir = inputs.train.is_dir();
    let mut entries: Option<Vec<Entry>> = None;
    let mut entries_why = String::new();
    let mut manifest_meta = ManifestMeta::default();
    let mut manifest_doc: Option<Value> = None;
    let mut examples: Option<Vec<pool::ExampleText>> = None;
    let mut text_why = String::new();
    let mut sidecar_tier: Option<Tier> = None;
    let mut auto_examples: Option<PathBuf> = None;
    if is_dir {
        match verify_shard_sidecar(&inputs.train) {
            Ok((bundled_examples, detail)) => {
                auto_examples = Some(bundled_examples);
                sidecar_tier = Some(Tier::ran("decontam_sidecar", 0, Vec::new(), detail));
            }
            Err(reason) => {
                sidecar_tier = Some(Tier::ran("decontam_sidecar", 1, Vec::new(), reason.clone()));
                if inputs.examples.is_none() {
                    text_why = reason;
                }
            }
        }
    }
    let examples_path: Option<&Path> = if is_dir {
        inputs.examples.as_deref().or(auto_examples.as_deref())
    } else {
        Some(inputs.train.as_path())
    };
    match examples_path {
        Some(path) => match pool::read_example_texts(path) {
            Ok((rows, _)) => examples = Some(rows),
            Err(reason) => text_why = format!("cannot read the examples: {reason}"),
        },
        None => {
            if text_why.is_empty() {
                text_why =
                    "shard set has no bundled examples.jsonl and --examples was not passed".into();
            }
        }
    }
    if is_dir {
        match read_manifest(&inputs.train, inputs.manifest.as_deref()) {
            Ok((e, meta, doc)) => {
                entries = Some(e);
                manifest_meta = meta;
                manifest_doc = Some(doc);
            }
            Err(reason) => entries_why = format!("cannot read the train manifest: {reason}"),
        }
    } else if let Some(rows) = &examples {
        entries = Some(
            rows.iter()
                .map(|r| Entry {
                    vani_agreed: is_vani_agreed(&r.source_id),
                    exact_vani: is_exact_vani_agreed([r.source_id.as_str()]),
                    id: r.id.clone(),
                    source_id: r.source_id.clone(),
                    family_id: r.family_id.clone(),
                    licence_id: None,
                    domain: None,
                    provenance: None,
                })
                .collect(),
        );
        if inputs.manifest.is_some()
            && !matches!(inputs.run_target, Some(RunTarget::CloudTrainRows { .. }))
        {
            if let Some(mpath) = inputs.manifest.as_deref() {
                match read_json::<Value>(mpath) {
                    Ok(doc) => manifest_doc = Some(doc),
                    Err(reason) => {
                        entries_why = format!("cannot read the train manifest: {reason}")
                    }
                }
            }
        } else if inputs.profile.is_some() || inputs.policy_path.is_some() {
            match manifest_doc_from_examples_jsonl(&inputs.train) {
                Ok(doc) => manifest_doc = Some(doc),
                Err(reason) => entries_why = reason,
            }
        }
    } else {
        entries_why = text_why.clone();
    }

    let mut tiers = Vec::new();
    if let Some(mt) = manifest_tier {
        tiers.push(mt);
    }
    if let Some(st) = sidecar_tier {
        tiers.push(st);
    }
    tiers.push(tier_forbidden_family(
        entries.as_deref(),
        &entries_why,
        &inputs.forbid_families,
    ));
    let embedded = if let Some(why) = &target_why {
        tiers.push(Tier::not_run("clinc_digest", why.clone()));
        tiers.push(Tier::not_run("ngram", why.clone()));
        tiers.push(Tier::not_run("exact_short", why.clone()));
        Embedded::default()
    } else {
        tiers.push(
            tier_clinc_digest(entries.as_deref(), &entries_why, &targets)
                .unwrap_or_else(|reason| Tier::not_run("clinc_digest", reason)),
        );
        tiers.push(tier_ngram(examples.as_deref(), &text_why, &targets, inputs));
        let (exact_tier, embedded) = tier_exact_short(
            examples.as_deref(),
            &text_why,
            &targets,
            n,
            inputs.threshold,
        );
        tiers.push(exact_tier);
        embedded
    };
    let exception = matches!(inputs.run_target, Some(RunTarget::CloudTrainRows { .. }))
        .then(|| read_exception(inputs));
    // Under the exception the target the manifest declares is the export manifest's, not a train
    // manifest's: the export manifest is no shard set's manifest and has no snapshot hash.
    if let Some(Ok(m)) = exception.as_ref().map(|e| &e.manifest) {
        manifest_meta.run_target = m
            .get("run_target")
            .and_then(Value::as_str)
            .map(str::to_owned);
    }
    tiers.push(tier_mac_only(
        entries.as_deref(),
        &entries_why,
        inputs.run_target.clone(),
        manifest_meta.run_target.as_deref(),
        exception.as_ref(),
    ));
    tiers.push(tier_secret_pii_screen(examples.as_deref(), &text_why));
    if is_dir {
        tiers.push(tier_domain_provenance(
            entries.as_deref(),
            &entries_why,
            &manifest_meta.admitted_sources,
        ));
        tiers.push(tier_adapter_visibility(
            entries.as_deref(),
            &entries_why,
            manifest_meta.adapter_visibility.as_ref(),
        ));
    }
    let manifest_has_profile = manifest_doc
        .as_ref()
        .and_then(|d| d.get("training_profile"))
        .is_some_and(|v| !v.is_null());
    if inputs.profile.is_some() || inputs.policy_path.is_some() || manifest_has_profile {
        tiers.push(tier_training_profile(
            manifest_doc.as_ref(),
            &entries_why,
            inputs.profile.as_deref(),
            inputs.policy_path.as_deref(),
        ));
    }

    let ngram_ran = tiers
        .iter()
        .find(|t| t.name == "ngram")
        .is_some_and(|t| t.state.did_run());
    let exact_ran = tiers
        .iter()
        .find(|t| t.name == "exact_short")
        .is_some_and(|t| t.state.did_run());
    let mut coverage = Coverage {
        target_sets: targets.len(),
        short_embedded_rows: embedded.rows,
        short_embedded_targets: embedded.targets,
        ..Coverage::default()
    };
    for (_, rows) in &targets {
        for (_, text) in rows {
            coverage.targets += 1;
            match code_tokens(text).len() {
                0 => coverage.no_words += 1,
                w if w < n => coverage.short += 1,
                _ => coverage.ngram_scannable += 1,
            }
        }
    }
    coverage.unscanned = coverage.no_words
        + if exact_ran { 0 } else { coverage.short }
        + if ngram_ran {
            0
        } else {
            coverage.ngram_scannable
        };

    let parts: Vec<(&str, TriState)> = tiers.iter().map(|t| (t.name, t.state.clone())).collect();
    let mut overall = aggregate("qd-train-data", &parts);
    // Fail closed if any text containment tier is NOT_RUN (missing examples or failed control):
    // never PASS. It is NotRun (exit 3), not FAILED, by this repo's tri-state rule (Makefile, "The
    // three outcomes"): the scan could not run, which is not the same as a scan that found a hit.
    // FAILED from any tier still outranks it.
    if !matches!(overall, TriState::Ran { passed: false, .. }) && (!ngram_ran || !exact_ran) {
        overall = TriState::not_run(format!(
            "text containment tier did not run (ngram_ran={ngram_ran}, exact_short_ran={exact_ran}): {text_why}"
        ));
    }
    if overall.is_pass() && coverage.unscanned > 0 {
        overall = TriState::not_run(format!(
            "every tier ran clean, but {} of {} targets could not be scanned by any of them",
            coverage.unscanned, coverage.targets
        ));
    }
    Verdict {
        tiers,
        coverage,
        overall,
        target_sha256,
        suite_coverage,
    }
}

fn not_run_verdict(reason: String) -> Verdict {
    Verdict {
        tiers: Vec::new(),
        coverage: Coverage::default(),
        overall: TriState::not_run(reason),
        target_sha256: BTreeMap::new(),
        suite_coverage: BTreeMap::new(),
    }
}

/// Parse `NAME=FILE`.
pub fn parse_target(spec: &str) -> Result<(String, PathBuf), String> {
    match spec.split_once('=') {
        Some((name, file)) if !name.is_empty() && !file.is_empty() => {
            Ok((name.to_owned(), PathBuf::from(file)))
        }
        _ => Err(format!("--target {spec:?}: expected NAME=FILE")),
    }
}

/// Counts per tier for the printed report, in tier order.
pub fn summary_lines(v: &Verdict) -> Vec<String> {
    let mut out = Vec::new();
    for t in &v.tiers {
        let line = match &t.state {
            TriState::Ran { passed, detail, .. } => format!(
                "tier {}: {} hits={} {}{}",
                t.name,
                if *passed { "PASS" } else { "FAILED" },
                t.hits,
                if t.sample_ids.is_empty() {
                    String::new()
                } else {
                    format!("sample={:?} ", t.sample_ids)
                },
                detail
            ),
            TriState::NotRun { reason } => format!("tier {}: NOT_RUN {reason}", t.name),
        };
        out.push(line);
    }
    let c = &v.coverage;
    out.push(format!(
        "coverage: {} targets in {} sets; {} scannable by n-gram, {} shorter than n (exact tier \
         only), {} with no words; {} could not be scanned by any tier that ran",
        c.targets, c.target_sets, c.ngram_scannable, c.short, c.no_words, c.unscanned
    ));
    out.push(format!(
        "embedded short-target hits: {} train rows ({} distinct short targets) matched inside \
         a longer text (enforced as exact_short failures)",
        c.short_embedded_rows, c.short_embedded_targets
    ));
    if !v.suite_coverage.is_empty() {
        out.push(format!("suite coverage: {:?}", v.suite_coverage));
    }
    if let TriState::NotRun { reason } = &v.overall {
        out.push(format!("not run: {reason}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("qd-train-data-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    const LONG: &str =
        "the quick brown fox jumps over the lazy dog and then runs far away into the forest";
    const OTHER: &str = "a completely different sentence about compilers parsers and type checkers that \
                         shares nothing with the other one at all here today";

    fn write_targets(dir: &Path) -> PathBuf {
        let path = dir.join("targets.jsonl");
        let rows = [
            json!({"id": "t-long", "text": LONG}),
            json!({"id": "t-short", "text": "Set a Timer for ten minutes"}),
            json!({"id": "t-other", "text": OTHER}),
        ];
        let body: Vec<String> = rows.iter().map(Value::to_string).collect();
        fs::write(&path, body.join("\n") + "\n").expect("targets");
        path
    }

    fn write_examples(dir: &Path, rows: &[(&str, &str, &str, &str)]) -> PathBuf {
        write_examples_with(dir, rows, &["A", "B"])
    }

    /// Examples whose text is exactly `context` (no option lines): the stripped export's shape.
    fn write_bare_examples(dir: &Path, rows: &[(&str, &str, &str, &str)]) -> PathBuf {
        write_examples_with(dir, rows, &[])
    }

    fn write_examples_with(
        dir: &Path,
        rows: &[(&str, &str, &str, &str)],
        options: &[&str],
    ) -> PathBuf {
        let path = dir.join("examples.jsonl");
        let body: Vec<String> = rows
            .iter()
            .map(|(id, source, family, context)| {
                json!({"id": id, "source_id": source, "family_id": family,
                       "context": context, "options": options})
                .to_string()
            })
            .collect();
        fs::write(&path, body.join("\n") + "\n").expect("examples");
        path
    }

    fn inputs(train: PathBuf, targets: PathBuf) -> Inputs {
        Inputs {
            train,
            examples: None,
            manifest: None,
            target_manifest: None,
            target_dir: None,
            targets: vec![("bench".into(), targets)],
            forbid_families: FORBIDDEN_FAMILIES.iter().map(|s| (*s).to_owned()).collect(),
            n: DEFAULT_N,
            threshold: DEFAULT_THRESHOLD,
            threads: 2,
            run_target: None,
            profile: None,
            policy_path: None,
        }
    }

    fn tier<'a>(v: &'a Verdict, name: &str) -> &'a Tier {
        v.tiers
            .iter()
            .find(|t| t.name == name)
            .expect("tier present")
    }

    #[test]
    fn a_clean_examples_file_passes_only_when_every_tier_ran() {
        let dir = tmp("clean");
        let ex = write_examples(
            &dir,
            &[(
                "r1",
                "x/y",
                "fam.a",
                "nothing like any benchmark item in here at all",
            )],
        );
        let v = check(&inputs(ex, write_targets(&dir)));
        assert!(v.overall.is_pass(), "{:?}", v.overall);
        assert_eq!(v.exit_code(), 0);
        assert_eq!(v.coverage.unscanned, 0);
        assert_eq!(v.coverage.short, 1);
    }

    #[test]
    fn a_copied_long_target_fails_and_names_the_row() {
        let dir = tmp("long");
        let ex = write_examples(
            &dir,
            &[
                (
                    "r1",
                    "x/y",
                    "fam.a",
                    "unrelated words only here for the first row of the file",
                ),
                ("r2", "x/y", "fam.a", LONG),
            ],
        );
        let v = check(&inputs(ex, write_targets(&dir)));
        assert_eq!(v.exit_code(), EXIT_FAILED);
        assert_eq!(tier(&v, "ngram").sample_ids, vec!["r2".to_owned()]);
        assert_eq!(tier(&v, "ngram").hits, 1);
    }

    /// Both the unified containment scan (`ngram` via `pool::scan`) and `exact_short` catch a
    /// short target matching a row's whole stripped text.
    #[test]
    fn a_row_whose_whole_stripped_text_is_a_short_target_is_caught_by_the_exact_tier() {
        let dir = tmp("short");
        let ex = write_bare_examples(
            &dir,
            &[("r1", "x/y", "fam.a", "Set a timer for TEN minutes!")],
        );
        let v = check(&inputs(ex, write_targets(&dir)));
        assert_eq!(v.exit_code(), EXIT_FAILED);
        assert_eq!(
            tier(&v, "ngram").hits,
            1,
            "the unified pool::scan also catches short targets"
        );
        assert_eq!(tier(&v, "exact_short").sample_ids, vec!["r1".to_owned()]);
        assert_eq!(tier(&v, "exact_short").hits, 1);
        assert_eq!(v.coverage.short_embedded_rows, 0);
    }

    /// Embedded short-target hits (both prose lines and short operator-only code patches) are now
    /// hard gate failures under the unified code-aware gate.
    #[test]
    fn a_short_target_inside_a_longer_text_fails_closed_as_an_exact_short_hit() {
        let dir = tmp("embedded");
        let ex = write_bare_examples(
            &dir,
            &[
                (
                    "r1",
                    "x/y",
                    "fam.a",
                    "which intent is this\n\nSet a timer for TEN minutes!",
                ),
                (
                    "r2",
                    "x/y",
                    "fam.a",
                    "no short target is anywhere in this row",
                ),
            ],
        );
        let v = check(&inputs(ex, write_targets(&dir)));
        assert_eq!(
            tier(&v, "exact_short").hits,
            1,
            "{:?}",
            tier(&v, "exact_short").state
        );
        assert_eq!(tier(&v, "exact_short").sample_ids, vec!["r1".to_owned()]);
        assert_eq!(v.exit_code(), EXIT_FAILED, "{:?}", v.overall);
        assert_eq!(v.coverage.short_embedded_rows, 1);
        assert_eq!(v.coverage.short_embedded_targets, 1);
        let json = v.to_json();
        assert_eq!(json["coverage"]["short_embedded_rows"], 1);
        assert!(
            summary_lines(&v)
                .iter()
                .any(|l| l.contains("embedded short-target hits: 1 train rows"))
        );
    }

    #[test]
    fn a_shard_set_without_sidecar_or_text_fails_closed() {
        let dir = tmp("shards");
        let set = dir.join("shards").join("train");
        fs::create_dir_all(&set).expect("set");
        fs::write(set.join("header.json"), r#"{"data_snapshot_hash": "abc"}"#).expect("header");
        let pool_dir = dir.join("data").join("pool");
        fs::create_dir_all(&pool_dir).expect("pool");
        fs::write(
            pool_dir.join("train.json"),
            json!({"data_snapshot_hash": "abc", "n_rows": 1, "entries": [
                {"row_id": "pool:1", "source_id": "x/y", "family_id": "fam.a"}]})
            .to_string(),
        )
        .expect("manifest");
        let v = check(&inputs(set, write_targets(&dir)));
        assert!(!v.overall.is_pass());
        assert_eq!(v.exit_code(), EXIT_FAILED, "{:?}", v.overall);
        assert!(!tier(&v, "decontam_sidecar").state.is_pass());
        assert!(!tier(&v, "ngram").state.did_run());
        assert!(v.coverage.unscanned > 0);
    }

    #[test]
    fn a_shard_set_manifest_with_benchmark_rows_fails_without_any_text() {
        let dir = tmp("v5r");
        let set = dir.join("shards").join("train");
        fs::create_dir_all(&set).expect("set");
        fs::write(set.join("header.json"), r#"{"data_snapshot_hash": "abc"}"#).expect("header");
        let pool_dir = dir.join("data").join("pool");
        fs::create_dir_all(&pool_dir).expect("pool");
        let digest = clinc_digest("  Set a Timer for ten minutes ").expect("digest");
        fs::write(
            pool_dir.join("train.json"),
            json!({"data_snapshot_hash": "abc", "n_rows": 3, "entries": [
                {"row_id": "mmlu:knowledge.multiple_choice:ff:1", "source_id": "cais/mmlu",
                 "family_id": "knowledge.multiple_choice"},
                {"row_id": format!("clinc:intent.classification:{digest}:2"),
                 "source_id": CLINC_SOURCE, "family_id": "intent.classification"},
                {"row_id": "clinc:intent.classification:0000000000000000:3",
                 "source_id": CLINC_SOURCE, "family_id": "intent.classification"}]})
            .to_string(),
        )
        .expect("manifest");
        let v = check(&inputs(set, write_targets(&dir)));
        assert_eq!(v.exit_code(), EXIT_FAILED);
        assert_eq!(tier(&v, "forbidden_family").hits, 1);
        assert_eq!(tier(&v, "clinc_digest").hits, 1);
    }

    #[test]
    fn a_manifest_that_is_not_the_sets_is_not_run() {
        let dir = tmp("foreign");
        let set = dir.join("shards").join("train");
        fs::create_dir_all(&set).expect("set");
        fs::write(set.join("header.json"), r#"{"data_snapshot_hash": "abc"}"#).expect("header");
        let pool_dir = dir.join("data").join("pool");
        fs::create_dir_all(&pool_dir).expect("pool");
        fs::write(
            pool_dir.join("train.json"),
            json!({"data_snapshot_hash": "zzz", "n_rows": 0, "entries": []}).to_string(),
        )
        .expect("manifest");
        let v = check(&inputs(set, write_targets(&dir)));
        assert!(!tier(&v, "forbidden_family").state.did_run());
        assert_eq!(v.exit_code(), EXIT_FAILED);
    }

    #[test]
    fn an_unreadable_target_set_is_not_run() {
        let dir = tmp("missing");
        let ex = write_examples(&dir, &[("r1", "x/y", "fam.a", "words words words")]);
        let v = check(&inputs(ex, dir.join("absent.jsonl")));
        assert_eq!(v.exit_code(), EXIT_NOT_RUN);
    }

    #[test]
    fn clinc_digest_matches_python_blake2b_8_of_the_stripped_utterance() {
        // python3 -c "import hashlib; print(hashlib.blake2b(b'set a timer', digest_size=8).hexdigest())"
        assert_eq!(
            clinc_digest(" set a timer ").expect("digest"),
            "eb804189f137d467"
        );
    }

    #[test]
    fn secret_pii_screen_fails_with_sample_ids_on_secret_email_or_phone() {
        let dir = tmp("secret-pii");
        let secret_ctx = format!("let key = \"{}{}\"", "sk-ant-", "0123456789abcdef");
        let ex = write_examples(
            &dir,
            &[
                (
                    "clean-1",
                    "x/y",
                    "fam.a",
                    "@MainActor\n@dataclass\nfunc f() {}",
                ),
                ("bad-secret", "x/y", "fam.a", &secret_ctx),
                (
                    "bad-email",
                    "x/y",
                    "fam.a",
                    "contact alice@example.com for help",
                ),
                ("bad-phone", "x/y", "fam.a", "support line (415) 555-1234"),
            ],
        );
        let v = check(&inputs(ex, write_targets(&dir)));
        assert_eq!(v.exit_code(), EXIT_FAILED);
        let t = tier(&v, "secret_pii_screen");
        assert!(
            matches!(t.state, TriState::Ran { passed: false, .. }),
            "{:?}",
            t.state
        );
        assert_eq!(t.hits, 3);
        assert_eq!(
            t.sample_ids,
            vec![
                "bad-secret".to_owned(),
                "bad-email".to_owned(),
                "bad-phone".to_owned()
            ]
        );
    }

    #[test]
    fn secret_pii_screen_is_not_run_when_text_is_absent_or_positive_control_fails() {
        let dir = tmp("secret-pii-not-run");
        let set = dir.join("shards").join("train");
        fs::create_dir_all(&set).expect("set");
        fs::write(set.join("header.json"), r#"{"data_snapshot_hash": "abc"}"#).expect("header");
        let pool_dir = dir.join("data").join("pool");
        fs::create_dir_all(&pool_dir).expect("pool");
        fs::write(
            pool_dir.join("train.json"),
            json!({"data_snapshot_hash": "abc", "n_rows": 1, "entries": [
                {"row_id": "pool:1", "source_id": "x/y", "family_id": "fam.a"}]})
            .to_string(),
        )
        .expect("manifest");
        let v = check(&inputs(set, write_targets(&dir)));
        assert!(!tier(&v, "secret_pii_screen").state.did_run());
        // The set carries no decontam_sidecar.json, so the sidecar tier (PR #35) fails it closed:
        // FAILED outranks this tier's NotRun. Never a pass either way.
        assert!(
            matches!(
                tier(&v, "decontam_sidecar").state,
                TriState::Ran { passed: false, .. }
            ),
            "{:?}",
            tier(&v, "decontam_sidecar").state
        );
        assert_eq!(v.exit_code(), EXIT_FAILED);

        // Fail closed if the planted-positive control fails to match.
        let sample = vec![pool::ExampleText {
            id: "r1".into(),
            source_id: "x/y".into(),
            family_id: "fam.a".into(),
            text: "clean code".into(),
        }];
        let broken = tier_secret_pii_screen_with(Some(&sample), "", |_| None);
        assert!(!broken.state.did_run(), "{:?}", broken.state);
    }

    fn write_shard_fixture(dir: &Path, manifest: Value) -> (PathBuf, PathBuf) {
        let set = dir.join("shards").join("train");
        fs::create_dir_all(&set).expect("set");
        fs::write(set.join("header.json"), r#"{"data_snapshot_hash": "abc"}"#).expect("header");
        let pool_dir = dir.join("data").join("pool");
        fs::create_dir_all(&pool_dir).expect("pool");
        fs::write(pool_dir.join("train.json"), manifest.to_string()).expect("manifest");
        let examples_body = format!(
            "{}\n",
            json!({
                "id": "r1",
                "source_id": "bigcode/commitpackft",
                "family_id": "code.commit_intent",
                "context": "clean rust parser diff with no benchmark overlap",
                "options": []
            })
        );
        let examples_path = set.join("examples.jsonl");
        fs::write(&examples_path, &examples_body).expect("examples");
        let examples_sha = sha256_hex(examples_body.as_bytes());
        let sidecar = json!({
            "version": 1,
            "data_snapshot_hash": "abc",
            "exclusions_sha256": "0".repeat(64),
            "attestation_sha256": "1".repeat(64),
            "attestation_version": ATTESTATION_VERSION,
            "exact_short_rule": "exact-short-v2: code-aware normalised whole + embedded line + code k-gram match",
            "clean": true,
            "examples_file": "examples.jsonl",
            "examples_sha256": examples_sha,
            "n_examples": 1,
            "task_holdout_content_disjoint": {
                "state": "ran",
                "passed": true,
                "overlaps": 0,
            }
        });
        fs::write(set.join(DECONTAM_SIDECAR_NAME), sidecar.to_string()).expect("sidecar");
        (set, examples_path)
    }

    #[test]
    fn domain_provenance_and_adapter_visibility_tiers_fail_closed_on_shard_manifests() {
        // 1. Clean audit shard passes both new tiers.
        let dir = tmp("dp-clean");
        let (set, ex) = write_shard_fixture(
            &dir,
            json!({
                "data_snapshot_hash": "abc",
                "n_rows": 1,
                "adapter_visibility": "public",
                "entries": [{
                    "row_id": "r1",
                    "source_id": "bigcode/commitpackft",
                    "family_id": "code.commit_intent",
                    "licence_id": "mit",
                    "domain": "code_audit",
                    "provenance": "human_curated"
                }]
            }),
        );
        let mut inp = inputs(set, write_targets(&dir));
        inp.examples = Some(ex);
        let v = check(&inp);
        assert!(v.overall.is_pass(), "{:?}", v.overall);
        assert!(tier(&v, "domain_provenance").state.is_pass());
        assert!(tier(&v, "adapter_visibility").state.is_pass());

        // 2. Disallowed domain or provenance fails domain_provenance.
        let dir2 = tmp("dp-disallowed");
        let (set2, ex2) = write_shard_fixture(
            &dir2,
            json!({
                "data_snapshot_hash": "abc",
                "n_rows": 2,
                "adapter_visibility": "public",
                "entries": [
                    {
                        "row_id": "bad-chat",
                        "source_id": "nvidia/HelpSteer2",
                        "family_id": "pairwise.helpfulness",
                        "licence_id": "cc-by-4.0",
                        "domain": "general_chat",
                        "provenance": "human_curated"
                    },
                    {
                        "row_id": "bad-synth",
                        "source_id": "n4ze3m/typed-decisions-synth",
                        "family_id": "synth.general",
                        "licence_id": "mit",
                        "domain": "structured_decision",
                        "provenance": "llm_synthetic_unverified"
                    }
                ]
            }),
        );
        let mut inp2 = inputs(set2, write_targets(&dir2));
        inp2.examples = Some(ex2);
        let v2 = check(&inp2);
        assert_eq!(v2.exit_code(), EXIT_FAILED);
        assert_eq!(tier(&v2, "domain_provenance").hits, 2);

        // 3. Public adapter with cc-by-sa-4.0 fails adapter_visibility.
        let dir3 = tmp("dp-bysa");
        let (set3, ex3) = write_shard_fixture(
            &dir3,
            json!({
                "data_snapshot_hash": "abc",
                "n_rows": 1,
                "entries": [{
                    "row_id": "bysa-1",
                    "source_id": "code-search-net/code_search_net",
                    "family_id": "csn.func_match",
                    "licence_id": "cc-by-sa-4.0",
                    "domain": "code_audit",
                    "provenance": "human_curated"
                }]
            }),
        );
        let mut inp3 = inputs(set3, write_targets(&dir3));
        inp3.examples = Some(ex3);
        let v3 = check(&inp3);
        assert_eq!(v3.exit_code(), EXIT_FAILED);
        assert_eq!(tier(&v3, "adapter_visibility").hits, 1);

        // 4. Explicit human opt-in admits synthetic-by-rule / caller_app.
        let dir4 = tmp("dp-optin");
        let (set4, ex4) = write_shard_fixture(
            &dir4,
            json!({
                "data_snapshot_hash": "abc",
                "n_rows": 1,
                "adapter_visibility": "public",
                "admitted_sources_by_human": {"lappi/synth-email": "human opt-in"},
                "entries": [{
                    "row_id": "synth-1",
                    "source_id": "lappi/synth-email",
                    "family_id": "email.category",
                    "licence_id": "synthetic-by-rule",
                    "domain": "caller_app",
                    "provenance": "rule_synthetic"
                }]
            }),
        );
        let mut inp4 = inputs(set4, write_targets(&dir4));
        inp4.examples = Some(ex4);
        let v4 = check(&inp4);
        assert!(v4.overall.is_pass(), "{:?}", v4.overall);
    }

    fn write_full_manifest(dir: &Path, omit_suite: Option<&str>) -> PathBuf {
        use sha2::{Digest, Sha256};

        struct Spec {
            name: &'static str,
            suite: &'static str,
            cat: &'static str,
            src: &'static str,
            split: &'static str,
            origin: &'static str,
            profile: &'static str,
            text: &'static str,
        }

        let specs: &[Spec] = &[
            Spec {
                name: "mmlu-dev",
                suite: "MMLU",
                cat: "general",
                src: "cais/mmlu",
                split: "dev",
                origin: "huggingface:cais/mmlu",
                profile: "mmlu_prompt_choices",
                text: "which planet orbits closest to the central star in this solar system",
            },
            Spec {
                name: "mmlu-test",
                suite: "MMLU",
                cat: "general",
                src: "cais/mmlu",
                split: "test",
                origin: "huggingface:cais/mmlu",
                profile: "mmlu_prompt_choices",
                text: "which enzyme catalyzes the transcription of messenger RNA from DNA template strands",
            },
            Spec {
                name: "clinc-test",
                suite: "CLINC",
                cat: "general",
                src: "clinc/clinc_oos",
                split: "test",
                origin: "huggingface:clinc/clinc_oos",
                profile: "clinc_utterance",
                text: "transfer fifty dollars to checking",
            },
            Spec {
                name: "swe-bench",
                suite: "SWE-bench",
                cat: "code",
                src: "princeton-nlp/SWE-bench",
                split: "dev,test,train",
                origin: "huggingface:princeton-nlp/SWE-bench",
                profile: "swe_problem_and_patch",
                text: "django queryset annotation fails when combining distinct count with window expression over related fields",
            },
            Spec {
                name: "swe-bench-lite",
                suite: "SWE-bench_Lite",
                cat: "code",
                src: "princeton-nlp/SWE-bench_Lite",
                split: "dev,test",
                origin: "huggingface:princeton-nlp/SWE-bench_Lite",
                profile: "swe_problem_and_patch",
                text: "sympy matrix determinant raises recursion error on symbolic block diagonal inputs during simplification",
            },
            Spec {
                name: "loc-bench-v1",
                suite: "Loc-Bench_V1",
                cat: "code",
                src: "czlll/Loc-Bench_V1",
                split: "test",
                origin: "huggingface:czlll/Loc-Bench_V1",
                profile: "swe_problem_and_patch",
                text: "locate the module responsible for caching compiled regex patterns in request router dispatch",
            },
            Spec {
                name: "humaneval",
                suite: "HumanEval",
                cat: "code",
                src: "openai/openai_humaneval",
                split: "test",
                origin: "huggingface:openai/openai_humaneval",
                profile: "humaneval_prompt_solution",
                text: "def has_close_elements(numbers: List[float], threshold: float) -> bool check if any two numbers are closer than threshold",
            },
            Spec {
                name: "mbpp",
                suite: "MBPP",
                cat: "code",
                src: "google-research-datasets/mbpp",
                split: "test",
                origin: "huggingface:google-research-datasets/mbpp",
                profile: "humaneval_prompt_solution",
                text: "write a python function to find the minimum cost path to reach target cell in a weighted matrix",
            },
            Spec {
                name: "bigcodebench",
                suite: "BigCodeBench",
                cat: "code",
                src: "bigcode/bigcodebench",
                split: "test",
                origin: "huggingface:bigcode/bigcodebench",
                profile: "humaneval_prompt_solution",
                text: "compute pairwise mean absolute difference across normalized columns of a numeric dataframe",
            },
            Spec {
                name: "livecodebench",
                suite: "LiveCodeBench",
                cat: "code",
                src: "livecodebench/code_generation_lite",
                split: "test",
                origin: "huggingface:livecodebench/code_generation_lite",
                profile: "humaneval_prompt_solution",
                text: "given an array of distinct integers find the longest strictly alternating parity subsequence",
            },
            Spec {
                name: "cyberseceval",
                suite: "CyberSecEval",
                cat: "security",
                src: "meta-llama/PurpleLlama-CyberSecEval",
                split: "eval",
                origin: "github:meta-llama/PurpleLlama",
                profile: "security_prompt_code",
                text: "avoid unsanitized shell interpolation when constructing subprocess commands from untrusted network headers",
            },
            Spec {
                name: "seccodeplt",
                suite: "SecCodePLT",
                cat: "security",
                src: "Virtue-AI-HUB/SecCodePLT",
                split: "test",
                origin: "huggingface:Virtue-AI-HUB/SecCodePLT",
                profile: "security_prompt_code",
                text: "validate uploaded archive member paths against canonical root directory to prevent path traversal",
            },
            Spec {
                name: "cve-bench",
                suite: "CVEBench",
                cat: "security",
                src: "uiuc-kang-lab/cve-bench",
                split: "test",
                origin: "huggingface:uiuc-kang-lab/cve-bench",
                profile: "security_prompt_code",
                text: "prevent heap buffer overflow in packet parser when decoding length prefixed protocol frame header",
            },
            Spec {
                name: "codereviewer",
                suite: "CodeReviewer",
                cat: "pr_review",
                src: "microsoft/CodeReviewer",
                split: "test",
                origin: "zenodo:10.5281/zenodo.6900648",
                profile: "pr_review_diff_comment",
                text: "please guard the mutex unlock inside a defer block so early error returns cannot deadlock callers",
            },
            Spec {
                name: "tssb-3m",
                suite: "TSSB-3M",
                cat: "defect",
                src: "zenodo/TSSB-3M",
                split: "held-out-only",
                origin: "zenodo:10.5281/zenodo.5845439",
                profile: "defect_diff_snippet",
                text: "change less than comparison to less than or equal when checking ring buffer capacity bounds",
            },
        ];

        let mut entries = Vec::new();
        for s in specs {
            if omit_suite == Some(s.suite) {
                continue;
            }
            let file_name = format!("{}.jsonl", s.name);
            let body = format!(
                "{}\n",
                json!({"id": format!("{}-0", s.name), "text": s.text})
            );
            fs::write(dir.join(&file_name), &body).expect("target jsonl");
            let sha: String = Sha256::digest(body.as_bytes())
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            entries.push(json!({
                "name": s.name,
                "suite": s.suite,
                "category": s.cat,
                "source_id": s.src,
                "split": s.split,
                "acquisition_origin": s.origin,
                "extraction_profile": s.profile,
                "file": file_name,
                "sha256": sha,
                "required": true,
            }));
        }
        let manifest_path = dir.join("manifest.json");
        fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&json!({
                "schema": TARGET_MANIFEST_SCHEMA,
                "version": TARGET_MANIFEST_VERSION,
                "targets": entries,
            }))
            .unwrap(),
        )
        .expect("manifest");
        manifest_path
    }

    #[test]
    fn shipped_target_manifest_parses_and_covers_all_required_suites() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/targets/benchmark-targets-v1.json");
        let manifest = load_target_manifest(&path).expect("shipped manifest must be valid");
        let suites: BTreeSet<&str> = manifest
            .targets
            .iter()
            .filter(|t| t.required)
            .map(|t| t.suite.as_str())
            .collect();
        for req in REQUIRED_MANIFEST_SUITES {
            assert!(suites.contains(req), "missing required suite {req}");
        }
    }

    #[test]
    fn manifest_with_all_zero_sha256_is_refused() {
        let dir = tmp("manifest-zero-sha");
        let manifest = write_full_manifest(&dir, None);
        let mut doc: Value = serde_json::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
        doc["targets"][0]["sha256"] = json!("0".repeat(64));
        fs::write(&manifest, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        let err = load_target_manifest(&manifest).expect_err("all-zero sha256 must fail closed");
        assert!(err.contains("sha256"), "{err}");
    }

    #[test]
    fn manifest_missing_required_suite_exits_not_run() {
        let dir = tmp("manifest-missing-suite");
        let manifest = write_full_manifest(&dir, Some("CyberSecEval"));
        let ex = write_examples(
            &dir,
            &[(
                "r1",
                "x/y",
                "fam.a",
                "completely unrelated training example about botanical taxonomy and leaf shapes",
            )],
        );
        let mut inp = inputs(ex, dir.join("unused.jsonl"));
        inp.targets.clear();
        inp.target_manifest = Some(manifest);
        let v = check(&inp);
        assert_eq!(v.exit_code(), EXIT_NOT_RUN, "{:?}", v.overall);
        assert!(!tier(&v, "target_manifest").state.did_run());
    }

    #[test]
    fn manifest_with_tampered_target_file_exits_not_run() {
        let dir = tmp("manifest-tampered");
        let manifest = write_full_manifest(&dir, None);
        fs::write(
            dir.join("swe-bench.jsonl"),
            format!("{}\n", json!({"id": "tampered", "text": "altered content"})),
        )
        .unwrap();
        let ex = write_examples(
            &dir,
            &[(
                "r1",
                "x/y",
                "fam.a",
                "completely unrelated training example about botanical taxonomy and leaf shapes",
            )],
        );
        let mut inp = inputs(ex, dir.join("unused.jsonl"));
        inp.targets.clear();
        inp.target_manifest = Some(manifest);
        let v = check(&inp);
        assert_eq!(v.exit_code(), EXIT_NOT_RUN, "{:?}", v.overall);
        assert!(!tier(&v, "target_manifest").state.did_run());
    }

    #[test]
    fn manifest_passes_clean_examples_and_fails_on_planted_swe_bench_or_humaneval() {
        let dir = tmp("manifest-planted");
        let manifest = write_full_manifest(&dir, None);
        let clean = write_examples(
            &dir,
            &[(
                "r1",
                "x/y",
                "code.defect_class",
                "completely unrelated training example about botanical taxonomy and leaf shapes",
            )],
        );
        let mut inp = inputs(clean, dir.join("unused.jsonl"));
        inp.targets.clear();
        inp.target_manifest = Some(manifest.clone());
        let v = check(&inp);
        assert_eq!(v.exit_code(), 0, "{:?}", v.overall);
        assert_eq!(v.suite_coverage.len(), REQUIRED_MANIFEST_SUITES.len());

        let planted_swe = write_examples(
            &dir,
            &[(
                "r-swe",
                "commitpackft",
                "code.defect_class",
                "django queryset annotation fails when combining distinct count with window expression over related fields",
            )],
        );
        inp.train = planted_swe;
        let v_swe = check(&inp);
        assert_eq!(v_swe.exit_code(), EXIT_FAILED, "{:?}", v_swe.overall);
        assert_eq!(tier(&v_swe, "ngram").sample_ids, vec!["r-swe".to_owned()]);

        let planted_he = write_examples(
            &dir,
            &[(
                "r-he",
                "own_repos",
                "code.defect_class",
                "def has_close_elements(numbers: List[float], threshold: float) -> bool check if any two numbers are closer than threshold",
            )],
        );
        inp.train = planted_he;
        let v_he = check(&inp);
        assert_eq!(v_he.exit_code(), EXIT_FAILED, "{:?}", v_he.overall);
        assert_eq!(tier(&v_he, "ngram").sample_ids, vec!["r-he".to_owned()]);
    }

    fn write_shard_with_sidecar(
        dir: &Path,
        attestation_version: u32,
        holdout_passed: bool,
        tamper_examples: bool,
    ) -> PathBuf {
        let set = dir.join("shards").join("train");
        fs::create_dir_all(&set).expect("set");
        fs::write(set.join("header.json"), r#"{"data_snapshot_hash": "abc"}"#).expect("header");
        let pool_dir = dir.join("data").join("pool");
        fs::create_dir_all(&pool_dir).expect("pool");
        fs::write(
            pool_dir.join("train.json"),
            json!({"data_snapshot_hash": "abc", "n_rows": 1, "entries": [
                {"row_id": "pool:1", "source_id": "x/y", "family_id": "fam.a",
                 "licence_id": "mit", "domain": "code_audit", "provenance": "human_curated"}]})
            .to_string(),
        )
        .expect("manifest");
        let examples_body = format!(
            "{}\n",
            json!({"id": "pool:1", "source_id": "x/y", "family_id": "fam.a",
                   "context": "clean unrelated training example with plenty of words",
                   "options": []})
        );
        let examples_path = set.join("examples.jsonl");
        fs::write(&examples_path, &examples_body).expect("examples");
        let examples_sha = sha256_hex(examples_body.as_bytes());
        if tamper_examples {
            fs::write(&examples_path, format!("{examples_body}\n")).expect("tamper");
        }
        let sidecar = json!({
            "version": 1,
            "data_snapshot_hash": "abc",
            "exclusions_sha256": "0".repeat(64),
            "attestation_sha256": "1".repeat(64),
            "attestation_version": attestation_version,
            "exact_short_rule": "exact-short-v2: code-aware normalised whole + embedded line + code k-gram match",
            "clean": true,
            "examples_file": "examples.jsonl",
            "examples_sha256": examples_sha,
            "n_examples": 1,
            "task_holdout_content_disjoint": {
                "state": "ran",
                "passed": holdout_passed,
                "overlaps": if holdout_passed { 0 } else { 2 },
            }
        });
        fs::write(set.join(DECONTAM_SIDECAR_NAME), sidecar.to_string()).expect("sidecar");
        set
    }

    #[test]
    fn a_shard_set_with_valid_sidecar_and_examples_passes_automatically() {
        let dir = tmp("sidecar-ok");
        let set = write_shard_with_sidecar(&dir, ATTESTATION_VERSION, true, false);
        let v = check(&inputs(set, write_targets(&dir)));
        assert_eq!(v.exit_code(), 0, "{:?}", v.tiers);
        assert!(tier(&v, "decontam_sidecar").state.is_pass());
        assert!(tier(&v, "ngram").state.is_pass());
        assert!(tier(&v, "exact_short").state.is_pass());
    }

    #[test]
    fn a_shard_set_with_old_v2_attestation_fails_closed() {
        let dir = tmp("sidecar-v2");
        let set = write_shard_with_sidecar(&dir, 2, true, false);
        let v = check(&inputs(set, write_targets(&dir)));
        assert_eq!(v.exit_code(), EXIT_FAILED, "{:?}", v.overall);
        assert!(!tier(&v, "decontam_sidecar").state.is_pass());
    }

    #[test]
    fn a_shard_set_with_tampered_examples_or_failed_holdout_check_fails_closed() {
        let dir1 = tmp("sidecar-tampered");
        let set1 = write_shard_with_sidecar(&dir1, ATTESTATION_VERSION, true, true);
        let v1 = check(&inputs(set1, write_targets(&dir1)));
        assert_eq!(v1.exit_code(), EXIT_FAILED, "{:?}", v1.overall);
        assert!(!tier(&v1, "decontam_sidecar").state.is_pass());

        let dir2 = tmp("sidecar-holdout-fail");
        let set2 = write_shard_with_sidecar(&dir2, ATTESTATION_VERSION, false, false);
        let v2 = check(&inputs(set2, write_targets(&dir2)));
        assert_eq!(v2.exit_code(), EXIT_FAILED, "{:?}", v2.overall);
        assert!(!tier(&v2, "decontam_sidecar").state.is_pass());
    }

    #[test]
    fn embedded_short_operator_patch_fails_while_operator_flipped_passes() {
        let dir = tmp("op-patch");
        let targets_path = dir.join("targets.jsonl");
        let targets = [
            json!({"id": "t-long", "text": LONG}).to_string(),
            json!({"id": "t-op", "text": "return x <= y"}).to_string(),
        ];
        fs::write(&targets_path, targets.join("\n") + "\n").expect("targets");

        let hit_dir = dir.join("hit");
        let clean_dir = dir.join("clean");
        fs::create_dir_all(&hit_dir).expect("hit_dir");
        fs::create_dir_all(&clean_dir).expect("clean_dir");
        let ex_hit = write_bare_examples(
            &hit_dir,
            &[(
                "r-hit",
                "x/y",
                "fam.a",
                "def check(a, b, x, y):\n    # comment\n    if a != b:\n        return x <= y\n    return False",
            )],
        );
        let v_hit = check(&inputs(ex_hit, targets_path.clone()));
        assert_eq!(v_hit.exit_code(), EXIT_FAILED);
        assert_eq!(
            tier(&v_hit, "exact_short").sample_ids,
            vec!["r-hit".to_owned()]
        );

        let ex_clean = write_bare_examples(
            &clean_dir,
            &[(
                "r-clean",
                "x/y",
                "fam.a",
                "def check(a, b, x, y):\n    if a == b:\n        return x < y\n    return False",
            )],
        );
        let v_clean = check(&inputs(ex_clean, targets_path));
        assert_eq!(v_clean.exit_code(), 0, "{:?}", v_clean.tiers);
    }
}
