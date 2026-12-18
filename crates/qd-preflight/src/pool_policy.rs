//! Who may receive the adapter a pool trains, and where that pool may train (v2 plan section 6,
//! gates 4 and 5; owner rulings 6, 7 and 12 of 2026-10-20).
//!
//! Three kinds of row are scoped out of a **public** adapter: share-alike licences (CC BY-SA), a
//! research-only grant, and `vani-agreed` rows (real teacher readings on real postings). One kind
//! never leaves the **Mac**: `vani-agreed`. This module is the single reader of those two rules
//! for the preflight binaries; the Python side's twin is `qd_data.licences.private_only_reason`
//! and the two are checked against the same markers in the tests.
//!
//! * `adapter_visibility` is a field of the pool (train) manifest: `"public"` or `"private"`. An
//!   **absent** field is read as public. That is the stricter reading: a manifest that forgot the
//!   field is refused for a restricted row, where the opposite default would let that row reach a
//!   published adapter. An unrecognised value is refused, not guessed.
//! * A pool is scanned from its `entries` (`source_id`, `licence_id` per row) and its
//!   `licence_histogram`. A manifest whose rows cannot be read is never "clean": the callers map
//!   a [`PolicyError`] to `FAIL` (release) or `NOT_RUN` (train data), never to a pass.
//!
//! Nothing here widens access: every function either leaves a verdict as it was or refuses, with
//! one exception, bound below.
//!
//! # The one bound exception: `cloud-train-rows:EXC-2026-11-19-J5-COLAB-TRAIN-ROWS`
//!
//! Owner ruling 2026-11-19 ("Amend: train rows") and Fable's ruling of the same day (item 4,
//! `AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-r12-amend-and-j5.md`) let a projection of
//! the agreed train rows go to one Colab VM for the J5 quick LoRA arm
//! (`campaign/job-model-j5-lora-quick-preregistered.json`). [`RunTarget::CloudTrainRows`] is that
//! door. [`check_cloud_train_rows`] admits `vani-agreed` rows on it only when every one of these
//! holds: the exception id is the compiled [`J5_EXCEPTION_ID`]; every vani row's source is exactly
//! `vani-agreed` (no sub-source: [`is_vani_agreed`] admits prefixes, this check does not); every
//! vani row is one of the four `career.jd_*` families; and the export manifest states
//! `format: qd-j5-colab-rows.v1`, `split: train`, `redacted: true`, its own `run_target`, and the
//! pool pin. Plain `cloud` and an unstated target refuse as they always did.
//!
//! **Security-impact statement (Fable item 4, verbatim).** "This change lets redacted,
//! door-screened, two-teacher-agreed TRAIN posting text and labels for the four career.jd slots
//! leave the Mac to one Colab VM under EXC-2026-11-19-J5-COLAB-TRAIN-ROWS. It widens ruling 12 for
//! that set only. It does not admit held-out, val, heldout_owner, kb_match, KB-digest or
//! target-summary bytes, single-reader rows, posting keys, teacher readings or signatures.
//! Residual risk: redaction is rule-based, so employer names, titles and locations travel as
//! posted, and Google can read VM disk. Rows are deleted from the VM before session stop, and no
//! adapter is published (adapter_visibility private)."
//!
//! **The second bound exception: `cloud-train-rows:EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS`** (owner
//! ruling 2026-11-19, "Yes, quick2 only", `AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-quick2-r12-and-heldout.md`).
//! [`BOUND_EXCEPTIONS`] is the closed table; each manifest must name its entry's registration (with its
//! sha256), `rows_scope: train`, and its own run_target, besides every check above. Security-impact
//! statement (verbatim from the ruling): "Re-widens ruling 12 for job-model-lora-quick2 only: redacted
//! Vani train rows of the four career.jd slots (posting text rule-redacted; employer names, titles and
//! locations as posted) and their labels go to one Colab VM under EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS.
//! Held-out, val, heldout_owner, owner labels, posting-door signatures, the events snapshot, posting keys,
//! teacher readings and the target summary still never leave the Mac. Rows are deleted from the VM before
//! session stop. No adapter is published."
//!
//! **Stopped (owner ruling 2026-11-19, "Refuse it").** The J5 arm stopped at its smoke step 2, so
//! its exception is in [`STOPPED_EXCEPTIONS`] and the door now admits nothing under it. Security
//! impact: this narrows access only; no row that was refused before is admitted, and every export
//! the exception admitted is now refused.

use qd_prep::vani_pool::VANI_AGREED_SOURCE;
use serde_json::Value;

/// Most row ids a finding names.
pub const SAMPLE_IDS: usize = 8;

/// A licence id carrying this (after `_` and space become `-`) is a CC BY-SA licence.
const SHARE_ALIKE_MARKER: &str = "by-sa";
/// A licence id equal to this (after `_` and space become `-`) is CC BY 4.0 (private-only).
const CC_BY_4_MARKER: &str = "cc-by-4.0";
/// A licence id carrying this is a research-only grant (`qd_data.licences.RESEARCH_ONLY_MARKERS`).
const RESEARCH_ONLY_MARKER: &str = "research-only";
/// A licence id equal to this requires explicit synthetic provenance admission.
const SYNTHETIC_BY_RULE_MARKER: &str = "synthetic-by-rule";

/// Canonical `SourceDomain` values mirrored from `qd_data.sources.SourceDomain`.
pub const KNOWN_DOMAINS: [&str; 9] = [
    "code_audit",
    "general_chat",
    "knowledge_qa",
    "intent_routing",
    "structured_decision",
    "nli_verification",
    "tool_calling",
    "retrieval",
    "caller_app",
];

/// Domains admitted by default for PR/code-audit training without explicit human opt-in.
pub const DEFAULT_ALLOWED_DOMAINS: [&str; 1] = ["code_audit"];

/// Canonical `SourceProvenance` values mirrored from `qd_data.sources.SourceProvenance`.
pub const KNOWN_PROVENANCES: [&str; 6] = [
    "human_curated",
    "owner_authored",
    "verified_mutation",
    "rule_synthetic",
    "llm_synthetic_verified",
    "llm_synthetic_unverified",
];

/// Provenance categories admitted by default without explicit human opt-in.
pub const DEFAULT_ALLOWED_PROVENANCES: [&str; 3] = [
    "human_curated",
    "owner_authored",
    "verified_mutation",
];

/// Synthetic provenance categories that are never admitted without explicit human opt-in.
pub const UNVERIFIED_SYNTHETIC_PROVENANCES: [&str; 2] = [
    "rule_synthetic",
    "llm_synthetic_unverified",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    Public,
    Private,
}

/// The J5 arm's exception (Fable's ruling of 2026-11-19, item 5); stopped, see [`STOPPED_EXCEPTIONS`].
pub const J5_EXCEPTION_ID: &str = "EXC-2026-11-19-J5-COLAB-TRAIN-ROWS";
/// The successor quick arm's exception (owner ruling 2026-11-19, "Yes, quick2 only",
/// `AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-quick2-r12-and-heldout.md`).
pub const QUICK2_EXCEPTION_ID: &str = "EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS";
/// The exceptions the door is bound to (a closed table), each with the registration whose arm it
/// serves. Every entry admits the same projection format, pool pin and four families; a manifest
/// must name its entry's registration. A third entry is a new ruling, never a flag.
pub const BOUND_EXCEPTIONS: &[(&str, &str)] = &[
    (J5_EXCEPTION_ID, "campaign/job-model-j5-lora-quick-preregistered.json"),
    (QUICK2_EXCEPTION_ID, "campaign/job-model-lora-quick2-preregistered.json"),
];
/// Exceptions whose arm has stopped, with where the stop is recorded. [`check_cloud_train_rows`]
/// refuses them after every other check, so a manifest that fails for another reason still names
/// that reason. Owner ruling 2026-11-19 "Refuse it"
/// (`AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-after-attribution.md`).
pub const STOPPED_EXCEPTIONS: &[(&str, &str)] = &[(
    J5_EXCEPTION_ID,
    "the J5 quick arm stopped at its smoke step 2: ledger/job-model-j5-quick-2026-11-19.jsonl kind job-model-j5-quick-smoke-verdict",
)];
/// The export format the exception admits.
pub const J5_EXPORT_FORMAT: &str = "qd-j5-colab-rows.v1";
/// The pool pin: sha256 of the pool-v2 `agreed/rows.jsonl` the exception covers
/// (`rows.train_real.rows_sha256` of the J5 registration).
pub const J5_AGREED_ROWS_SHA256: &str =
    "4168c44e386ac3c4cd5c218d37193ecd9dc1c9866770a48868b0d525e31b0148";
/// The four families the exception admits; `career.kb_match` is not one of them.
pub const J5_FAMILIES: [&str; 4] = [
    "career.jd_role_fit",
    "career.jd_sponsorship",
    "career.jd_work_mode",
    "career.jd_seniority",
];
/// The `--run-target` prefix of the exception.
const CLOUD_TRAIN_ROWS_PREFIX: &str = "cloud-train-rows:";

/// Where a run trains. A run whose target is not stated is neither: see [`check_run_target`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunTarget {
    Mac,
    Cloud,
    /// `cloud-train-rows:<exception id>`. The id is carried as stated and judged by
    /// [`check_cloud_train_rows`], so a wrong id is a refusal with a reason, not a usage error.
    CloudTrainRows { exception: String },
}

impl RunTarget {
    pub fn parse(raw: &str) -> Result<Self, PolicyError> {
        match raw {
            "mac" => Ok(RunTarget::Mac),
            "cloud" => Ok(RunTarget::Cloud),
            other => match other.strip_prefix(CLOUD_TRAIN_ROWS_PREFIX) {
                Some(id) if !id.trim().is_empty() => Ok(RunTarget::CloudTrainRows {
                    exception: id.to_owned(),
                }),
                Some(_) => Err(PolicyError(
                    "run target 'cloud-train-rows:' names no exception id".into(),
                )),
                None => Err(PolicyError(format!(
                    "run target must be 'mac', 'cloud' or 'cloud-train-rows:<exception id>', got {other:?}"
                ))),
            },
        }
    }

    /// The text [`RunTarget::parse`] reads back.
    pub fn render(&self) -> String {
        match self {
            RunTarget::Mac => "mac".to_owned(),
            RunTarget::Cloud => "cloud".to_owned(),
            RunTarget::CloudTrainRows { exception } => format!("{CLOUD_TRAIN_ROWS_PREFIX}{exception}"),
        }
    }
}

/// The run's target from the command line's flag and the manifest's own `run_target`. Either
/// saying `cloud` is a cloud run. Two stated targets that differ are a conflict and refuse: an
/// export manifest that names another exception (or the Mac) than the flag is not the run the flag
/// describes. One stated target stands alone, except that `cloud-train-rows` needs the manifest
/// to state it too (see [`check_cloud_train_rows`]).
pub fn merge_targets(
    flag: Option<RunTarget>,
    declared: Option<RunTarget>,
) -> Result<Option<RunTarget>, String> {
    match (flag, declared) {
        (Some(RunTarget::Cloud), _) | (_, Some(RunTarget::Cloud)) => Ok(Some(RunTarget::Cloud)),
        (Some(a), Some(b)) if a == b => Ok(Some(a)),
        (Some(a), Some(b)) => Err(format!(
            "--run-target {} but the manifest says run_target {}: two different targets are not a stated one",
            a.render(),
            b.render()
        )),
        (Some(a), None) => Ok(Some(a)),
        (None, b) => Ok(b),
    }
}

/// A manifest the policy cannot be read from. Never a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyError(pub String);

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The manifest's `adapter_visibility`: absent is public, a bad value is an error.
pub fn parse_visibility(field: Option<&Value>) -> Result<Visibility, PolicyError> {
    match field {
        None | Some(Value::Null) => Ok(Visibility::Public),
        Some(Value::String(s)) if s == "public" => Ok(Visibility::Public),
        Some(Value::String(s)) if s == "private" => Ok(Visibility::Private),
        Some(other) => Err(PolicyError(format!(
            "adapter_visibility must be \"public\" or \"private\" (or absent, read as public), got {other}"
        ))),
    }
}

/// A licence id with `_` and spaces read as `-`, lower-cased and trimmed.
fn licence_key(raw: &str) -> String {
    raw.trim()
        .to_lowercase()
        .chars()
        .map(|c| if c == '_' || c.is_whitespace() { '-' } else { c })
        .collect()
}

pub fn is_share_alike(licence_id: &str) -> bool {
    licence_key(licence_id).contains(SHARE_ALIKE_MARKER)
}

pub fn is_cc_by_4(licence_id: &str) -> bool {
    licence_key(licence_id) == CC_BY_4_MARKER
}

pub fn is_research_only(licence_id: &str) -> bool {
    licence_key(licence_id).contains(RESEARCH_ONLY_MARKER)
}

/// True when a licence id is private-only (refused for public adapters).
pub fn is_private_only_licence(licence_id: &str) -> bool {
    is_share_alike(licence_id) || is_cc_by_4(licence_id) || is_research_only(licence_id)
}

/// True when a licence id is `synthetic-by-rule`, which requires explicit provenance admission.
pub fn is_synthetic_by_rule_licence(licence_id: &str) -> bool {
    licence_key(licence_id) == SYNTHETIC_BY_RULE_MARKER
}

pub fn is_known_domain(domain: &str) -> bool {
    KNOWN_DOMAINS.contains(&domain.trim())
}

pub fn is_known_provenance(provenance: &str) -> bool {
    KNOWN_PROVENANCES.contains(&provenance.trim())
}

/// True when a domain is outside the default PR/code-audit allowed domains.
pub fn is_disallowed_domain(domain: &str) -> bool {
    !DEFAULT_ALLOWED_DOMAINS.contains(&domain.trim())
}

/// True when a provenance is outside the default allowed provenances (including unknown values).
pub fn is_disallowed_provenance(provenance: &str) -> bool {
    !DEFAULT_ALLOWED_PROVENANCES.contains(&provenance.trim())
}

/// True when a provenance is an unverified synthetic category.
pub fn is_unverified_synthetic_provenance(provenance: &str) -> bool {
    UNVERIFIED_SYNTHETIC_PROVENANCES.contains(&provenance.trim())
}

/// A source id (or `source`, or licence id) that names the real-Vani row source: the agreed
/// source itself or a sub-source under it (`vani-agreed/role_fit`, `vani-agreed:seniority`).
pub fn is_vani_agreed(source: &str) -> bool {
    let key = source.trim().to_lowercase();
    key.strip_prefix(VANI_AGREED_SOURCE)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(['/', ':', '.', '-', '_', ' ']))
}

/// True when every field of a row that names the `vani-agreed` source (by [`is_vani_agreed`])
/// names exactly `vani-agreed`, byte for byte: no sub-source (`vani-agreed/sonnet-single`), no
/// case or spacing variant. False when no field names it at all, so a caller asks this only of a
/// row [`is_vani_agreed`] already found.
pub fn is_exact_vani_agreed<'a>(fields: impl IntoIterator<Item = &'a str>) -> bool {
    let mut any = false;
    for f in fields {
        if is_vani_agreed(f) {
            if f != VANI_AGREED_SOURCE {
                return false;
            }
            any = true;
        }
    }
    any
}

/// A count and a few ids.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub count: u64,
    pub sample: Vec<String>,
}

impl Tally {
    fn add(&mut self, id: &str) {
        self.count += 1;
        if self.sample.len() < SAMPLE_IDS {
            self.sample.push(id.to_owned());
        }
    }
}

/// What a pool holds that a public adapter, PR-audit default, or cloud run may not.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Findings {
    pub rows: u64,
    pub share_alike: Tally,
    pub cc_by_4: Tally,
    pub research_only: Tally,
    pub vani_agreed: Tally,
    pub disallowed_domain: Tally,
    pub disallowed_provenance: Tally,
    pub missing_metadata: Tally,
}

impl Findings {
    /// True when a public adapter may not be trained on this pool.
    pub fn restricted_for_public(&self) -> bool {
        self.share_alike.count
            + self.cc_by_4.count
            + self.research_only.count
            + self.vani_agreed.count
            > 0
    }

    fn describe(&self) -> String {
        format!(
            "{} share-alike (BY-SA) {:?}, {} cc-by-4.0 {:?}, {} research-only {:?}, {} vani-agreed {:?}, of {} rows",
            self.share_alike.count,
            self.share_alike.sample,
            self.cc_by_4.count,
            self.cc_by_4.sample,
            self.research_only.count,
            self.research_only.sample,
            self.vani_agreed.count,
            self.vani_agreed.sample,
            self.rows
        )
    }
}

fn str_field<'a>(entry: &'a Value, key: &str) -> Option<&'a str> {
    entry.get(key).and_then(Value::as_str)
}

fn source_opted_in(doc: &Value, source_id: &str) -> bool {
    doc.get("admitted_sources_by_human")
        .and_then(Value::as_object)
        .and_then(|map| map.get(source_id))
        .and_then(Value::as_str)
        .is_some_and(|ruling| !ruling.trim().is_empty())
}

/// Scan a train manifest (`Manifest.to_json()`): every entry's `source_id`, `source`, `licence_id`,
/// `domain`, and `provenance`, plus the `licence_histogram` keys with a non-zero count. A manifest
/// with no `entries` array, no entry, or an entry that is not an object with a string `licence_id`
/// and `source_id` cannot be scanned and is refused: a row the scan skipped is a row it did not
/// clear.
pub fn scan_manifest(doc: &Value) -> Result<Findings, PolicyError> {
    let entries = doc
        .get("entries")
        .and_then(Value::as_array)
        .ok_or_else(|| PolicyError("the manifest has no entries array to scan".into()))?;
    if entries.is_empty() {
        return Err(PolicyError(
            "the manifest has no entries: a pool of nothing names nothing to clear".into(),
        ));
    }
    let mut found = Findings {
        rows: u64::try_from(entries.len()).map_err(|_| PolicyError("entry count overflows".into()))?,
        ..Findings::default()
    };
    for (i, entry) in entries.iter().enumerate() {
        let (Some(source), Some(licence)) =
            (str_field(entry, "source_id"), str_field(entry, "licence_id"))
        else {
            return Err(PolicyError(format!(
                "entry {i} has no string source_id and licence_id; a row that cannot be read is not a row that was cleared"
            )));
        };
        let id = str_field(entry, "row_id").map_or_else(|| format!("#{i}"), str::to_owned);
        if is_share_alike(licence) {
            found.share_alike.add(&id);
        }
        if is_cc_by_4(licence) {
            found.cc_by_4.add(&id);
        }
        if is_research_only(licence) {
            found.research_only.add(&id);
        }
        let named_source = str_field(entry, "source");
        if is_vani_agreed(source) || is_vani_agreed(licence) || named_source.is_some_and(is_vani_agreed) {
            found.vani_agreed.add(&id);
        }
        let domain = str_field(entry, "domain").map(str::trim).filter(|s| !s.is_empty());
        let provenance = str_field(entry, "provenance")
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match (domain, provenance) {
            (Some(dom), Some(prov)) => {
                let opted_in = source_opted_in(doc, source);
                if !is_known_domain(dom) || (is_disallowed_domain(dom) && !opted_in) {
                    found.disallowed_domain.add(&id);
                }
                if !is_known_provenance(prov)
                    || ((is_disallowed_provenance(prov) || is_synthetic_by_rule_licence(licence))
                        && !opted_in)
                {
                    found.disallowed_provenance.add(&id);
                }
            }
            _ => {
                found.missing_metadata.add(&id);
            }
        }
    }
    // The histogram is the manifest's own account of what it holds; a licence it counts that the
    // entries do not show is a disagreement the scan must not clear.
    if let Some(hist) = doc.get("licence_histogram").and_then(Value::as_object) {
        for (licence, n) in hist {
            let nonzero = n.as_u64().is_none_or(|n| n > 0);
            if !nonzero {
                continue;
            }
            if is_share_alike(licence) && found.share_alike.count == 0 {
                found.share_alike.add(&format!("licence_histogram[{licence}]"));
            }
            if is_cc_by_4(licence) && found.cc_by_4.count == 0 {
                found.cc_by_4.add(&format!("licence_histogram[{licence}]"));
            }
            if is_research_only(licence) && found.research_only.count == 0 {
                found.research_only.add(&format!("licence_histogram[{licence}]"));
            }
        }
    }
    Ok(found)
}

/// `Ok(detail)` when a pool with these findings may train an adapter of this visibility; `Err`
/// names what a public adapter may not carry.
pub fn check_visibility(findings: &Findings, visibility: Visibility) -> Result<String, String> {
    match visibility {
        Visibility::Private => Ok(format!(
            "adapter_visibility is private; the pool holds {}",
            findings.describe()
        )),
        Visibility::Public if findings.restricted_for_public() => Err(format!(
            "adapter_visibility is public (or absent, which reads as public), and the pool holds rows a published adapter may not carry: {}",
            findings.describe()
        )),
        Visibility::Public => Ok(format!(
            "adapter_visibility is public and the pool holds no BY-SA, CC-BY-4.0, research-only or vani-agreed row ({} rows)",
            findings.rows
        )),
    }
}

/// A `vani-agreed` row as the exception door reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaniRow {
    pub id: String,
    /// [`is_exact_vani_agreed`] over the row's source fields.
    pub exact_source: bool,
    pub family_id: String,
}

/// The exception door ([`RunTarget::CloudTrainRows`]): `Ok(detail)` only when the exception id,
/// every vani row and the export manifest are all what the module doc says. `manifest` is the
/// export manifest (`qd-j5-colab-rows.v1`); `pool_pin` is the sha256 its
/// `pins.agreed_rows_sha256` must equal (the binaries pass [`J5_AGREED_ROWS_SHA256`]; only tests
/// pass another). `stopped` lists the exceptions that admit nothing (the binaries pass
/// [`STOPPED_EXCEPTIONS`]; only tests pass another). Every failure is an `Err` naming what failed,
/// never a row's text.
pub fn check_cloud_train_rows(
    exception: &str,
    rows: &[VaniRow],
    manifest: Option<&Value>,
    pool_pin: &str,
    stopped: &[(&str, &str)],
) -> Result<String, String> {
    let Some((_, registration)) = BOUND_EXCEPTIONS.iter().find(|(id, _)| *id == exception) else {
        let ids: Vec<&str> = BOUND_EXCEPTIONS.iter().map(|(id, _)| *id).collect();
        return Err(format!(
            "run target names exception {exception:?}; the bound exceptions are {ids:?}"
        ));
    };
    let Some(manifest) = manifest else {
        return Err("a cloud-train-rows run needs its export manifest (--manifest); none was given".into());
    };
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(str::to_owned);
    let expect = |key: &str, want: &str| match text(manifest, key) {
        Some(got) if got == want => Ok(()),
        Some(got) => Err(format!("the export manifest's {key} is {got:?}, not {want:?}")),
        None => Err(format!("the export manifest states no string {key}")),
    };
    expect("format", J5_EXPORT_FORMAT)?;
    expect("exception", exception)?;
    expect("registration", registration)?;
    let hex64 = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !text(manifest, "registration_sha256").is_some_and(|s| hex64(&s)) {
        return Err("the export manifest states no lowercase sha256 registration_sha256".into());
    }
    expect("rows_scope", "train")?;
    expect("split", "train")?;
    expect("run_target", &format!("{CLOUD_TRAIN_ROWS_PREFIX}{exception}"))?;
    if manifest.get("redacted") != Some(&Value::Bool(true)) {
        return Err("the export manifest does not state redacted: true".into());
    }
    match manifest.pointer("/pins/agreed_rows_sha256").and_then(Value::as_str) {
        Some(got) if got == pool_pin => {}
        Some(got) => {
            return Err(format!(
                "the export manifest's agreed_rows_sha256 pin is {got}, not the pool pin {pool_pin}"
            ));
        }
        None => return Err("the export manifest states no pins.agreed_rows_sha256".into()),
    }
    let sub: Vec<&str> = rows.iter().filter(|r| !r.exact_source).map(|r| r.id.as_str()).collect();
    if !sub.is_empty() {
        return Err(format!(
            "{} vani rows whose source is not exactly {VANI_AGREED_SOURCE} (a sub-source is a single-reader pool), first {:?}",
            sub.len(),
            &sub[..sub.len().min(SAMPLE_IDS)]
        ));
    }
    let other: Vec<&str> = rows
        .iter()
        .filter(|r| !J5_FAMILIES.contains(&r.family_id.as_str()))
        .map(|r| r.id.as_str())
        .collect();
    if !other.is_empty() {
        return Err(format!(
            "{} vani rows outside the four career.jd families (kb_match and every other family stay on the Mac), first {:?}",
            other.len(),
            &other[..other.len().min(SAMPLE_IDS)]
        ));
    }
    if let Some((_, why)) = stopped.iter().find(|(id, _)| *id == exception) {
        return Err(format!(
            "exception {exception} is stopped ({why}); a stopped exception admits nothing"
        ));
    }
    Ok(format!(
        "{} vani-agreed rows, every one exactly {VANI_AGREED_SOURCE} in a career.jd family, under {exception} \
         (train, redacted, {J5_EXPORT_FORMAT}, pool pin {pool_pin})",
        rows.len()
    ))
}

/// Ruling 12: real Vani rows never leave the Mac. `target` is `None` when the run did not say
/// where it trains, which is read as not-Mac: unproven is refused.
///
/// This is the count-only form: it knows nothing of the rows' sources or the export manifest, so
/// it refuses [`RunTarget::CloudTrainRows`] outright. A run on the exception goes through
/// [`check_cloud_train_rows`], which is given the evidence the exception needs.
pub fn check_run_target(vani_agreed_rows: u64, target: Option<RunTarget>) -> Result<String, String> {
    match (vani_agreed_rows, target) {
        (0, _) => Ok("no vani-agreed row is in the pool".to_owned()),
        (n, Some(RunTarget::Mac)) => Ok(format!(
            "{n} vani-agreed rows, and the run is stated to train on the Mac"
        )),
        (n, Some(RunTarget::CloudTrainRows { exception })) => Err(format!(
            "{n} vani-agreed rows on cloud-train-rows:{exception}, which this check cannot judge without the rows' sources and the export manifest (check_cloud_train_rows)"
        )),
        (n, Some(RunTarget::Cloud)) => Err(format!(
            "{n} vani-agreed rows in a cloud run: real Vani rows never leave the Mac (ruling 12)"
        )),
        (n, None) => Err(format!(
            "{n} vani-agreed rows and the run does not state where it trains (--run-target mac): \
             an unproven target is read as cloud, because real Vani rows never leave the Mac (ruling 12)"
        )),
    }
}
