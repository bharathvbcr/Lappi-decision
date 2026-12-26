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
//! **Named, not in force: `cloud-train-rows:EXC-2026-12-04-LAPPI-D-R1-FORGE-TRAIN-ROWS`** (Fable's ruling of
//! 2026-12-04, D5, `AUDIT/lappi-v2-2026-12-04/fable-ruling-2026-12-04-decision-model.md`). The Lappi-D r1
//! draft registration (`campaign/lappi-d-r1-preregistered.draft.json`) names this exception for its forge
//! train device, and the ruling writes its door entry "named, not in force": redacted train rows on forge
//! need the owner's explicit line with a security-impact statement, which nobody has given.
//! [`NAMED_NOT_IN_FORCE`] is a closed table apart from [`BOUND_EXCEPTIONS`]; [`check_cloud_train_rows`]
//! refuses every entry of it before any other check, whatever the manifest says, and no caller can pass
//! another list. Moving the entry into [`BOUND_EXCEPTIONS`] is a new ruling with a failing test first.
//! Security impact: this narrows access only. No row that was refused before is admitted (the id was
//! already refused as unbound); the refusal now names why, and that held-out, val and owner labels never
//! leave the Mac under any exception.
//!
//! **Stopped (owner ruling 2026-11-19, "Refuse it").** The J5 arm stopped at its smoke step 2, so
//! its exception is in [`STOPPED_EXCEPTIONS`] and the door now admits nothing under it. Security
//! impact: this narrows access only; no row that was refused before is admitted, and every export
//! the exception admitted is now refused.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use qd_runtime::slot_contract::{CONTRACT_V1_4SLOT, SlotContract, contract_by_id, default_v1};
use qd_train::pool_rule::{CLOUD_TRAIN_ROWS_PREFIX, entry_is_vani_agreed};
pub use qd_train::pool_rule::{
    PolicyError, RunTarget, VANI_AGREED_SOURCE, Visibility, is_vani_agreed, parse_visibility,
};
use serde::Deserialize;
use serde_json::Value;
use sha2::Digest;

/// Most row ids a finding names.
pub const SAMPLE_IDS: usize = 8;

/// A licence id carrying this (after `_` and space become `-`) is a CC BY-SA licence.
const SHARE_ALIKE_MARKER: &str = "by-sa";
/// A licence id carrying this is a research-only grant (`qd_data.licences.RESEARCH_ONLY_MARKERS`).
const RESEARCH_ONLY_MARKER: &str = "research-only";
/// Rule-synthetic dataset licence (`qd_data.licences.LICENCE_POLICY["synthetic-by-rule"]`),
/// which requires explicit human opt-in rather than global ALLOW.
pub const SYNTHETIC_BY_RULE_MARKER: &str = "synthetic-by-rule";

/// Every domain registered in `qd_data.sources.SourceDomain` (checked by `schema_compat`).
pub const KNOWN_DOMAINS: [&str; 10] = [
    "code_audit",
    "security",
    "general_chat",
    "knowledge_qa",
    "intent_routing",
    "structured_decision",
    "nli_verification",
    "tool_calling",
    "retrieval",
    "caller_app",
];

/// Domains admitted by default under the audit profile (`qd_data.sources.AUDIT_ALLOWED_DOMAINS`).
pub const DEFAULT_ALLOWED_DOMAINS: [&str; 2] = ["code_audit", "security"];

/// Every provenance registered in `qd_data.sources.SourceProvenance` (checked by `schema_compat`).
pub const KNOWN_PROVENANCES: [&str; 6] = [
    "human_curated",
    "owner_authored",
    "verified_mutation",
    "rule_synthetic",
    "llm_synthetic_verified",
    "llm_synthetic_unverified",
];

/// Provenances admitted by default under the audit profile
/// (`qd_data.sources.AUDIT_ALLOWED_PROVENANCES`).
pub const DEFAULT_ALLOWED_PROVENANCES: [&str; 3] =
    ["human_curated", "owner_authored", "verified_mutation"];

/// Unverified or rule-synthetic provenances refused by default under the audit profile.
pub const UNVERIFIED_SYNTHETIC_PROVENANCES: [&str; 2] =
    ["rule_synthetic", "llm_synthetic_unverified"];

/// The J5 arm's exception (Fable's ruling of 2026-11-19, item 5); stopped, see [`STOPPED_EXCEPTIONS`].
pub const J5_EXCEPTION_ID: &str = "EXC-2026-11-19-J5-COLAB-TRAIN-ROWS";
/// The successor quick arm's exception (owner ruling 2026-11-19, "Yes, quick2 only",
/// `AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-quick2-r12-and-heldout.md`).
pub const QUICK2_EXCEPTION_ID: &str = "EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS";
/// The exceptions the door is bound to (a closed table), each with the registration whose arm it
/// serves. Every entry admits the same projection format, pool pin and four families; a manifest
/// must name its entry's registration. A third entry is a new ruling, never a flag.
pub const BOUND_EXCEPTIONS: &[(&str, &str)] = &[
    (
        J5_EXCEPTION_ID,
        "campaign/job-model-j5-lora-quick-preregistered.json",
    ),
    (
        QUICK2_EXCEPTION_ID,
        "campaign/job-model-lora-quick2-preregistered.json",
    ),
];
/// Exceptions whose arm has stopped, with where the stop is recorded. [`check_cloud_train_rows`]
/// refuses them after every other check, so a manifest that fails for another reason still names
/// that reason. Owner ruling 2026-11-19 "Refuse it"
/// (`AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-after-attribution.md`).
pub const STOPPED_EXCEPTIONS: &[(&str, &str)] = &[(
    J5_EXCEPTION_ID,
    "the J5 quick arm stopped at its smoke step 2: ledger/job-model-j5-quick-2026-11-19.jsonl kind job-model-j5-quick-smoke-verdict",
)];
/// The Lappi-D r1 forge exception (Fable's ruling of 2026-12-04, D5); named, not in force, see
/// [`NAMED_NOT_IN_FORCE`].
pub const FORGE_R1_EXCEPTION_ID: &str = "EXC-2026-12-04-LAPPI-D-R1-FORGE-TRAIN-ROWS";
/// Exceptions a registration names that are not in force: (id, registration, what puts it in force).
/// [`check_cloud_train_rows`] refuses each before any other check. A closed table compiled apart from
/// [`BOUND_EXCEPTIONS`], never a parameter: putting an entry in force is a new ruling, never a flag.
pub const NAMED_NOT_IN_FORCE: &[(&str, &str, &str)] = &[(
    FORGE_R1_EXCEPTION_ID,
    "campaign/lappi-d-r1-preregistered.draft.json",
    "the owner's explicit line naming this id, with a security-impact statement (Fable's ruling of \
     2026-12-04, D5), then an in-force amendment committed alone that moves it into BOUND_EXCEPTIONS",
)];
/// The export format the exception admits.
pub const J5_EXPORT_FORMAT: &str = "qd-j5-colab-rows.v1";
/// The pool pin: sha256 of the pool-v2 `agreed/rows.jsonl` the exception covers
/// (`rows.train_real.rows_sha256` of the J5 registration).
pub const J5_AGREED_ROWS_SHA256: &str =
    "4168c44e386ac3c4cd5c218d37193ecd9dc1c9866770a48868b0d525e31b0148";
/// The four v1 families retained as a legacy constant; active checks resolve allowed families
/// from the shared [`SlotContract`] manifest via [`bound_exception_contract`] and
/// [`check_vani_families_for_contract`].
pub const J5_FAMILIES: [&str; 4] = [
    "career.jd_role_fit",
    "career.jd_sponsorship",
    "career.jd_work_mode",
    "career.jd_seniority",
];

/// Return the bound slot-contract ID for a registered cloud-train-rows exception. Existing v1
/// exceptions stay strictly pinned to `v1-4slot`; adding a five-slot cloud exception requires a
/// new entry in [`BOUND_EXCEPTIONS`] bound to `v2-5slot`.
pub fn bound_exception_contract(exception: &str) -> Result<&'static SlotContract, String> {
    match exception {
        J5_EXCEPTION_ID | QUICK2_EXCEPTION_ID => contract_by_id(CONTRACT_V1_4SLOT),
        other => Err(format!("exception {other:?} has no bound slot contract")),
    }
}

/// Resolve the [`SlotContract`] declared by an export manifest (`slot_contract` defaults to
/// `v1-4slot` when absent; unknown IDs or mismatched `fixture_version` fail closed).
pub fn resolve_manifest_contract(manifest: &Value) -> Result<&'static SlotContract, String> {
    let contract = match manifest.get("slot_contract") {
        None | Some(Value::Null) => default_v1(),
        Some(Value::String(id)) => contract_by_id(id)?,
        Some(_) => return Err("the export manifest's slot_contract is not a string".into()),
    };
    if let Some(fv) = manifest.get("fixture_version") {
        let Some(ver) = fv.as_u64() else {
            return Err("the export manifest's fixture_version is not an integer".into());
        };
        if ver != contract.fixture_version {
            return Err(format!(
                "the export manifest's fixture_version is {ver}, but slot_contract {:?} pins {}",
                contract.contract_id, contract.fixture_version
            ));
        }
    }
    Ok(contract)
}

/// Verify that every Vani row's `family_id` belongs to `contract`. Fails closed naming the
/// unexpected families and active contract ID.
pub fn check_vani_families_for_contract(
    contract: &SlotContract,
    rows: &[VaniRow],
) -> Result<(), String> {
    let other: Vec<&str> = rows
        .iter()
        .filter(|r| !contract.contains_family(&r.family_id))
        .map(|r| r.id.as_str())
        .collect();
    if !other.is_empty() {
        return Err(format!(
            "{} vani rows outside slot contract {:?} career.jd families (kb_match and every other family stay on the Mac), first {:?}",
            other.len(),
            contract.contract_id,
            &other[..other.len().min(SAMPLE_IDS)]
        ));
    }
    Ok(())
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

/// A licence id with `_` and spaces read as `-`, lower-cased and trimmed.
fn licence_key(raw: &str) -> String {
    raw.trim()
        .to_lowercase()
        .chars()
        .map(|c| {
            if c == '_' || c.is_whitespace() {
                '-'
            } else {
                c
            }
        })
        .collect()
}

pub fn is_share_alike(licence_id: &str) -> bool {
    licence_key(licence_id).contains(SHARE_ALIKE_MARKER)
}

pub fn is_research_only(licence_id: &str) -> bool {
    licence_key(licence_id).contains(RESEARCH_ONLY_MARKER)
}

/// True when a licence id is restricted to private adapters (mirrors
/// `qd_data.licences.private_only_reason`).
pub fn is_private_only_licence(licence_id: &str) -> bool {
    is_share_alike(licence_id) || is_research_only(licence_id)
}

/// True when a licence id is `synthetic-by-rule`, which requires explicit human opt-in.
pub fn is_synthetic_by_rule_licence(licence_id: &str) -> bool {
    licence_key(licence_id) == SYNTHETIC_BY_RULE_MARKER
}

pub fn is_known_domain(domain: &str) -> bool {
    KNOWN_DOMAINS.contains(&domain.trim())
}

pub fn is_known_provenance(provenance: &str) -> bool {
    KNOWN_PROVENANCES.contains(&provenance.trim())
}

pub fn is_disallowed_domain(domain: &str) -> bool {
    !DEFAULT_ALLOWED_DOMAINS.contains(&domain.trim())
}

pub fn is_disallowed_provenance(provenance: &str) -> bool {
    !DEFAULT_ALLOWED_PROVENANCES.contains(&provenance.trim())
}

pub fn is_unverified_synthetic_provenance(provenance: &str) -> bool {
    UNVERIFIED_SYNTHETIC_PROVENANCES.contains(&provenance.trim())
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

/// What a pool holds that a public adapter or a cloud run may not.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Findings {
    pub rows: u64,
    pub share_alike: Tally,
    pub research_only: Tally,
    pub vani_agreed: Tally,
    pub disallowed_domain: Tally,
    pub disallowed_provenance: Tally,
    pub missing_metadata: Tally,
}

impl Findings {
    /// True when a public adapter may not be trained on this pool.
    pub fn restricted_for_public(&self) -> bool {
        self.share_alike.count + self.research_only.count + self.vani_agreed.count > 0
    }

    /// True when any row violated default audit domain/provenance gates or lacked metadata.
    pub fn has_domain_or_provenance_violation(&self) -> bool {
        self.disallowed_domain.count
            + self.disallowed_provenance.count
            + self.missing_metadata.count
            > 0
    }

    fn describe(&self) -> String {
        format!(
            "{} share-alike (BY-SA) {:?}, {} research-only {:?}, {} vani-agreed {:?}, of {} rows",
            self.share_alike.count,
            self.share_alike.sample,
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

/// Scan a train manifest (`Manifest.to_json()`): every entry's `source_id`, `source` and
/// `licence_id`, and the `licence_histogram` keys with a non-zero count. A manifest with no
/// `entries` array, no entry, or an entry that is not an object with a string `licence_id` and
/// `source_id` cannot be scanned and is refused: a row the scan skipped is a row it did not clear.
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
        rows: u64::try_from(entries.len())
            .map_err(|_| PolicyError("entry count overflows".into()))?,
        ..Findings::default()
    };
    let admitted_sources: std::collections::BTreeSet<&str> = doc
        .get("admitted_sources_by_human")
        .and_then(Value::as_object)
        .map(|obj| {
            obj.iter()
                .filter_map(|(k, v)| {
                    v.as_str()
                        .filter(|s| !s.trim().is_empty())
                        .map(|_| k.as_str())
                })
                .collect()
        })
        .unwrap_or_default();
    for (i, entry) in entries.iter().enumerate() {
        let (Some(source), Some(licence)) = (
            str_field(entry, "source_id"),
            str_field(entry, "licence_id"),
        ) else {
            return Err(PolicyError(format!(
                "entry {i} has no string source_id and licence_id; a row that cannot be read is not a row that was cleared"
            )));
        };
        let id = str_field(entry, "row_id").map_or_else(|| format!("#{i}"), str::to_owned);
        if is_share_alike(licence) {
            found.share_alike.add(&id);
        }
        if is_research_only(licence) {
            found.research_only.add(&id);
        }
        let named_source = str_field(entry, "source");
        if entry_is_vani_agreed(source, licence, named_source) {
            found.vani_agreed.add(&id);
        }
        let source_opted_in = admitted_sources.contains(source);
        match str_field(entry, "domain").map(str::trim) {
            Some(d) if !d.is_empty() => {
                if !is_known_domain(d) || (is_disallowed_domain(d) && !source_opted_in) {
                    found.disallowed_domain.add(&id);
                }
            }
            _ => found.missing_metadata.add(&id),
        }
        match str_field(entry, "provenance").map(str::trim) {
            Some(p) if !p.is_empty() => {
                if !is_known_provenance(p) || (is_disallowed_provenance(p) && !source_opted_in) {
                    found.disallowed_provenance.add(&id);
                }
            }
            _ => found.missing_metadata.add(&id),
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
                found
                    .share_alike
                    .add(&format!("licence_histogram[{licence}]"));
            }
            if is_research_only(licence) && found.research_only.count == 0 {
                found
                    .research_only
                    .add(&format!("licence_histogram[{licence}]"));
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
            "adapter_visibility is public and the pool holds no BY-SA, research-only or vani-agreed row ({} rows)",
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
/// [`STOPPED_EXCEPTIONS`]; only tests pass another). An exception in [`NAMED_NOT_IN_FORCE`] is
/// refused first, and that table is not a parameter. Every failure is an `Err` naming what failed,
/// never a row's text.
pub fn check_cloud_train_rows(
    exception: &str,
    rows: &[VaniRow],
    manifest: Option<&Value>,
    pool_pin: &str,
    stopped: &[(&str, &str)],
) -> Result<String, String> {
    if let Some((_, registration, needs)) = NAMED_NOT_IN_FORCE
        .iter()
        .find(|(id, _, _)| *id == exception)
    {
        return Err(format!(
            "exception {exception} is named, not in force (registration {registration}): it admits nothing \
             until {needs}. Held-out, val and owner labels never leave the Mac under any exception."
        ));
    }
    let Some((_, registration)) = BOUND_EXCEPTIONS.iter().find(|(id, _)| *id == exception) else {
        let ids: Vec<&str> = BOUND_EXCEPTIONS.iter().map(|(id, _)| *id).collect();
        return Err(format!(
            "run target names exception {exception:?}; the bound exceptions are {ids:?}"
        ));
    };
    let Some(manifest) = manifest else {
        return Err(
            "a cloud-train-rows run needs its export manifest (--manifest); none was given".into(),
        );
    };
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(str::to_owned);
    let expect = |key: &str, want: &str| match text(manifest, key) {
        Some(got) if got == want => Ok(()),
        Some(got) => Err(format!(
            "the export manifest's {key} is {got:?}, not {want:?}"
        )),
        None => Err(format!("the export manifest states no string {key}")),
    };
    expect("format", J5_EXPORT_FORMAT)?;
    expect("exception", exception)?;
    expect("registration", registration)?;
    let hex64 = |s: &str| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    if !text(manifest, "registration_sha256").is_some_and(|s| hex64(&s)) {
        return Err("the export manifest states no lowercase sha256 registration_sha256".into());
    }
    expect("rows_scope", "train")?;
    expect("split", "train")?;
    expect(
        "run_target",
        &format!("{CLOUD_TRAIN_ROWS_PREFIX}{exception}"),
    )?;
    if manifest.get("redacted") != Some(&Value::Bool(true)) {
        return Err("the export manifest does not state redacted: true".into());
    }
    match manifest
        .pointer("/pins/agreed_rows_sha256")
        .and_then(Value::as_str)
    {
        Some(got) if got == pool_pin => {}
        Some(got) => {
            return Err(format!(
                "the export manifest's agreed_rows_sha256 pin is {got}, not the pool pin {pool_pin}"
            ));
        }
        None => return Err("the export manifest states no pins.agreed_rows_sha256".into()),
    }
    let sub: Vec<&str> = rows
        .iter()
        .filter(|r| !r.exact_source)
        .map(|r| r.id.as_str())
        .collect();
    if !sub.is_empty() {
        return Err(format!(
            "{} vani rows whose source is not exactly {VANI_AGREED_SOURCE} (a sub-source is a single-reader pool), first {:?}",
            sub.len(),
            &sub[..sub.len().min(SAMPLE_IDS)]
        ));
    }
    let bound_contract = bound_exception_contract(exception)?;
    let manifest_contract = resolve_manifest_contract(manifest)?;
    if manifest_contract.contract_id != bound_contract.contract_id {
        return Err(format!(
            "the export manifest declares slot_contract {:?}, but exception {exception} is bound to {:?}",
            manifest_contract.contract_id, bound_contract.contract_id
        ));
    }
    check_vani_families_for_contract(bound_contract, rows)?;
    if let Some((_, why)) = stopped.iter().find(|(id, _)| *id == exception) {
        return Err(format!(
            "exception {exception} is stopped ({why}); a stopped exception admits nothing"
        ));
    }
    Ok(format!(
        "{} vani-agreed rows, every one exactly {VANI_AGREED_SOURCE} in a {} career.jd family, under {exception} \
         (train, redacted, {J5_EXPORT_FORMAT}, pool pin {pool_pin})",
        rows.len(),
        bound_contract.contract_id
    ))
}

/// Ruling 12: real Vani rows never leave the Mac. `target` is `None` when the run did not say
/// where it trains, which is read as not-Mac: unproven is refused.
///
/// This is the count-only form: it knows nothing of the rows' sources or the export manifest, so
/// it refuses [`RunTarget::CloudTrainRows`] outright. A run on the exception goes through
/// [`check_cloud_train_rows`], which is given the evidence the exception needs.
pub fn check_run_target(
    vani_agreed_rows: u64,
    target: Option<RunTarget>,
) -> Result<String, String> {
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

// ---------------------------------------------------------------------------------------------
// Shared training policy contract and profile evaluation

/// Supported schema version of the checked-in training policy contract.
pub const POLICY_SCHEMA_VERSION: u32 = 1;

/// Default relative path (from repository root) of the checked-in policy contract.
pub const DEFAULT_POLICY_REL_PATH: &str = "docs/training-policy.json";

/// Maximum policy file size accepted (16 MiB).
const MAX_POLICY_BYTES: u64 = 16 << 20;

/// Closed set of valid task domains in the policy contract.
pub const POLICY_KNOWN_DOMAINS: &[&str] = &[
    "code_audit",
    "security",
    "general_chat",
    "knowledge_qa",
    "intent_routing",
    "career_triage",
];

/// Closed set of valid synthetic-provenance classes in the policy contract.
pub const POLICY_KNOWN_PROVENANCES: &[&str] = &[
    "human_verified",
    "mutation_verified",
    "rule_synthetic",
    "llm_synthetic_unverified",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceClassification {
    pub domain: String,
    pub provenance: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingProfile {
    pub description: String,
    pub visibility: Visibility,
    pub allowed_domains: BTreeSet<String>,
    pub allowed_provenances: BTreeSet<String>,
    pub visibility_restricted_licences: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyContract {
    pub schema_version: u32,
    pub sha256: String,
    pub sources: BTreeMap<String, SourceClassification>,
    pub profiles: BTreeMap<String, TrainingProfile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPolicyContract {
    schema_version: u32,
    sources: BTreeMap<String, RawSourceClassification>,
    profiles: BTreeMap<String, RawTrainingProfile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSourceClassification {
    domain: String,
    provenance: String,
    #[serde(default)]
    #[allow(dead_code)]
    notes: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTrainingProfile {
    description: String,
    visibility: String,
    allowed_domains: Vec<String>,
    allowed_provenances: Vec<String>,
    visibility_restricted_licences: Vec<String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn parse_visibility_str(raw: &str, context: &str) -> Result<Visibility, PolicyError> {
    match raw {
        "public" => Ok(Visibility::Public),
        "private" => Ok(Visibility::Private),
        other => Err(PolicyError(format!(
            "{context}: visibility must be \"public\" or \"private\", got {other:?}"
        ))),
    }
}

impl PolicyContract {
    /// Parse and strictly verify a training policy JSON contract from raw bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let raw: RawPolicyContract = serde_json::from_slice(bytes)
            .map_err(|e| PolicyError(format!("malformed training policy JSON: {e}")))?;
        if raw.schema_version != POLICY_SCHEMA_VERSION {
            return Err(PolicyError(format!(
                "unsupported training policy schema_version {}; expected {POLICY_SCHEMA_VERSION}",
                raw.schema_version
            )));
        }
        if raw.sources.is_empty() {
            return Err(PolicyError(
                "training policy contract has no sources".into(),
            ));
        }
        if raw.profiles.is_empty() {
            return Err(PolicyError(
                "training policy contract has no profiles".into(),
            ));
        }

        let mut sources = BTreeMap::new();
        for (source_id, entry) in raw.sources {
            if source_id.trim().is_empty() {
                return Err(PolicyError(
                    "training policy contract contains an empty source_id".into(),
                ));
            }
            if !POLICY_KNOWN_DOMAINS.contains(&entry.domain.as_str()) {
                return Err(PolicyError(format!(
                    "source {source_id:?} has unknown domain {:?}; known: {POLICY_KNOWN_DOMAINS:?}",
                    entry.domain
                )));
            }
            if !POLICY_KNOWN_PROVENANCES.contains(&entry.provenance.as_str()) {
                return Err(PolicyError(format!(
                    "source {source_id:?} has unknown provenance {:?}; known: {POLICY_KNOWN_PROVENANCES:?}",
                    entry.provenance
                )));
            }
            sources.insert(
                source_id,
                SourceClassification {
                    domain: entry.domain,
                    provenance: entry.provenance,
                },
            );
        }

        let mut profiles = BTreeMap::new();
        for (profile_name, p) in raw.profiles {
            if profile_name.trim().is_empty() {
                return Err(PolicyError(
                    "training policy contract contains an empty profile name".into(),
                ));
            }
            if p.description.trim().is_empty() {
                return Err(PolicyError(format!(
                    "profile {profile_name:?} must have a non-empty description"
                )));
            }
            let visibility =
                parse_visibility_str(&p.visibility, &format!("profile {profile_name:?}"))?;
            if p.allowed_domains.is_empty() {
                return Err(PolicyError(format!(
                    "profile {profile_name:?} has empty allowed_domains"
                )));
            }
            let mut allowed_domains = BTreeSet::new();
            for d in p.allowed_domains {
                if !POLICY_KNOWN_DOMAINS.contains(&d.as_str()) {
                    return Err(PolicyError(format!(
                        "profile {profile_name:?} names unknown allowed_domain {d:?}; known: {POLICY_KNOWN_DOMAINS:?}"
                    )));
                }
                allowed_domains.insert(d);
            }
            if p.allowed_provenances.is_empty() {
                return Err(PolicyError(format!(
                    "profile {profile_name:?} has empty allowed_provenances"
                )));
            }
            let mut allowed_provenances = BTreeSet::new();
            for prov in p.allowed_provenances {
                if !POLICY_KNOWN_PROVENANCES.contains(&prov.as_str()) {
                    return Err(PolicyError(format!(
                        "profile {profile_name:?} names unknown allowed_provenance {prov:?}; known: {POLICY_KNOWN_PROVENANCES:?}"
                    )));
                }
                allowed_provenances.insert(prov);
            }
            let mut visibility_restricted_licences = BTreeSet::new();
            for lic in p.visibility_restricted_licences {
                let key = licence_key(&lic);
                if key.is_empty() {
                    return Err(PolicyError(format!(
                        "profile {profile_name:?} contains an empty licence in visibility_restricted_licences"
                    )));
                }
                visibility_restricted_licences.insert(key);
            }
            profiles.insert(
                profile_name,
                TrainingProfile {
                    description: p.description,
                    visibility,
                    allowed_domains,
                    allowed_provenances,
                    visibility_restricted_licences,
                },
            );
        }

        Ok(PolicyContract {
            schema_version: raw.schema_version,
            sha256: sha256_hex(bytes),
            sources,
            profiles,
        })
    }

    /// Load and validate a training policy JSON file from disk.
    pub fn load(path: &Path) -> Result<Self, PolicyError> {
        let md = std::fs::metadata(path)
            .map_err(|e| PolicyError(format!("cannot stat {}: {e}", path.display())))?;
        if md.len() > MAX_POLICY_BYTES {
            return Err(PolicyError(format!(
                "{} is {} bytes; the bound is {MAX_POLICY_BYTES}",
                path.display(),
                md.len()
            )));
        }
        let bytes = std::fs::read(path)
            .map_err(|e| PolicyError(format!("cannot read {}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }
}

/// Violations found when evaluating a manifest against a named training profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileFindings {
    pub profile: String,
    pub policy_sha256: String,
    pub effective_visibility: Visibility,
    pub rows: u64,
    pub unregistered_sources: Tally,
    pub disallowed_domains: Tally,
    pub disallowed_provenances: Tally,
    pub restricted_licences: Tally,
}

impl ProfileFindings {
    pub fn total_violations(&self) -> u64 {
        self.unregistered_sources.count
            + self.disallowed_domains.count
            + self.disallowed_provenances.count
            + self.restricted_licences.count
    }

    pub fn is_clean(&self) -> bool {
        self.total_violations() == 0
    }

    pub fn sample_ids(&self) -> Vec<String> {
        let mut out = Vec::new();
        for sample in [
            &self.unregistered_sources.sample,
            &self.disallowed_domains.sample,
            &self.disallowed_provenances.sample,
            &self.restricted_licences.sample,
        ] {
            for id in sample {
                if out.len() >= SAMPLE_IDS {
                    return out;
                }
                out.push(id.clone());
            }
        }
        out
    }

    pub fn describe(&self) -> String {
        if self.is_clean() {
            format!(
                "profile {:?} (policy sha256 {}, visibility {:?}) cleared all {} rows",
                self.profile, self.policy_sha256, self.effective_visibility, self.rows
            )
        } else {
            format!(
                "profile {:?} (policy sha256 {}, visibility {:?}) rejected {} violation(s) across {} rows: \
                 {} unregistered_sources {:?}, {} disallowed_domains {:?}, \
                 {} disallowed_provenances {:?}, {} restricted_licences {:?}",
                self.profile,
                self.policy_sha256,
                self.effective_visibility,
                self.total_violations(),
                self.rows,
                self.unregistered_sources.count,
                self.unregistered_sources.sample,
                self.disallowed_domains.count,
                self.disallowed_domains.sample,
                self.disallowed_provenances.count,
                self.disallowed_provenances.sample,
                self.restricted_licences.count,
                self.restricted_licences.sample,
            )
        }
    }
}

fn is_restricted_licence_for_profile(profile: &TrainingProfile, licence: &str) -> bool {
    let key = licence_key(licence);
    profile.visibility_restricted_licences.contains(&key)
        || is_share_alike(licence)
        || is_research_only(licence)
        || is_vani_agreed(licence)
}

/// Evaluate every entry of a train manifest JSON object against `profile_name` in `contract`.
///
/// Fails closed on:
/// - empty or unknown `profile_name`
/// - `training_profile` in `doc` disagreeing with `profile_name`
/// - `training_policy_sha256` in `doc` disagreeing with `contract.sha256`
/// - missing/empty `entries` or any entry lacking string `source_id` and `licence_id`
/// - unregistered `source_id`, disallowed domain, disallowed provenance, or visibility-restricted
///   licence (including in `licence_histogram`).
pub fn evaluate_manifest_profile(
    contract: &PolicyContract,
    profile_name: &str,
    doc: &Value,
    extra_visibility: Option<Visibility>,
) -> Result<ProfileFindings, PolicyError> {
    if profile_name.trim().is_empty() {
        return Err(PolicyError("training profile name is empty".into()));
    }
    let Some(profile) = contract.profiles.get(profile_name) else {
        let known: Vec<&str> = contract.profiles.keys().map(String::as_str).collect();
        return Err(PolicyError(format!(
            "unknown training profile {profile_name:?}; known profiles: {known:?}"
        )));
    };

    if let Some(recorded_profile) = doc.get("training_profile").filter(|v| !v.is_null()) {
        match recorded_profile.as_str() {
            Some(s) if s == profile_name => {}
            Some(s) => {
                return Err(PolicyError(format!(
                    "manifest records training_profile {s:?}, which disagrees with requested profile {profile_name:?}"
                )));
            }
            None => {
                return Err(PolicyError(format!(
                    "manifest training_profile must be a string, got {recorded_profile}"
                )));
            }
        }
    }

    if let Some(recorded_sha) = doc.get("training_policy_sha256").filter(|v| !v.is_null()) {
        match recorded_sha.as_str() {
            Some(s) if s == contract.sha256 => {}
            Some(s) => {
                return Err(PolicyError(format!(
                    "manifest records training_policy_sha256 {s:?}, which does not match policy contract sha256 {:?}",
                    contract.sha256
                )));
            }
            None => {
                return Err(PolicyError(format!(
                    "manifest training_policy_sha256 must be a string, got {recorded_sha}"
                )));
            }
        }
    }

    let manifest_vis = parse_visibility(doc.get("adapter_visibility"))?;
    let effective_visibility = if profile.visibility == Visibility::Private
        && manifest_vis == Visibility::Private
        && extra_visibility.unwrap_or(Visibility::Private) == Visibility::Private
    {
        Visibility::Private
    } else {
        Visibility::Public
    };

    let entries = doc
        .get("entries")
        .and_then(Value::as_array)
        .ok_or_else(|| PolicyError("the manifest has no entries array to scan".into()))?;
    if entries.is_empty() {
        return Err(PolicyError(
            "the manifest has no entries: a pool of nothing names nothing to clear".into(),
        ));
    }

    let mut findings = ProfileFindings {
        profile: profile_name.to_owned(),
        policy_sha256: contract.sha256.clone(),
        effective_visibility,
        rows: u64::try_from(entries.len())
            .map_err(|_| PolicyError("entry count overflows".into()))?,
        unregistered_sources: Tally::default(),
        disallowed_domains: Tally::default(),
        disallowed_provenances: Tally::default(),
        restricted_licences: Tally::default(),
    };

    let mut seen_restricted_keys: BTreeSet<String> = BTreeSet::new();
    for (i, entry) in entries.iter().enumerate() {
        let (Some(source), Some(licence)) = (
            str_field(entry, "source_id"),
            str_field(entry, "licence_id"),
        ) else {
            return Err(PolicyError(format!(
                "entry {i} has no string source_id and licence_id; a row that cannot be read is not a row that was cleared"
            )));
        };
        let id = str_field(entry, "row_id").map_or_else(|| format!("#{i}"), str::to_owned);
        match contract.sources.get(source) {
            None => {
                findings
                    .unregistered_sources
                    .add(&format!("{id}({source})"));
            }
            Some(cls) => {
                if !profile.allowed_domains.contains(&cls.domain) {
                    findings
                        .disallowed_domains
                        .add(&format!("{id}({source}:{})", cls.domain));
                }
                if !profile.allowed_provenances.contains(&cls.provenance) {
                    findings
                        .disallowed_provenances
                        .add(&format!("{id}({source}:{})", cls.provenance));
                }
            }
        }
        if effective_visibility == Visibility::Public {
            let named_source = str_field(entry, "source");
            if is_restricted_licence_for_profile(profile, licence)
                || is_vani_agreed(source)
                || named_source.is_some_and(is_vani_agreed)
            {
                seen_restricted_keys.insert(licence_key(licence));
                findings
                    .restricted_licences
                    .add(&format!("{id}({licence})"));
            }
        }
    }

    if effective_visibility == Visibility::Public
        && let Some(hist) = doc.get("licence_histogram").and_then(Value::as_object)
    {
        for (licence, n) in hist {
            let nonzero = n.as_u64().is_none_or(|n| n > 0);
            if !nonzero {
                continue;
            }
            let key = licence_key(licence);
            if is_restricted_licence_for_profile(profile, licence)
                && !seen_restricted_keys.contains(&key)
            {
                findings
                    .restricted_licences
                    .add(&format!("licence_histogram[{licence}]"));
            }
        }
    }

    Ok(findings)
}
