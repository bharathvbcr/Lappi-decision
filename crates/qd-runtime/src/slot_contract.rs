//! Shared versioned slot-contract manifest for `career.jd_triage`.
//!
//! Reads `fixtures/caller/career-jd-slot-contracts.json` once and exposes typed contract lookups
//! (`v1-4slot` / `fixture_version = 2` and `v2-5slot` / `fixture_version = 3`) across `qd-runtime`,
//! `qd-prep`, `qd-preflight`, `qd-heads`, and `qd-span-extract`.
//!
//! Keeping every crate and Python script driven from this one manifest prevents silent slot drops
//! and keeps pinned v1 four-slot artifacts byte-identical while enabling five-slot v2 runs.

use std::sync::OnceLock;

use serde::Deserialize;

/// The pinned four-slot v1 contract ID (`fixture_version = 2`).
pub const CONTRACT_V1_4SLOT: &str = "v1-4slot";
/// The five-slot v2 contract ID (`fixture_version = 3`, adds `career.jd_domain_fit`).
pub const CONTRACT_V2_5SLOT: &str = "v2-5slot";

/// Pinned SHA-256 of `fixtures/caller/career-jd-triage-fixture.json` (`fixture_version = 2`).
pub const FIXTURE_V2_SHA256: &str =
    "0cf04ad791d67fb04bf4e1c5be9b3206f61cf356dddf0a3054c9a8b5a13be47d";
/// Pinned SHA-256 of `fixtures/caller/career-jd-triage-fixture-v3.json` (`fixture_version = 3`).
pub const FIXTURE_V3_SHA256: &str =
    "620c68db5e700a76b4400d14833a964dc97f1ff8d6879ee2fd9245dbf935b5d4";

/// Raw bytes of the shared slot-contract manifest.
pub const MANIFEST_JSON: &str =
    include_str!("../../../fixtures/caller/career-jd-slot-contracts.json");

const EXPECTED_SCHEMA: &str = "qd-career-slot-contracts.v1";

/// One slot entry in a career.jd_triage slot contract.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct SlotEntry {
    pub family: String,
    pub slot: String,
    pub option_count: usize,
    pub probe_rows: usize,
    pub requires_prompt_hash: bool,
}

/// One versioned slot contract (`v1-4slot` or `v2-5slot`).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct SlotContract {
    pub contract_id: String,
    pub fixture_version: u64,
    pub fixture_file: String,
    pub fixture_sha256: String,
    pub slots: Vec<SlotEntry>,
}

/// The parsed `fixtures/caller/career-jd-slot-contracts.json` manifest.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct SlotContractManifest {
    pub schema: String,
    pub default_contract: String,
    pub contracts: Vec<SlotContract>,
}

impl SlotContractManifest {
    /// Whether `slot` belongs to any registered slot contract.
    pub fn contains_slot(&self, slot: &str) -> bool {
        self.contracts.iter().any(|c| c.contains_slot(slot))
    }
}

impl SlotContract {
    /// Ordered family IDs (e.g. `career.jd_role_fit`, ...).
    pub fn families(&self) -> Vec<&str> {
        self.slots.iter().map(|s| s.family.as_str()).collect()
    }

    /// Ordered slot names (e.g. `role_fit`, ...).
    pub fn slot_names(&self) -> Vec<&str> {
        self.slots.iter().map(|s| s.slot.as_str()).collect()
    }

    /// Option counts per slot, in contract order.
    pub fn option_counts(&self) -> Vec<usize> {
        self.slots.iter().map(|s| s.option_count).collect()
    }

    /// Probe row counts per slot (options + reserved row), in contract order.
    pub fn probe_rows(&self) -> Vec<usize> {
        self.slots.iter().map(|s| s.probe_rows).collect()
    }

    /// Whether `slot` is part of this contract.
    pub fn contains_slot(&self, slot: &str) -> bool {
        self.slots.iter().any(|s| s.slot == slot)
    }

    /// Whether `family` is part of this contract.
    pub fn contains_family(&self, family: &str) -> bool {
        self.slots.iter().any(|s| s.family == family)
    }

    /// Look up a slot entry by slot name.
    pub fn entry_by_slot(&self, slot: &str) -> Option<&SlotEntry> {
        self.slots.iter().find(|s| s.slot == slot)
    }

    /// Look up a slot entry by family ID.
    pub fn entry_by_family(&self, family: &str) -> Option<&SlotEntry> {
        self.slots.iter().find(|s| s.family == family)
    }

    /// Resolve the slot name for `family`, failing closed if `family` is outside this contract.
    pub fn slot_of_family(&self, family: &str) -> Result<&str, String> {
        self.entry_by_family(family)
            .map(|e| e.slot.as_str())
            .ok_or_else(|| {
                format!(
                    "family {family:?} is outside active slot contract {:?}",
                    self.contract_id
                )
            })
    }

    /// Resolve the family ID for `slot`, failing closed if `slot` is outside this contract.
    pub fn family_of_slot(&self, slot: &str) -> Result<&str, String> {
        self.entry_by_slot(slot)
            .map(|e| e.family.as_str())
            .ok_or_else(|| {
                format!(
                    "slot {slot:?} is outside active slot contract {:?}",
                    self.contract_id
                )
            })
    }

    /// Whether `slot` requires a matching `prompt_hash` when binding a choice head.
    pub fn requires_prompt_hash(&self, slot: &str) -> bool {
        self.entry_by_slot(slot)
            .is_some_and(|e| e.requires_prompt_hash)
    }
}

fn load_manifest() -> &'static SlotContractManifest {
    static MANIFEST: OnceLock<SlotContractManifest> = OnceLock::new();
    MANIFEST.get_or_init(|| {
        let parsed: SlotContractManifest = serde_json::from_str(MANIFEST_JSON)
            .expect("embedded career-jd-slot-contracts.json must be valid JSON");
        assert_eq!(
            parsed.schema, EXPECTED_SCHEMA,
            "unexpected slot-contract manifest schema"
        );
        assert!(
            !parsed.contracts.is_empty(),
            "slot-contract manifest has no contracts"
        );
        parsed
    })
}

/// The parsed shared manifest.
pub fn manifest() -> &'static SlotContractManifest {
    load_manifest()
}

/// The default v1 four-slot contract (`v1-4slot`, `fixture_version = 2`).
pub fn default_v1() -> &'static SlotContract {
    contract_by_id(CONTRACT_V1_4SLOT).expect("manifest must define v1-4slot")
}

/// The v2 five-slot contract (`v2-5slot`, `fixture_version = 3`).
pub fn v2_five_slot() -> &'static SlotContract {
    contract_by_id(CONTRACT_V2_5SLOT).expect("manifest must define v2-5slot")
}

/// Look up a slot contract by its contract ID (`v1-4slot` or `v2-5slot`).
pub fn contract_by_id(id: &str) -> Result<&'static SlotContract, String> {
    load_manifest()
        .contracts
        .iter()
        .find(|c| c.contract_id == id)
        .ok_or_else(|| {
            let known: Vec<&str> = load_manifest()
                .contracts
                .iter()
                .map(|c| c.contract_id.as_str())
                .collect();
            format!("unknown slot contract {id:?} (expected one of {known:?})")
        })
}

/// Look up a slot contract by its `fixture_version` (`2` or `3`).
pub fn contract_by_fixture_version(version: u64) -> Result<&'static SlotContract, String> {
    load_manifest()
        .contracts
        .iter()
        .find(|c| c.fixture_version == version)
        .ok_or_else(|| {
            let known: Vec<u64> = load_manifest()
                .contracts
                .iter()
                .map(|c| c.fixture_version)
                .collect();
            format!("unknown career fixture_version {version} (expected one of {known:?})")
        })
}

/// Look up a slot contract by its pinned fixture SHA-256 digest.
pub fn contract_by_fixture_sha256(sha: &str) -> Result<&'static SlotContract, String> {
    load_manifest()
        .contracts
        .iter()
        .find(|c| c.fixture_sha256 == sha)
        .ok_or_else(|| format!("fixture sha {sha:?} does not match any registered slot contract"))
}

/// Whether `slot` belongs to any registered `career.jd_triage` slot contract (`v1-4slot` or
/// `v2-5slot`).
pub fn is_registered_slot(slot: &str) -> bool {
    load_manifest()
        .contracts
        .iter()
        .any(|c| c.contains_slot(slot))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{hex, sha256};

    const FIXTURE_V2_BYTES: &[u8] =
        include_bytes!("../../../fixtures/caller/career-jd-triage-fixture.json");
    const FIXTURE_V3_BYTES: &[u8] =
        include_bytes!("../../../fixtures/caller/career-jd-triage-fixture-v3.json");

    #[test]
    fn manifest_pins_match_embedded_fixtures_and_schema() {
        let m = manifest();
        assert_eq!(m.default_contract, CONTRACT_V1_4SLOT);
        assert_eq!(m.contracts.len(), 2);

        let v1 = default_v1();
        assert_eq!(v1.fixture_version, 2);
        assert_eq!(v1.fixture_sha256, FIXTURE_V2_SHA256);
        assert_eq!(hex(&sha256(FIXTURE_V2_BYTES)), v1.fixture_sha256);
        assert_eq!(
            v1.slot_names(),
            vec!["role_fit", "sponsorship", "work_mode", "seniority"]
        );
        assert_eq!(v1.option_counts(), vec![5, 4, 4, 5]);
        assert_eq!(v1.probe_rows(), vec![6, 5, 5, 6]);
        assert!(v1.requires_prompt_hash("role_fit"));
        assert!(!v1.requires_prompt_hash("sponsorship"));
        assert!(!v1.contains_slot("domain_fit"));

        let v2 = v2_five_slot();
        assert_eq!(v2.fixture_version, 3);
        assert_eq!(v2.fixture_sha256, FIXTURE_V3_SHA256);
        assert_eq!(hex(&sha256(FIXTURE_V3_BYTES)), v2.fixture_sha256);
        assert_eq!(
            v2.slot_names(),
            vec![
                "role_fit",
                "sponsorship",
                "work_mode",
                "seniority",
                "domain_fit"
            ]
        );
        assert_eq!(v2.option_counts(), vec![5, 4, 4, 5, 4]);
        assert_eq!(v2.probe_rows(), vec![6, 5, 5, 6, 5]);
        assert!(v2.requires_prompt_hash("role_fit"));
        assert!(v2.requires_prompt_hash("domain_fit"));
        assert!(!v2.requires_prompt_hash("seniority"));
        assert_eq!(
            v2.slot_of_family("career.jd_domain_fit").unwrap(),
            "domain_fit"
        );
        assert!(m.contains_slot("role_fit"));
        assert!(m.contains_slot("domain_fit"));
        assert!(!m.contains_slot("unknown_slot"));
    }

    #[test]
    fn unknown_contract_version_or_slot_fails_closed() {
        assert!(contract_by_id("v9-unknown").is_err());
        assert!(contract_by_fixture_version(1).is_err());
        assert!(contract_by_fixture_sha256("deadbeef").is_err());
        let err = default_v1()
            .slot_of_family("career.jd_domain_fit")
            .unwrap_err();
        assert!(
            err.contains("career.jd_domain_fit") && err.contains("v1-4slot"),
            "{err}"
        );
        let err = v2_five_slot().family_of_slot("sixth_slot").unwrap_err();
        assert!(
            err.contains("sixth_slot") && err.contains("v2-5slot"),
            "{err}"
        );
    }
}
