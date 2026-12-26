//! The qd-metal serve entry for the contract-bound job-choice heads (`v1-4slot` or `v2-5slot`).
//!
//! One prefill produces one posting vector (the tower's final-norm state at the last real
//! token). Each slot head reads that vector at full precision and returns raw unscaled logits
//! paired with its calibration entry's temperature so `calibrate()` applies temperature scaling
//! once. The bind, the dot product and the refusal live in
//! [`qd_runtime::choice_head`]; [`ServedChoices::score`] is what the Metal worker calls from
//! `score_job_slots` and from decode. No int8 or int4 head is accepted.
//!
//! A release that carries these heads has `choice_heads.json` and `choice_heads.f32` next to
//! the weights. A release without them serves letter slots as before.

use std::path::Path;

use qd_runtime::calibration::CalibrationTable;
use qd_runtime::choice_head::{ChoiceHead, SlotScore};
use qd_runtime::kb_match::{KB_MATCH_PROBE_ROWS, KB_MATCH_SLOT, KbMatchHead, score_kb_match};
use qd_runtime::slot_contract::{SlotContract, contract_by_fixture_sha256};

/// `choice_heads.json` in a release directory.
pub const HEADS_JSON: &str = "choice_heads.json";
/// Little-endian f32 weights then bias, one slot after another, in active [`SlotContract`] order.
pub const HEADS_F32: &str = "choice_heads.f32";
/// Optional `kb_match_head.json` in a release directory.
pub const KB_MATCH_HEAD_JSON: &str = "kb_match_head.json";
/// Little-endian f32 weights then bias for `career.kb_match`.
pub const KB_MATCH_HEAD_F32: &str = "kb_match_head.f32";
const HEADS_VERSION: &str = "qd-choice-heads.v1";
const KB_MATCH_HEAD_VERSION: &str = "qd-kb-match-head.v1";

/// The contract-defined choice heads, optional `kb_match` head, and calibration table the worker
/// scores with.
#[derive(Clone, Debug)]
pub struct ServedChoices {
    pub contract: &'static SlotContract,
    pub heads: Vec<ChoiceHead>,
    pub table: CalibrationTable,
    /// The prompt hash the process is serving. Every slot where
    /// `contract.requires_prompt_hash(slot)` is true (`role_fit`, and `domain_fit` under
    /// `v2-5slot`) refuses any other.
    pub prompt_hash: Option<String>,
    /// Optional digest-bound full-precision head for `career.kb_match`.
    pub kb_match: Option<KbMatchHead>,
}

impl ServedChoices {
    /// Whether `slot` is served by this release's active [`SlotContract`].
    pub fn contains_slot(&self, slot: &str) -> bool {
        self.contract.contains_slot(slot) || (self.kb_match.is_some() && slot == KB_MATCH_SLOT)
    }

    /// Raw unscaled slot scores (with each slot's calibration temperature) for one posting vector.
    pub fn score(&self, posting: &[f32]) -> Result<Vec<SlotScore>, String> {
        qd_runtime::choice_head::score_posting_with_contract(
            self.contract,
            &self.heads,
            posting,
            &self.table,
            self.prompt_hash.as_deref(),
        )
    }

    /// Score the `career.kb_match` head against `digest_sha256`, or return `Ok(None)` if this
    /// release carries no `kb_match` head.
    pub fn score_kb_match(
        &self,
        posting: &[f32],
        digest_sha256: &str,
        compact_mode: bool,
    ) -> Result<Option<SlotScore>, String> {
        let Some(head) = &self.kb_match else {
            return Ok(None);
        };
        score_kb_match(head, posting, &self.table, digest_sha256, compact_mode).map(Some)
    }

    /// This slot's raw unscaled logits, when `slot` is in the active [`SlotContract`]. `Ok(None)`
    /// for any other slot name, so letter decode stays in charge of it.
    pub fn slot_logits(
        &self,
        posting: &[f32],
        slot: &str,
        rows: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        if !self.contract.contains_slot(slot) {
            return Ok(None);
        }
        let scores = self.score(posting)?;
        let one = scores
            .into_iter()
            .find(|s| s.slot == slot)
            .ok_or_else(|| format!("no head for {slot}"))?;
        if one.logits.len() != rows {
            return Err(format!(
                "{slot}: the head scored {} rows, the query asked for {rows}",
                one.logits.len()
            ));
        }
        Ok(Some(one.logits))
    }

    fn weight_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for head in &self.heads {
            for w in &head.weight {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            for b in &head.bias {
                bytes.extend_from_slice(&b.to_le_bytes());
            }
        }
        if let Some(kb) = &self.kb_match {
            for w in &kb.weight {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            for b in &kb.bias {
                bytes.extend_from_slice(&b.to_le_bytes());
            }
        }
        bytes
    }

    /// SHA-256 of the f32 weights the identity mixes in when a release carries these heads.
    pub fn weight_digest(&self) -> [u8; 32] {
        qd_runtime::sha256(&self.weight_bytes())
    }
}

/// Score one prefill. `prefill` is the posting vector that prefill kept, `[hidden]`.
pub fn score_prefill(
    heads: &[ChoiceHead],
    prefill: &[f32],
    table: &CalibrationTable,
    prompt_hash: Option<&str>,
) -> Result<Vec<SlotScore>, String> {
    qd_runtime::choice_head::score_posting(heads, prefill, table, prompt_hash)
}

/// Load the release's choice heads. `Ok(None)` when the release has none, so letter serving
/// is unchanged. A file that is present and not full precision, or not bound to the fixture,
/// is an error: the process does not start.
pub fn load(dir: &Path, table: &CalibrationTable) -> Result<Option<ServedChoices>, String> {
    let json_path = dir.join(HEADS_JSON);
    if !json_path.is_file() {
        return Ok(None);
    }
    let text =
        std::fs::read_to_string(&json_path).map_err(|e| format!("{}: {e}", json_path.display()))?;
    let spec: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", json_path.display()))?;
    let version = spec.get("version").and_then(|v| v.as_str());
    if version != Some(HEADS_VERSION) {
        return Err(format!(
            "{}: version is {version:?}, this loader implements {HEADS_VERSION:?}",
            json_path.display()
        ));
    }
    let dtype = spec.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
    if dtype != qd_runtime::choice_head::DTYPE_F32 {
        return Err(format!(
            "choice heads: dtype {dtype:?} is not full precision"
        ));
    }
    let fixture = spec
        .get("fixture_sha256")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let contract =
        contract_by_fixture_sha256(fixture).map_err(|e| format!("{}: {e}", json_path.display()))?;
    let expected_slots = contract.slot_names();
    let expected_rows = contract.probe_rows();
    let hidden =
        spec.get("hidden")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("{}: hidden is missing", json_path.display()))? as usize;
    if hidden == 0 {
        return Err(format!("{}: hidden is 0", json_path.display()));
    }
    let slots = spec
        .get("slots")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{}: slots is missing", json_path.display()))?;
    let got: Vec<&str> = slots.iter().map(|s| s.as_str().unwrap_or("")).collect();
    if got != expected_slots {
        return Err(format!(
            "{}: slots are {got:?}, expected {expected_slots:?} for contract {}",
            json_path.display(),
            contract.contract_id
        ));
    }
    let rows_json = spec
        .get("rows")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{}: rows is missing", json_path.display()))?;
    if rows_json.len() != expected_slots.len() {
        return Err(format!(
            "{}: rows has {}, expected {} for contract {}",
            json_path.display(),
            rows_json.len(),
            expected_slots.len(),
            contract.contract_id
        ));
    }
    let rows: Vec<usize> = rows_json
        .iter()
        .map(|v| v.as_u64().map(|n| n as usize))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("{}: a row count is not an integer", json_path.display()))?;
    if rows != expected_rows {
        return Err(format!(
            "{}: rows are {rows:?}, expected {expected_rows:?} for contract {}",
            json_path.display(),
            contract.contract_id
        ));
    }
    let prompt_hash = spec
        .get("prompt_hash")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let slot_prompt_hashes = spec.get("prompt_hashes").and_then(|v| v.as_object());
    let weight_path = dir.join(HEADS_F32);
    let bytes =
        std::fs::read(&weight_path).map_err(|e| format!("{}: {e}", weight_path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: {} bytes is not a whole number of f32 values",
            weight_path.display(),
            bytes.len()
        ));
    }
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let mut at = 0usize;
    let mut heads = Vec::with_capacity(expected_slots.len());
    for (slot, &n_rows) in expected_slots.iter().zip(&rows) {
        let n_weight = n_rows
            .checked_mul(hidden)
            .ok_or_else(|| format!("{slot}: {n_rows} by {hidden} overflows"))?;
        let n = n_weight + n_rows;
        let end = at + n;
        if end > values.len() {
            return Err(format!(
                "{}: ended at value {at}, {slot} needs {n} more",
                weight_path.display()
            ));
        }
        let weight = values[at..at + n_weight].to_vec();
        let bias = values[at + n_weight..end].to_vec();
        at = end;
        let bound_prompt_hash = if contract.requires_prompt_hash(slot) {
            slot_prompt_hashes
                .and_then(|m| m.get(*slot))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| prompt_hash.clone())
        } else {
            None
        };
        heads.push(ChoiceHead {
            slot: (*slot).to_owned(),
            rows: n_rows,
            hidden,
            weight,
            bias,
            dtype: dtype.to_owned(),
            fixture_sha256: fixture.to_owned(),
            prompt_hash: bound_prompt_hash,
        });
    }
    if at != values.len() {
        return Err(format!(
            "{}: {} values left after the {} heads",
            weight_path.display(),
            values.len() - at,
            expected_slots.len()
        ));
    }
    let kb_match = load_kb_match(dir, table, hidden)?;
    let served = ServedChoices {
        contract,
        heads,
        table: table.clone(),
        prompt_hash,
        kb_match,
    };
    // Bind before the socket listens. A bad fixture, a non-finite weight, a missing
    // prompt_hash on a prompt-hash-bound slot, or a missing per-slot calibration entry refuses
    // the release.
    let zeros = vec![0.0; hidden];
    let _bound = served.score(&zeros)?;
    Ok(Some(served))
}

/// Load optional `kb_match_head.json` + `kb_match_head.f32` beside `choice_heads.json`.
fn load_kb_match(
    dir: &Path,
    table: &CalibrationTable,
    expected_hidden: usize,
) -> Result<Option<KbMatchHead>, String> {
    let json_path = dir.join(KB_MATCH_HEAD_JSON);
    if !json_path.is_file() {
        return Ok(None);
    }
    let text =
        std::fs::read_to_string(&json_path).map_err(|e| format!("{}: {e}", json_path.display()))?;
    let spec: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", json_path.display()))?;
    let version = spec.get("version").and_then(|v| v.as_str());
    if version != Some(KB_MATCH_HEAD_VERSION) {
        return Err(format!(
            "{}: version is {version:?}, expected {KB_MATCH_HEAD_VERSION:?}",
            json_path.display()
        ));
    }
    let dtype = spec.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
    if dtype != qd_runtime::choice_head::DTYPE_F32 {
        return Err(format!(
            "kb_match head: dtype {dtype:?} is not full precision"
        ));
    }
    let hidden =
        spec.get("hidden")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("{}: hidden is missing", json_path.display()))? as usize;
    if hidden != expected_hidden {
        return Err(format!(
            "{}: hidden is {hidden}, expected {expected_hidden}",
            json_path.display()
        ));
    }
    let rows =
        spec.get("rows")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("{}: rows is missing", json_path.display()))? as usize;
    if rows != KB_MATCH_PROBE_ROWS {
        return Err(format!(
            "{}: rows is {rows}, expected {KB_MATCH_PROBE_ROWS}",
            json_path.display()
        ));
    }
    let digest = spec
        .get("digest_sha256")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{}: digest_sha256 is missing", json_path.display()))?;
    let compact_digest = spec
        .get("compact_digest_sha256")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let weight_path = dir.join(KB_MATCH_HEAD_F32);
    let bytes =
        std::fs::read(&weight_path).map_err(|e| format!("{}: {e}", weight_path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: {} bytes is not a whole number of f32 values",
            weight_path.display(),
            bytes.len()
        ));
    }
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let n_weight = rows
        .checked_mul(hidden)
        .ok_or_else(|| format!("{KB_MATCH_SLOT}: {rows} by {hidden} overflows"))?;
    let expected_len = n_weight + rows;
    if values.len() != expected_len {
        return Err(format!(
            "{}: expected {expected_len} f32 values, got {}",
            weight_path.display(),
            values.len()
        ));
    }
    let head = KbMatchHead {
        rows,
        hidden,
        weight: values[..n_weight].to_vec(),
        bias: values[n_weight..].to_vec(),
        dtype: dtype.to_owned(),
        digest_sha256: digest.to_owned(),
        compact_digest_sha256: compact_digest,
    };
    let zeros = vec![0.0; hidden];
    let _bound = score_kb_match(&head, &zeros, table, digest, false)?;
    if let Some(cd) = head.compact_digest_sha256.as_deref() {
        let _bound_compact = score_kb_match(&head, &zeros, table, cd, true)?;
    }
    Ok(Some(head))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qd_runtime::calibration::{CalibrationEntry, CalibrationTable};
    use qd_runtime::choice_head::{DTYPE_F32, FIXTURE_SHA256, SLOTS};

    fn head(slot: &str, rows: usize) -> ChoiceHead {
        ChoiceHead {
            slot: slot.to_owned(),
            rows,
            hidden: 2,
            weight: vec![0.25; rows * 2],
            bias: vec![0.0; rows],
            dtype: DTYPE_F32.to_owned(),
            fixture_sha256: FIXTURE_SHA256.to_owned(),
            prompt_hash: (slot == "role_fit").then(|| "prompt-a".to_owned()),
        }
    }

    #[test]
    fn one_prefill_scores_four_slots_in_full_precision() {
        let heads = vec![
            head("role_fit", 6),
            head("sponsorship", 5),
            head("work_mode", 5),
            head("seniority", 6),
        ];
        let mut table = CalibrationTable::new("job-slots");
        for (slot, temperature) in [
            ("role_fit", 1.5),
            ("sponsorship", 1.1),
            ("work_mode", 1.2),
            ("seniority", 0.7),
        ] {
            table = table.with_slot(slot, CalibrationEntry::new(temperature, 0.2, 0.1));
        }
        let scores = score_prefill(&heads, &[1.0, 1.0], &table, Some("prompt-a")).unwrap();
        assert_eq!(scores.len(), SLOTS.len());
        for (score, slot) in scores.iter().zip(SLOTS) {
            assert_eq!(score.slot, slot);
            assert!(score.temperature.is_finite());
            assert!(score.logits.iter().all(|z| z.is_finite()));
        }
        assert_ne!(scores[0].temperature, scores[3].temperature);
        assert_eq!(scores[0].logits.len(), 6);
        assert_eq!(scores[3].logits.len(), 6);
        assert_eq!(scores[1].logits.len(), 5);
        assert_eq!(scores[2].logits.len(), 5);
    }

    fn table() -> CalibrationTable {
        let mut table = CalibrationTable::new("job-slots");
        for (slot, temperature) in [
            ("role_fit", 1.5),
            ("sponsorship", 1.1),
            ("work_mode", 1.2),
            ("seniority", 0.7),
        ] {
            table = table.with_slot(slot, CalibrationEntry::new(temperature, 0.2, 0.1));
        }
        table
    }

    fn served() -> ServedChoices {
        ServedChoices {
            contract: qd_runtime::slot_contract::default_v1(),
            heads: vec![
                head("role_fit", 6),
                head("sponsorship", 5),
                head("work_mode", 5),
                head("seniority", 6),
            ],
            table: table(),
            prompt_hash: Some("prompt-a".to_owned()),
            kb_match: None,
        }
    }

    /// The posting vector a cache row holds. Not the `[1.0, 1.0]` the free-function test feeds.
    fn posting_vector() -> Vec<f32> {
        vec![0.25, -0.5]
    }

    #[test]
    fn one_prefill_yields_four_full_precision_slot_scores() {
        use qd_runtime::backend::{DecisionBackend, DecodeMode, QueryKind, SlotQuery};

        let posting = posting_vector();
        let backend = crate::backend::start_choice_host(served(), posting.clone()).unwrap();
        let handle = backend
            .prefill("Title: Example\nLocation: \n\nsee the posting")
            .unwrap();
        let mut snapshot = backend.snapshot(&handle).unwrap();
        let features = backend.pooled_features(&snapshot).unwrap();
        assert_eq!(features, posting);

        let scores = backend.score_job_slots(&snapshot).unwrap();
        // The serve log has to show the four scores this prefill produced.
        for score in &scores {
            eprintln!(
                "slot-score {} temperature={} logits={:?}",
                score.slot, score.temperature, score.logits
            );
        }
        assert_eq!(scores.len(), SLOTS.len());
        for (score, slot) in scores.iter().zip(SLOTS) {
            assert_eq!(score.slot, slot);
            assert!(score.temperature.is_finite() && score.temperature > 0.0);
            assert!(score.logits.iter().all(|z| z.is_finite()));
        }
        assert_ne!(scores[0].temperature, scores[3].temperature);
        assert_eq!((scores[0].temperature, scores[3].temperature), (1.5, 0.7));
        assert_eq!(scores[0].logits.len(), 6);
        assert_eq!(scores[3].logits.len(), 6);
        assert_eq!(scores[1].logits.len(), 5);
        assert_eq!(scores[2].logits.len(), 5);
        // Same weights, same vector: raw unscaled logits match across slots with different
        // temperatures, and temperature scaling is applied once in `calibrate()`.
        assert_eq!(scores[0].logits[0], scores[3].logits[0]);
        let raw = (0.25f64 * 0.25 + 0.25 * -0.5) as f32;
        assert!(
            (scores[0].logits[0] - raw).abs() < 1e-6,
            "role_fit logit must be raw unscaled: {} vs {raw}",
            scores[0].logits[0]
        );

        let before = snapshot.state.as_bytes().to_vec();
        let served = served();
        let table = table();
        for (head, score) in served.heads.iter().zip(&scores) {
            let query = SlotQuery {
                slot_name: &score.slot,
                suffix: "\nAnswer:",
                rows: score.logits.len(),
                kind: QueryKind::Letters,
            };
            let logits = backend
                .decode_slot(&mut snapshot, &query, DecodeMode::ReadOnly)
                .unwrap();
            let raw_logits = head.logits(&posting).unwrap();
            assert_eq!(logits.values, raw_logits);
            assert_eq!(logits.values, score.logits);
            assert_eq!(snapshot.state.as_bytes(), before.as_slice());

            let entry = table
                .lookup_named_slot(&score.slot, score.logits.len())
                .unwrap();
            let via_decode =
                qd_runtime::calibration::calibrate(&score.slot, &logits.values, entry).unwrap();
            let via_raw =
                qd_runtime::calibration::calibrate(&score.slot, &raw_logits, entry).unwrap();
            assert_eq!(via_decode, via_raw);
        }
    }

    #[test]
    fn a_release_without_choice_heads_loads_none_and_int8_is_refused() {
        let dir = std::env::temp_dir().join(format!(
            "qd-choice-heads-{}-{}",
            std::process::id(),
            "absent"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(load(&dir, &table()).unwrap().is_none());

        let spec = serde_json::json!({
            "version": "qd-choice-heads.v1",
            "dtype": "int8",
            "fixture_sha256": FIXTURE_SHA256,
            "hidden": 2,
            "prompt_hash": "prompt-a",
            "slots": SLOTS,
            "rows": [6, 5, 5, 6],
        });
        std::fs::write(dir.join(HEADS_JSON), spec.to_string()).unwrap();
        let err = load(&dir, &table()).unwrap_err();
        assert!(err.contains("full precision"), "{err}");

        let spec = serde_json::json!({
            "version": "qd-choice-heads.v1",
            "dtype": "float32",
            "fixture_sha256": FIXTURE_SHA256,
            "hidden": 2,
            "prompt_hash": "prompt-a",
            "slots": SLOTS,
            "rows": [6, 5, 5, 6],
        });
        std::fs::write(dir.join(HEADS_JSON), spec.to_string()).unwrap();
        let heads = served().heads;
        let mut bytes = Vec::new();
        for head in &heads {
            for w in &head.weight {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            for b in &head.bias {
                bytes.extend_from_slice(&b.to_le_bytes());
            }
        }
        std::fs::write(dir.join(HEADS_F32), bytes).unwrap();
        let loaded = load(&dir, &table()).unwrap().unwrap();
        let scores = loaded.score(&posting_vector()).unwrap();
        assert_eq!(scores.len(), 4);
        assert_eq!(scores[0].temperature, 1.5);
        assert_ne!(scores[0].temperature, scores[3].temperature);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn v2_five_slot_manifest_loads_binds_prompt_hash_for_domain_fit_and_scores() {
        let v2 = qd_runtime::slot_contract::v2_five_slot();
        let dir = std::env::temp_dir().join(format!(
            "qd-choice-heads-{}-{}",
            std::process::id(),
            "v2-5slot"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let tbl = table().with_slot(
            "domain_fit",
            CalibrationEntry {
                temperature: 1.3,
                conformal_quantile: 0.25,
                noul_margin: 0.12,
                ..Default::default()
            },
        );
        let rows = v2.probe_rows();
        let hidden = 2usize;
        let mut bytes = Vec::new();
        for &n_rows in &rows {
            for _ in 0..(n_rows * hidden) {
                bytes.extend_from_slice(&0.25f32.to_le_bytes());
            }
            for _ in 0..n_rows {
                bytes.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        std::fs::write(dir.join(HEADS_F32), &bytes).unwrap();

        // Missing prompt_hash fails closed before the socket listens.
        let spec_no_prompt = serde_json::json!({
            "version": "qd-choice-heads.v1",
            "dtype": "float32",
            "fixture_sha256": v2.fixture_sha256,
            "hidden": hidden,
            "slots": v2.slot_names(),
            "rows": rows,
        });
        std::fs::write(dir.join(HEADS_JSON), spec_no_prompt.to_string()).unwrap();
        let err = load(&dir, &tbl).unwrap_err();
        assert!(err.contains("prompt hash"), "{err}");

        // Unknown fixture_sha256 fails closed.
        let spec_bad_fixture = serde_json::json!({
            "version": "qd-choice-heads.v1",
            "dtype": "float32",
            "fixture_sha256": "deadbeef",
            "hidden": hidden,
            "prompt_hash": "prompt-v2",
            "slots": v2.slot_names(),
            "rows": rows,
        });
        std::fs::write(dir.join(HEADS_JSON), spec_bad_fixture.to_string()).unwrap();
        let err = load(&dir, &tbl).unwrap_err();
        assert!(err.contains("fixture sha"), "{err}");

        // Valid v2-5slot manifest loads, attaches prompt_hash to role_fit and domain_fit,
        // and scores all five slots.
        let spec = serde_json::json!({
            "version": "qd-choice-heads.v1",
            "dtype": "float32",
            "fixture_sha256": v2.fixture_sha256,
            "hidden": hidden,
            "prompt_hash": "prompt-v2",
            "slots": v2.slot_names(),
            "rows": rows,
        });
        std::fs::write(dir.join(HEADS_JSON), spec.to_string()).unwrap();
        let mut loaded = load(&dir, &tbl).unwrap().unwrap();
        assert_eq!(loaded.contract.contract_id, "v2-5slot");
        assert!(loaded.contains_slot("domain_fit"));
        assert!(!loaded.contains_slot("unrelated_slot"));
        assert_eq!(loaded.heads.len(), 5);
        assert_eq!(loaded.heads[0].prompt_hash.as_deref(), Some("prompt-v2"));
        assert_eq!(loaded.heads[1].prompt_hash, None);
        assert_eq!(loaded.heads[4].slot, "domain_fit");
        assert_eq!(loaded.heads[4].prompt_hash.as_deref(), Some("prompt-v2"));

        let scores = loaded.score(&posting_vector()).unwrap();
        assert_eq!(scores.len(), 5);
        assert_eq!(scores[4].slot, "domain_fit");
        assert_eq!(scores[4].logits.len(), 5);
        assert_eq!(scores[4].temperature, 1.3);

        let domain_logits = loaded
            .slot_logits(&posting_vector(), "domain_fit", 5)
            .unwrap()
            .unwrap();
        assert_eq!(domain_logits, scores[4].logits);
        assert!(
            loaded
                .slot_logits(&posting_vector(), "unrelated_slot", 5)
                .unwrap()
                .is_none()
        );

        // Mismatched prompt_hash on domain_fit fails closed.
        loaded.heads[4].prompt_hash = Some("wrong-hash".to_owned());
        let err = loaded.score(&posting_vector()).unwrap_err();
        assert!(
            err.contains("domain_fit") && err.contains("prompt hash"),
            "{err}"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn metal_backend_final_hidden_row_supports_registered_route_feature_ood() {
        use std::collections::BTreeMap;

        use qd_runtime::answer::{AnswerContext, answer};
        use qd_runtime::backend::DecisionBackend;
        use qd_runtime::calibration::{
            CalibrationEntry, CalibrationTable, FeatureOodDetector, PrecisionMatrix,
        };
        use qd_runtime::context::Context;
        use qd_runtime::registry::{HeadMatrix, HeadRegistry, RegisteredHead};
        use qd_runtime::render::RenderCaps;
        use qd_runtime::schema::{
            DecisionRequest, HashExpectation, Route, SlotKind, SlotSpec, SlotValue,
        };

        let posting = posting_vector();
        let backend = crate::backend::start_choice_host(served(), posting.clone()).unwrap();
        let handle = backend
            .prefill("Title: Example\n\nsee the posting")
            .unwrap();
        let snapshot = backend.snapshot(&handle).unwrap();
        assert_eq!(
            backend.final_hidden_row(&snapshot).unwrap(),
            Some(posting.clone())
        );

        let req = DecisionRequest {
            schema_version: 1,
            task: "openjev.nli".to_string(),
            route: Route::Registered,
            context: Context::from_bytes(b"Premise: water freezes at 0C.".to_vec()),
            question: "Verdict?".to_string(),
            slots: vec![SlotSpec::Choice {
                name: "verdict".to_string(),
                options: vec!["yes".to_string(), "no".to_string()],
            }],
            expect: HashExpectation::default(),
        };
        let mut head_slots = BTreeMap::new();
        head_slots.insert(
            "verdict".to_string(),
            HeadMatrix {
                // dot([40.0, -40.0], [0.25, -0.5]) = 30.0
                rows: vec![vec![40.0, -40.0], vec![-40.0, 40.0], vec![-40.0, 40.0]],
            },
        );
        let head = RegisteredHead {
            task: "openjev.nli".to_string(),
            head_hash: "metalreghead".to_string(),
            backbone_hash: backend.identity().weight_hash.clone(),
            feature_dim: 2,
            slots: head_slots,
        };
        let mut registry = HeadRegistry::new();
        registry.insert(head);
        let caps = RenderCaps::default();

        let id_detector = FeatureOodDetector::RelativeMahalanobis {
            dim: 2,
            mean: posting.iter().map(|&v| f64::from(v)).collect(),
            precision: PrecisionMatrix::Diagonal {
                diag: vec![1.0, 1.0],
            },
            background_mean: None,
            background_precision: None,
            conformal_threshold: 1.0,
            conformal_alpha: 0.05,
            calibration_n: 100,
        };
        let id_table = CalibrationTable::new("metal-reg-id")
            .with_letters(SlotKind::Choice, 3, CalibrationEntry::new(1.0, 0.1, 0.05))
            .with_feature_ood(id_detector);
        let id_env = answer(
            &AnswerContext {
                backend: &backend,
                calibration: &id_table,
                registry: &registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &req,
        )
        .unwrap();
        assert!(!id_env.slots["verdict"].noul);
        assert_eq!(
            id_env.slots["verdict"].value,
            Some(SlotValue::Choice("yes".to_string()))
        );

        let ood_detector = FeatureOodDetector::RelativeMahalanobis {
            dim: 2,
            mean: vec![10.0, 10.0],
            precision: PrecisionMatrix::Diagonal {
                diag: vec![1.0, 1.0],
            },
            background_mean: None,
            background_precision: None,
            conformal_threshold: 1.0,
            conformal_alpha: 0.05,
            calibration_n: 100,
        };
        let ood_table = CalibrationTable::new("metal-reg-ood")
            .with_letters(SlotKind::Choice, 3, CalibrationEntry::new(1.0, 0.1, 0.05))
            .with_feature_ood(ood_detector);
        let ood_env = answer(
            &AnswerContext {
                backend: &backend,
                calibration: &ood_table,
                registry: &registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &req,
        )
        .unwrap();
        assert!(ood_env.slots["verdict"].noul);
        assert!(ood_env.slots["verdict"].value.is_none());
    }
}
