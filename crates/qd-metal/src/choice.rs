//! The qd-metal serve entry for the four job-choice heads.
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
use qd_runtime::choice_head::{ChoiceHead, SLOTS, SlotScore};

/// `choice_heads.json` in a release directory.
pub const HEADS_JSON: &str = "choice_heads.json";
/// Little-endian f32 weights then bias, one slot after another, in [`SLOTS`] order.
pub const HEADS_F32: &str = "choice_heads.f32";
const HEADS_VERSION: &str = "qd-choice-heads.v1";

/// The four heads and the calibration table the worker scores with.
#[derive(Clone, Debug)]
pub struct ServedChoices {
    pub heads: Vec<ChoiceHead>,
    pub table: CalibrationTable,
    /// The prompt hash the process is serving. `role_fit` refuses any other.
    pub prompt_hash: Option<String>,
}

impl ServedChoices {
    /// The four raw unscaled slot scores (with each slot's calibration temperature) for one
    /// posting vector.
    pub fn score(&self, posting: &[f32]) -> Result<Vec<SlotScore>, String> {
        score_prefill(
            &self.heads,
            posting,
            &self.table,
            self.prompt_hash.as_deref(),
        )
    }

    /// This slot's raw unscaled logits, when `slot` is one of the four. `Ok(None)` for any other
    /// slot name, so letter decode stays in charge of it.
    pub fn slot_logits(
        &self,
        posting: &[f32],
        slot: &str,
        rows: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        if !SLOTS.contains(&slot) {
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
    if got.as_slice() != SLOTS.as_slice() {
        return Err(format!(
            "{}: slots are {got:?}, not the four choice slots",
            json_path.display()
        ));
    }
    let rows_json = spec
        .get("rows")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{}: rows is missing", json_path.display()))?;
    if rows_json.len() != SLOTS.len() {
        return Err(format!(
            "{}: rows has {}",
            json_path.display(),
            rows_json.len()
        ));
    }
    let rows: Vec<usize> = rows_json
        .iter()
        .map(|v| v.as_u64().map(|n| n as usize))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("{}: a row count is not an integer", json_path.display()))?;
    let prompt_hash = spec
        .get("prompt_hash")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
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
    let mut heads = Vec::with_capacity(SLOTS.len());
    for (slot, &n_rows) in SLOTS.iter().zip(&rows) {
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
        heads.push(ChoiceHead {
            slot: (*slot).to_owned(),
            rows: n_rows,
            hidden,
            weight,
            bias,
            dtype: dtype.to_owned(),
            fixture_sha256: fixture.to_owned(),
            prompt_hash: if *slot == "role_fit" {
                prompt_hash.clone()
            } else {
                None
            },
        });
    }
    if at != values.len() {
        return Err(format!(
            "{}: {} values left after the four heads",
            weight_path.display(),
            values.len() - at
        ));
    }
    let served = ServedChoices {
        heads,
        table: table.clone(),
        prompt_hash,
    };
    // Bind before the socket listens. A bad fixture, a non-finite weight, or a missing
    // per-slot calibration entry refuses the release.
    let zeros = vec![0.0; hidden];
    let _bound = served.score(&zeros)?;
    Ok(Some(served))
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
            table = table.with_slot(
                slot,
                CalibrationEntry {
                    temperature,
                    conformal_quantile: 0.2,
                    noul_margin: 0.1,
                },
            );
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
            table = table.with_slot(
                slot,
                CalibrationEntry {
                    temperature,
                    conformal_quantile: 0.2,
                    noul_margin: 0.1,
                },
            );
        }
        table
    }

    fn served() -> ServedChoices {
        ServedChoices {
            heads: vec![
                head("role_fit", 6),
                head("sponsorship", 5),
                head("work_mode", 5),
                head("seniority", 6),
            ],
            table: table(),
            prompt_hash: Some("prompt-a".to_owned()),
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
}
