//! Integration tests for dual-threshold abstention (`t_low`, `t_high`) and per-class
//! calibrated probability operating points (`class_thresholds`) across generic and registered
//! runtime routes, plus legacy CalibrationTable JSON backward compatibility.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, QueryKind, SlotQuery,
    StateSnapshot,
};
use qd_runtime::calibration::{CalibrationEntry, CalibrationTable, ConfidenceBand, calibrate};
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::refusal::BackendError;
use qd_runtime::registry::HeadRegistry;
use qd_runtime::render::RenderCaps;
use qd_runtime::runtime::Runtime;
use qd_runtime::schema::{Response, SlotAnswer, SlotKind, SlotValue};
use serde_json::json;

/// Read the option lines back out of a rendered suffix, which is all a model can see.
fn options_in_prompt(suffix: &str) -> Vec<String> {
    let Some(start) = suffix.find("<|qd_options_begin|>\n") else {
        return Vec::new();
    };
    let Some(end) = suffix.find("<|qd_options_end|>") else {
        return Vec::new();
    };
    suffix[start + "<|qd_options_begin|>\n".len()..end]
        .lines()
        .map(|line| {
            line.split_once(". ")
                .map(|(_letter, text)| text)
                .unwrap_or("")
                .to_string()
        })
        .collect()
}

/// A backend that returns scripted logits per option label (content-addressed so the second-pass
/// permutation agrees on the same option) or fixed logits for score slots.
struct FixedBackend {
    identity: BackendIdentity,
    inner: ReferenceBackend,
    option_logits: BTreeMap<String, f32>,
    other_logit: f32,
    noul_logit: f32,
    score_logits: Vec<f32>,
}

impl FixedBackend {
    fn new(
        calibration_hash: String,
        option_logits: BTreeMap<String, f32>,
        other_logit: f32,
        noul_logit: f32,
        score_logits: Vec<f32>,
    ) -> Self {
        let inner = ReferenceBackend::new(true);
        let mut identity = inner.identity().clone();
        identity.name = "test-fixed-dual-threshold".to_string();
        identity.is_model = true;
        identity.calibration_hash = calibration_hash;
        Self {
            identity,
            inner,
            option_logits,
            other_logit,
            noul_logit,
            score_logits,
        }
    }
}

impl DecisionBackend for FixedBackend {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prefill(&self, prefix: &str) -> Result<PrefillHandle, BackendError> {
        self.inner.prefill(prefix)
    }

    fn snapshot(&self, handle: &PrefillHandle) -> Result<StateSnapshot, BackendError> {
        self.inner.snapshot(handle)
    }

    fn decode_slot(
        &self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        mode: DecodeMode,
    ) -> Result<Logits, BackendError> {
        match query.kind {
            QueryKind::Letters => {
                let options = options_in_prompt(query.suffix);
                if !options.is_empty() && !self.option_logits.is_empty() {
                    let mut values = vec![self.other_logit; query.rows];
                    let noul_row = query.rows - 1;
                    values[noul_row] = self.noul_logit;
                    for (idx, label) in options.iter().take(noul_row).enumerate() {
                        if let Some(&val) = self.option_logits.get(label) {
                            values[idx] = val;
                        }
                    }
                    Ok(Logits {
                        kind: QueryKind::Letters,
                        values,
                        final_hidden_row: None,
                    })
                } else {
                    let mut values = vec![self.other_logit; query.rows];
                    for (i, &v) in self.score_logits.iter().enumerate() {
                        if i < values.len() {
                            values[i] = v;
                        }
                    }
                    Ok(Logits {
                        kind: QueryKind::Letters,
                        values,
                        final_hidden_row: None,
                    })
                }
            }
            QueryKind::PointerStart | QueryKind::PointerEnd => {
                self.inner.decode_slot(snapshot, query, mode)
            }
        }
    }

    fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
        self.inner.pooled_features(snapshot)
    }
}

fn choice_request(options: &[&str]) -> serde_json::Value {
    common::request_with_slots(
        common::SAMPLE_CONTEXT.as_bytes(),
        json!([{"name": "sponsorship", "type": "choice", "options": options}]),
    )
}

fn score_request(bins: u32) -> serde_json::Value {
    common::request_with_slots(
        common::SAMPLE_CONTEXT.as_bytes(),
        json!([{"name": "fit_score", "type": "score", "bins": bins}]),
    )
}

fn answer_of(runtime: &Runtime, value: &serde_json::Value, slot: &str) -> SlotAnswer {
    let request = common::validated(value);
    match runtime.answer(&request, None) {
        Response::Ok(envelope) => envelope
            .slots
            .get(slot)
            .cloned()
            .unwrap_or_else(|| panic!("no slot `{slot}` in the answer")),
        other => panic!("expected an answer, got {other:?}"),
    }
}

#[test]
fn legacy_table_json_deserializes_and_preserves_sha256_hash() {
    let legacy = r#"{"name":"legacy-v1","letters":{"choice:4":{"temperature":1.25,"conformal_quantile":0.15,"noul_margin":0.1}},"span":null}"#;
    let parsed: CalibrationTable = serde_json::from_str(legacy).expect("legacy table loads");
    parsed.validate().expect("legacy table validates");

    let entry = parsed
        .lookup(None, "sponsorship", SlotKind::Choice, 4)
        .expect("entry exists");
    assert_eq!(entry.t_low, None);
    assert_eq!(entry.t_high, None);
    assert!(entry.class_thresholds.is_empty());

    // Re-serializing omits None/empty optional fields, preserving exact bytes and SHA-256 hash.
    let bytes = serde_json::to_vec(&parsed).expect("serialize");
    assert_eq!(std::str::from_utf8(&bytes).unwrap(), legacy);

    let constructed = CalibrationTable::new("legacy-v1").with_letters(
        SlotKind::Choice,
        4,
        CalibrationEntry::new(1.25, 0.15, 0.1),
    );
    assert_eq!(parsed.hash(), constructed.hash());
}

#[test]
fn dual_thresholds_and_class_thresholds_json_roundtrip_bit_exact() {
    let mut class_map = BTreeMap::new();
    class_map.insert("no_sponsorship".to_string(), 0.875);
    class_map.insert("citizenship_or_clearance_required".to_string(), 0.9125);
    class_map.insert("0".to_string(), 0.725);

    let entry = CalibrationEntry::new(1.1875, 0.125, 0.05)
        .with_dual_thresholds(Some(0.45), Some(0.85))
        .with_class_thresholds(class_map);
    let table = CalibrationTable::new("dual-v1")
        .with_letters(SlotKind::Choice, 5, entry)
        .with_span(
            CalibrationEntry::new(1.0, 0.1, 0.05).with_dual_thresholds(Some(0.4), Some(0.8)),
        );
    table.validate().expect("validates");

    let bytes = serde_json::to_vec(&table).expect("serialize");
    let back: CalibrationTable = serde_json::from_slice(&bytes).expect("deserialize");
    assert_eq!(table, back);
    assert_eq!(table.hash(), back.hash());

    let back_entry = back
        .lookup(None, "sponsorship", SlotKind::Choice, 5)
        .unwrap();
    assert_eq!(back_entry.t_low.unwrap().to_bits(), 0.45f64.to_bits());
    assert_eq!(back_entry.t_high.unwrap().to_bits(), 0.85f64.to_bits());
    assert_eq!(
        back_entry.class_thresholds["no_sponsorship"].to_bits(),
        0.875f64.to_bits()
    );
}

#[test]
fn generic_choice_route_enforces_dual_threshold_abstention_band() {
    let entry = CalibrationEntry::new(1.0, 0.1, 0.0).with_dual_thresholds(Some(0.45), Some(0.85));
    let table =
        CalibrationTable::new("dual-choice").with_letters(SlotKind::Choice, 3, entry.clone());
    let req = choice_request(&["approve", "reject"]);

    // High confidence: p_cal(approve) > 0.85 -> answered.
    let mut high_map = BTreeMap::new();
    high_map.insert("approve".to_string(), 4.0);
    high_map.insert("reject".to_string(), 0.0);
    let rt_high = Runtime::with_backend(
        Arc::new(FixedBackend::new(table.hash(), high_map, 0.0, -5.0, vec![])),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    let ans_high = answer_of(&rt_high, &req, "sponsorship");
    assert_eq!(
        ans_high.value,
        Some(SlotValue::Choice("approve".to_string()))
    );

    // Middle band: p_cal(approve) ~ 0.73 in [0.45, 0.85) -> abstains.
    let cal = calibrate("choice:3", &[1.0, 0.0, -5.0], &entry).unwrap();
    assert_eq!(entry.classify_band(cal.probs[0]), ConfidenceBand::Uncertain);
    let mut mid_map = BTreeMap::new();
    mid_map.insert("approve".to_string(), 1.0);
    mid_map.insert("reject".to_string(), 0.0);
    let rt_mid = Runtime::with_backend(
        Arc::new(FixedBackend::new(table.hash(), mid_map, 0.0, -5.0, vec![])),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    let ans_mid = answer_of(&rt_mid, &req, "sponsorship");
    assert_eq!(ans_mid.value, None);

    // Low band: p_cal(approve) < 0.45 -> abstains.
    let mut low_map = BTreeMap::new();
    low_map.insert("approve".to_string(), 0.1);
    low_map.insert("reject".to_string(), 0.0);
    let rt_low = Runtime::with_backend(
        Arc::new(FixedBackend::new(table.hash(), low_map, 0.0, -0.05, vec![])),
        table,
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    let ans_low = answer_of(&rt_low, &req, "sponsorship");
    assert_eq!(ans_low.value, None);
}

#[test]
fn generic_choice_route_enforces_per_class_operating_point() {
    let entry = CalibrationEntry::new(1.0, 0.1, 0.0)
        .with_class_threshold("no_sponsorship", 0.90)
        .with_class_threshold("sponsors", 0.55);
    let table = CalibrationTable::new("per-class").with_letters(SlotKind::Choice, 4, entry);
    let req = choice_request(&[
        "sponsors",
        "no_sponsorship",
        "citizenship_or_clearance_required",
    ]);

    // Winner is "no_sponsorship" with p_cal ~ 0.73 < 0.90 -> abstains.
    let mut below = BTreeMap::new();
    below.insert("sponsors".to_string(), 0.0);
    below.insert("no_sponsorship".to_string(), 1.0);
    below.insert("citizenship_or_clearance_required".to_string(), -5.0);
    let rt_below = Runtime::with_backend(
        Arc::new(FixedBackend::new(table.hash(), below, -5.0, -5.0, vec![])),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    assert_eq!(answer_of(&rt_below, &req, "sponsorship").value, None);

    // Winner is "no_sponsorship" with p_cal ~ 0.95 >= 0.90 -> answers.
    let mut above = BTreeMap::new();
    above.insert("sponsors".to_string(), 0.0);
    above.insert("no_sponsorship".to_string(), 3.0);
    above.insert("citizenship_or_clearance_required".to_string(), -5.0);
    let rt_above = Runtime::with_backend(
        Arc::new(FixedBackend::new(table.hash(), above, -5.0, -5.0, vec![])),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    assert_eq!(
        answer_of(&rt_above, &req, "sponsorship").value,
        Some(SlotValue::Choice("no_sponsorship".to_string()))
    );

    // Winner is "sponsors" with p_cal ~ 0.73 >= 0.55 -> answers.
    let mut sponsors = BTreeMap::new();
    sponsors.insert("sponsors".to_string(), 1.0);
    sponsors.insert("no_sponsorship".to_string(), 0.0);
    sponsors.insert("citizenship_or_clearance_required".to_string(), -5.0);
    let rt_sponsors = Runtime::with_backend(
        Arc::new(FixedBackend::new(
            table.hash(),
            sponsors,
            -5.0,
            -5.0,
            vec![],
        )),
        table,
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    assert_eq!(
        answer_of(&rt_sponsors, &req, "sponsorship").value,
        Some(SlotValue::Choice("sponsors".to_string()))
    );
}

#[test]
fn score_route_enforces_dual_thresholds_and_index_keyed_class_thresholds() {
    let entry = CalibrationEntry::new(1.0, 0.1, 0.0)
        .with_dual_thresholds(Some(0.4), Some(0.8))
        .with_class_threshold("2", 0.92);
    let table = CalibrationTable::new("score-dual").with_letters(SlotKind::Score, 4, entry);
    let req = score_request(3);

    // A score slot decodes CORAL cumulative survival logits (#48): rows 0..3 are P(y >= j) and
    // row 3 is noul. All three survival logits at 10 put the mass on bin row 2, so
    // p_cal(row 2) = sigmoid(10) / (sigmoid(10) + sigmoid(noul)).
    //
    // noul = -1.85: p_cal ~ 0.88, which passes t_high=0.8 but fails class_thresholds["2"]=0.92
    // -> abstains.
    let rt_mid = Runtime::with_backend(
        Arc::new(FixedBackend::new(
            table.hash(),
            BTreeMap::new(),
            -5.0,
            -5.0,
            vec![10.0, 10.0, 10.0, -1.85],
        )),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    assert_eq!(answer_of(&rt_mid, &req, "fit_score").value, None);

    // The same logits answer once the per-class threshold is gone, so the abstention above is
    // the class threshold's and not t_high's.
    let no_class = CalibrationTable::new("score-dual-no-class").with_letters(
        SlotKind::Score,
        4,
        CalibrationEntry::new(1.0, 0.1, 0.0).with_dual_thresholds(Some(0.4), Some(0.8)),
    );
    let rt_mid_no_class = Runtime::with_backend(
        Arc::new(FixedBackend::new(
            no_class.hash(),
            BTreeMap::new(),
            -5.0,
            -5.0,
            vec![10.0, 10.0, 10.0, -1.85],
        )),
        no_class,
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    assert_eq!(
        answer_of(&rt_mid_no_class, &req, "fit_score").value,
        Some(SlotValue::Score(3))
    );

    // noul = -3.0: p_cal ~ 0.95, which passes both t_high=0.8 and class_thresholds["2"]=0.92
    // -> answers.
    let rt_high = Runtime::with_backend(
        Arc::new(FixedBackend::new(
            table.hash(),
            BTreeMap::new(),
            -5.0,
            -5.0,
            vec![10.0, 10.0, 10.0, -3.0],
        )),
        table,
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    assert_eq!(
        answer_of(&rt_high, &req, "fit_score").value,
        Some(SlotValue::Score(3))
    );
}
