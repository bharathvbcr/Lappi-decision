//! The qd-metal serve entry for the four job-choice heads.
//!
//! One prefill produces one posting vector. Each slot head reads that vector at full precision
//! and is scaled by its own calibration entry. The bind, the dot product and the refusal live
//! in [`qd_runtime::choice_head`]; this function is the path a serve call uses. No int8 or int4
//! head is accepted there.

use qd_runtime::calibration::CalibrationTable;
use qd_runtime::choice_head::{ChoiceHead, SlotScore};

/// Score one prefill. `prefill` is the posting vector that prefill kept, `[hidden]`.
pub fn score_prefill(
    heads: &[ChoiceHead],
    prefill: &[f32],
    table: &CalibrationTable,
    prompt_hash: Option<&str>,
) -> Result<Vec<SlotScore>, String> {
    qd_runtime::choice_head::score_posting(heads, prefill, table, prompt_hash)
}
