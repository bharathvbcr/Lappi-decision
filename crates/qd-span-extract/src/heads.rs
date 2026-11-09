//! The two span heads the extraction decodes on device, and the decode rule.
//!
//! * **A0**, the shipped head: the `span_head.*` tensors of the averaged tower file.
//! * **A1**, seed 1's head: the `model_state['span_head'][..]` tensors of seed 1's
//!   checkpoint sidecar. Each tensor's `qd-tensor-ref-v1` digest is recomputed and compared
//!   with the one its checkpoint JSON records, and the JSON must say seed 1 (what
//!   `Checkpoint.read_weights(.., subtrees=("span_head",))` checks in extract.py).
//!
//! The decode is `tools/span_refit_extract.py` `tops_of`: per pointer, the argmax of the
//! serving scores (the row's candidates, then its abstention), the first index on a tie as
//! torch's `argmax` returns it.

use std::path::Path;

use qd_export::safetensors::SafeTensorsFile;
use qd_train::ft_data::read_span_head;
use qd_train::run_control::tensor_ref_digest;
use qd_train::span_head::{PARAMETER_NAMES, SpanHead, SpanRowPlan};
use serde_json::Value;

/// The averaged file's names for [`PARAMETER_NAMES`].
pub fn averaged_names() -> [String; 4] {
    PARAMETER_NAMES.map(|n| format!("span_head.{n}"))
}

/// A checkpoint sidecar's names for [`PARAMETER_NAMES`]: `model_state['span_head']['<name>']`.
pub fn sidecar_names() -> [String; 4] {
    PARAMETER_NAMES.map(|n| format!("model_state['span_head']['{n}']"))
}

fn as_refs(names: &[String; 4]) -> [&str; 4] {
    [&names[0], &names[1], &names[2], &names[3]]
}

/// A0 from an already-opened averaged file.
pub fn averaged_head(file: &SafeTensorsFile, at: &str, hidden: usize) -> Result<SpanHead, String> {
    let names = averaged_names();
    read_span_head(file, at, as_refs(&names), hidden).map_err(|e| e.to_string())
}

/// A1: seed `want_seed`'s head from its checkpoint JSON and the sidecar beside it. Returns the
/// head and the JSON's `payload_digest` (the provenance extract.py records).
pub fn checkpoint_head(
    json_path: &Path,
    want_seed: i64,
    hidden: usize,
) -> Result<(SpanHead, String), String> {
    let at = json_path.display().to_string();
    let text = std::fs::read_to_string(json_path).map_err(|e| format!("{at}: {e}"))?;
    let meta: Value = serde_json::from_str(&text).map_err(|e| format!("{at}: {e}"))?;
    let seed = meta["seed"]
        .as_i64()
        .ok_or(format!("{at}: no integer seed"))?;
    if seed != want_seed {
        return Err(format!("{at} is seed {seed}, not {want_seed}"));
    }
    let payload = meta["payload_digest"]
        .as_str()
        .filter(|d| d.len() == 64)
        .ok_or(format!("{at}: no payload_digest"))?
        .to_owned();
    let sidecar_digest = meta["sidecar"]["digest"]
        .as_str()
        .ok_or(format!("{at}: no sidecar digest"))?;
    // The sidecar is `<stem>.<first 16 hex of its digest>.safetensors` beside the JSON.
    let stem = json_path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or(format!("{at}: no file stem"))?;
    let short = sidecar_digest
        .get(..16)
        .ok_or(format!("{at}: short sidecar digest"))?;
    let sidecar = json_path.with_file_name(format!("{stem}.{short}.safetensors"));
    let sat = sidecar.display().to_string();
    let file = SafeTensorsFile::open(&sidecar).map_err(|e| format!("{sat}: {e}"))?;
    let names = sidecar_names();
    let head = read_span_head(&file, &sat, as_refs(&names), hidden).map_err(|e| e.to_string())?;
    let h = hidden;
    for (short_name, values) in head.named() {
        let r = &meta["model_state"]["span_head"][short_name]["__tensor_ref__"];
        let want = r["digest"].as_str().ok_or(format!(
            "{at}: model_state.span_head.{short_name} records no digest"
        ))?;
        if r["dtype"] != "float32" {
            return Err(format!(
                "{at}: span_head.{short_name} is recorded as {}",
                r["dtype"]
            ));
        }
        let shape = if short_name.ends_with(".weight") {
            vec![h, h]
        } else {
            vec![h]
        };
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got = tensor_ref_digest("float32", &shape, 4, &bytes).map_err(|e| e.to_string())?;
        if got != want {
            return Err(format!(
                "{sat}: span_head.{short_name} hashes to {got}, the checkpoint records {want}"
            ));
        }
    }
    Ok((head, payload))
}

/// The first index of the largest value: torch's `argmax` on a 1-D tensor with no NaN
/// (`SpanHead::scores` refuses a non-finite score before this sees it).
pub fn argmax(xs: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &x) in xs.iter().enumerate() {
        match best {
            Some((_, b)) if x <= b => {}
            _ => best = Some((i, x)),
        }
    }
    best.map(|(i, _)| i)
}

/// One row's (start, end) decode from the hidden rows at `plan.positions()`.
pub fn top(head: &SpanHead, plan: &SpanRowPlan, hidden: &[f32]) -> Result<(usize, usize), String> {
    let s = head.scores(plan, hidden).map_err(|e| e.to_string())?;
    match (argmax(&s.start), argmax(&s.end)) {
        (Some(a), Some(b)) => Ok((a, b)),
        _ => Err("a row with no scores".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qd_train::span_head::SpanGold;

    #[test]
    fn argmax_takes_the_first_of_a_tie() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), Some(1));
        assert_eq!(argmax(&[-1.0]), Some(0));
        assert_eq!(argmax(&[-2.0, -1.0, -1.0]), Some(1));
        assert_eq!(argmax(&[]), None);
    }

    #[test]
    fn names_follow_the_parameter_order() {
        assert_eq!(averaged_names()[0], "span_head.start_proj.weight");
        assert_eq!(
            sidecar_names()[3],
            "model_state['span_head']['abstain_end']"
        );
    }

    /// A 2-wide head where the abstention wins the start and candidate 1 wins the end.
    #[test]
    fn top_decodes_both_pointers_with_the_abstention_last() {
        let id = vec![1.0, 0.0, 0.0, 1.0];
        let head = SpanHead::new(2, id.clone(), id, vec![5.0, 0.0], vec![-5.0, 0.0]).unwrap();
        let plan = SpanRowPlan::new(0, vec![1, 2], SpanGold::Abstain).unwrap();
        // positions: 0 (query), 1, 2. Query h = [1, 0]; candidates [0, 1] and [2, 0].
        let hidden = [1.0, 0.0, 0.0, 1.0, 2.0, 0.0];
        // start scores: [0, 2, 5] -> abstain (2); end scores: [0, 2, -5] -> candidate 1.
        assert_eq!(top(&head, &plan, &hidden).unwrap(), (2, 1));
    }
}
