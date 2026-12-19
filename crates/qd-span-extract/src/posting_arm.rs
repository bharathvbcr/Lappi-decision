//! One rendered job posting, and the top-1 the four choice slots read off its vector.
//!
//! The text is [`qd_prep::synth_career::render`] with an empty target summary: the snapshot
//! has no summary, and that render is the context Vani sends when the summary is empty.
//! A row longer than [`MAX_TOKENS`] is not a feature row. The cap is the plan's 4K model
//! window; the last token of a row that was cut would not be the last token of the posting.
//!
//! Tops are [`qd_runtime::choice_head::ChoiceHead::logits`] of a probe whose weights are a
//! pure function of `(slot, row, dim)`. The ojas extract and the torch oracle each call that
//! function on their own vector. A vector that changes the logits changes the stored top.

use std::collections::{BTreeSet, HashMap};
use std::io::{BufRead, BufReader};
use std::path::Path;

use qd_runtime::choice_head::{ChoiceHead, DTYPE_F32, SLOTS as HEAD_SLOTS};
use qd_runtime::slot_contract::{SlotContract, default_v1};
use serde_json::{Value, json};

use crate::posting::{self, SLOTS};

/// Tokens kept from a rendered posting. Longer rows are left out, not truncated.
pub const MAX_TOKENS: usize = 4096;

/// Option rows, including the reserved row: role_fit 6, sponsorship 5, work_mode 5, seniority 6.
pub const SLOT_ROWS: [usize; 4] = [6, 5, 5, 6];

/// `probe_weight` dimension that is the bias, not a hidden column.
const BIAS_DIM: u32 = 1_000_000_003;

/// One posting the snapshot rendered. `id` is the posting key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BarePosting {
    pub id: String,
    pub text: String,
}

/// `Title` / `Location` / description, no target-role line.
pub fn render_posting(title: &str, location: &str, description: &str) -> String {
    qd_prep::synth_career::render(title, location, description, "").0
}

/// `true` when a token row is one the tower reads: at least one token, at most [`MAX_TOKENS`].
pub fn keep_token_length(n: usize) -> bool {
    (1..=MAX_TOKENS).contains(&n)
}

/// Even stride of `n` rows down to `limit`, the same rule as extract.py `--limit`.
pub fn strided_ids(n: usize, limit: usize) -> Result<Vec<usize>, String> {
    if limit == 0 {
        return Err("limit is 0".into());
    }
    Ok((0..n).step_by(stride(n, limit)).take(limit).collect())
}

/// The step [`strided_ids`] takes over `n` rows for `limit` (`limit` above 0).
pub fn stride(n: usize, limit: usize) -> usize {
    (n / limit).max(1)
}

/// Probe weight, bit-exact with the posting oracle.
///
/// `u = (slot * 1_000_003 + row * 1_000_033 + dim) % 10_007`, then
/// `(u as f32) / 10007 - 1/2`. For a slot under 4, a row under 6 and a dim of at most
/// [`BIAS_DIM`], the sum fits in `u32`, so this is the same residue Python computes.
pub fn probe_weight(slot: u32, row: u32, dim: u32) -> f32 {
    let u = slot
        .wrapping_mul(1_000_003)
        .wrapping_add(row.wrapping_mul(1_000_033))
        .wrapping_add(dim)
        % 10_007;
    (u as f32) / 10_007.0f32 - 0.5f32
}

fn probe_bias(slot: u32, row: u32) -> f32 {
    probe_weight(slot, row, BIAS_DIM)
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, v) in xs.iter().enumerate().skip(1) {
        if *v > xs[best] {
            best = i;
        }
    }
    best
}

/// Build fixed probe choice heads for an explicit [`SlotContract`], reading slot order,
/// probe row counts, fixture SHA-256, and prompt-hash requirements from the shared manifest.
pub fn choice_heads_for_contract(
    contract: &SlotContract,
    hidden: usize,
) -> Result<Vec<ChoiceHead>, String> {
    if hidden == 0 {
        return Err("hidden width is 0".into());
    }
    let mut heads = Vec::with_capacity(contract.slots.len());
    for (slot_i, entry) in contract.slots.iter().enumerate() {
        let rows = entry.probe_rows;
        let mut weight = Vec::with_capacity(rows * hidden);
        let mut bias = Vec::with_capacity(rows);
        for r in 0..rows {
            bias.push(probe_bias(slot_i as u32, r as u32));
            for d in 0..hidden {
                weight.push(probe_weight(slot_i as u32, r as u32, d as u32));
            }
        }
        heads.push(ChoiceHead {
            slot: entry.slot.clone(),
            rows,
            hidden,
            weight,
            bias,
            dtype: DTYPE_F32.to_owned(),
            fixture_sha256: contract.fixture_sha256.clone(),
            prompt_hash: if entry.requires_prompt_hash {
                Some("posting-probe".to_owned())
            } else {
                None
            },
        });
    }
    Ok(heads)
}

fn choice_heads(hidden: usize) -> Result<Vec<ChoiceHead>, String> {
    if SLOTS != HEAD_SLOTS {
        return Err("the posting slots and the choice-head slots differ".into());
    }
    let contract = default_v1();
    if contract.slot_names().as_slice() != SLOTS.as_slice()
        || contract.probe_rows().as_slice() != SLOT_ROWS.as_slice()
    {
        return Err("v1 slot contract disagrees with posting_arm SLOTS/SLOT_ROWS".into());
    }
    choice_heads_for_contract(contract, hidden)
}

/// Top-1 of each choice slot in `contract`, from this vector alone. Ties keep the lower row.
pub fn tops_for_contract(contract: &SlotContract, vector: &[f32]) -> Result<Vec<usize>, String> {
    let heads = choice_heads_for_contract(contract, vector.len())?;
    let mut out = Vec::with_capacity(heads.len());
    for head in &heads {
        out.push(argmax(&head.logits(vector)?));
    }
    Ok(out)
}

/// Top-1 of each v1 choice slot, from this vector alone. Ties keep the lower row.
pub fn tops(vector: &[f32]) -> Result<[usize; 4], String> {
    let heads = choice_heads(vector.len())?;
    let mut out = [0usize; 4];
    for (i, head) in heads.iter().enumerate() {
        out[i] = argmax(&head.logits(vector)?);
    }
    Ok(out)
}

/// Snapshot jsonl to rendered postings. A line with no posting object is skipped. A missing
/// description, a JSON null, or an empty description is skipped. A null title or location is
/// the empty string. The same key keeps its first position and its last non-empty text.
pub fn read_postings(path: &Path) -> Result<Vec<BarePosting>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out: Vec<BarePosting> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line)
            .map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        let Some(posting) = v.get("posting").filter(|p| p.is_object()) else {
            continue;
        };
        let description = text_field(posting, "description", path, i)?;
        if description.is_empty() {
            continue;
        }
        let id = str_field(posting, "key", path, i)?;
        if id.is_empty() {
            return Err(format!(
                "{}:{}: posting key is empty",
                path.display(),
                i + 1
            ));
        }
        let text = render_posting(
            &text_field(posting, "title", path, i)?,
            &text_field(posting, "location", path, i)?,
            &description,
        );
        if let Some(&slot) = at.get(id) {
            out[slot].text = text;
        } else {
            at.insert(id.to_owned(), out.len());
            out.push(BarePosting {
                id: id.to_owned(),
                text,
            });
        }
    }
    Ok(out)
}

/// A string field. JSON null and a missing field are the empty string. Any other type is refused.
fn text_field(posting: &Value, key: &str, path: &Path, line: usize) -> Result<String, String> {
    match posting.get(key) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(format!(
            "{}:{}: posting.{key} is not a string",
            path.display(),
            line + 1
        )),
    }
}

fn str_field<'a>(
    posting: &'a Value,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<&'a str, String> {
    posting.get(key).and_then(Value::as_str).ok_or_else(|| {
        format!(
            "{}:{}: posting.{key} is not a string",
            path.display(),
            line + 1
        )
    })
}

/// Token ids the torch oracle reads. Not the feature cache.
pub fn write_inputs(path: &Path, rows: &[(&str, &[u32])]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let mut lines = String::new();
    let mut seen = BTreeSet::new();
    for (id, tokens) in rows {
        if id.is_empty() {
            return Err("an input row has an empty posting id".into());
        }
        if !seen.insert(*id) {
            return Err(format!("duplicate posting id {id}"));
        }
        if !keep_token_length(tokens.len()) {
            return Err(format!(
                "posting {id} has {} tokens, the cap is 1..={MAX_TOKENS}",
                tokens.len()
            ));
        }
        lines.push_str(&format!(
            "{}\n",
            json!({"posting_id": id, "tokens": tokens})
        ));
    }
    std::fs::write(path, lines).map_err(|e| format!("{}: {e}", path.display()))
}

/// Write the posting cache. Each top is [`tops`] of that row's vector, not a copied label.
pub fn write_features(root: &Path, ids: &[String], vectors: &[Vec<f32>]) -> Result<(), String> {
    if ids.len() != vectors.len() {
        return Err(format!(
            "{} posting ids and {} vectors",
            ids.len(),
            vectors.len()
        ));
    }
    if ids.is_empty() {
        return Err("no posting vector".into());
    }
    let hidden = vectors[0].len();
    let mut seen = BTreeSet::new();
    let mut scored = Vec::with_capacity(ids.len());
    for (id, vector) in ids.iter().zip(vectors) {
        if id.is_empty() {
            return Err("a feature row has an empty posting id".into());
        }
        if !seen.insert(id.as_str()) {
            return Err(format!("duplicate posting id {id}"));
        }
        if vector.len() != hidden {
            return Err(format!(
                "posting {id} has {} values, the width is {hidden}",
                vector.len()
            ));
        }
        scored.push(tops(vector)?);
    }
    let rows: Vec<(&str, &[f32], [usize; 4])> = ids
        .iter()
        .zip(vectors)
        .zip(&scored)
        .map(|((id, vector), top)| (id.as_str(), vector.as_slice(), *top))
        .collect();
    posting::write(root, hidden, &rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posting::PostingCache;

    fn scratch(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("qd-posting-arm-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn a_rendered_posting_is_the_career_context() {
        let text = render_posting("Staff Engineer", "Austin", "Build the gate.");
        let (want, cut) =
            qd_prep::synth_career::render("Staff Engineer", "Austin", "Build the gate.", "");
        assert!(!cut);
        assert_eq!(text, want);
        assert!(text.starts_with("Title: Staff Engineer\nLocation: Austin\n\nBuild the gate."));
        assert!(!text.contains("Target roles:"));
    }

    #[test]
    fn a_snapshot_keeps_one_text_per_posting_key() {
        let root = scratch("snap");
        let path = root.join("events.jsonl");
        std::fs::write(
            &path,
            concat!(
                "{\"v\":1,\"reason\":\"other\"}\n",
                "{\"posting\":{\"key\":\"a\",\"title\":\"T\",\"location\":\"L\",\"description\":\"\"}}\n",
                "{\"posting\":{\"key\":\"a\",\"title\":\"Old\",\"location\":\"Here\",\"description\":\"first body\"}}\n",
                "{\"posting\":{\"key\":\"b\",\"title\":\"B\",\"location\":\"\",\"description\":\"bee\"}}\n",
                "{\"posting\":{\"key\":\"a\",\"title\":\"New\",\"location\":\"There\",\"description\":\"second body\"}}\n",
                "{\"posting\":{\"key\":\"c\",\"title\":\"C\",\"location\":null,\"description\":\"see\"}}\n",
                "{\"posting\":{\"key\":\"d\",\"title\":\"D\",\"location\":\"X\",\"description\":null}}\n",
            ),
        )
        .unwrap();
        let rows = read_postings(&path).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].id, "a");
        assert!(rows[0].text.contains("Title: New\n"));
        assert!(rows[0].text.contains("second body"));
        assert!(!rows[0].text.contains("first body"));
        assert_eq!(rows[1].id, "b");
        assert!(rows[1].text.contains("Title: B\nLocation: \n\nbee"));
        assert_eq!(rows[2].id, "c");
        assert!(rows[2].text.contains("Title: C\nLocation: \n\nsee"));
    }

    #[test]
    fn the_probe_matches_the_oracle_bits_and_the_top_follows_the_vector() {
        assert_eq!(probe_weight(0, 0, 0).to_bits(), 3_204_448_256);
        assert_eq!(probe_weight(0, 0, 1).to_bits(), 3_204_444_903);
        assert_eq!(probe_weight(1, 2, 3).to_bits(), 1_050_164_530);
        assert_eq!(probe_bias(3, 5).to_bits(), 1_004_984_960);
        assert!(!keep_token_length(0));
        assert!(keep_token_length(MAX_TOKENS));
        assert!(!keep_token_length(MAX_TOKENS + 1));
        assert_eq!(strided_ids(10, 3).unwrap(), vec![0, 3, 6]);
        assert_eq!(strided_ids(10, 20).unwrap(), (0..10).collect::<Vec<_>>());

        let vector = vec![0.25f32, -0.5, 0.75, 1.0];
        assert_eq!(tops(&vector).unwrap(), [1, 0, 0, 0]);
        let zeros = vec![0f32; 8];
        let base = tops(&zeros).unwrap();
        let mut spiked = zeros.clone();
        spiked[0] = -100.0;
        assert_ne!(tops(&spiked).unwrap(), base);

        let root = scratch("feat");
        let ids = vec!["job-0".to_owned(), "job-1".to_owned()];
        let vectors = vec![zeros, spiked];
        write_features(&root, &ids, &vectors).unwrap();
        let cache = PostingCache::open(&root).unwrap();
        assert_eq!(cache.rows[0].tops, base);
        assert_eq!(cache.rows[1].tops, tops(&vectors[1]).unwrap());
        assert_ne!(cache.rows[0].tops, cache.rows[1].tops);
        let left = cache.slot_vector(0, "role_fit").unwrap();
        for slot in SLOTS {
            assert_eq!(cache.slot_vector(0, slot).unwrap(), left);
        }
        let inputs = root.join("inputs.jsonl");
        write_inputs(
            &inputs,
            &[("job-0", &[7u32, 8, 9][..]), ("job-1", &[4u32][..])],
        )
        .unwrap();
        let text = std::fs::read_to_string(&inputs).unwrap();
        let first: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(first["posting_id"], "job-0");
        assert_eq!(first["tokens"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn five_slot_contract_probe_extends_v1_prefix_byte_identically() {
        let v1 = default_v1();
        let v2 = qd_runtime::slot_contract::v2_five_slot();
        let vector = vec![0.25f32, -0.5, 0.75, 1.0];
        let v1_tops = tops_for_contract(v1, &vector).unwrap();
        let v2_tops = tops_for_contract(v2, &vector).unwrap();
        assert_eq!(v1_tops.as_slice(), tops(&vector).unwrap().as_slice());
        assert_eq!(v2_tops.len(), 5);
        assert_eq!(&v2_tops[..4], v1_tops.as_slice());
        assert!(v2_tops[4] < 5);
    }
}
