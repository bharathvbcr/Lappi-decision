//! The D17 readout's 17 answer rows, as a trainer's command line names them: sixteen option
//! letters, then noul (`qd_data.schema.OPTION_LETTERS`, `NOUL_LETTER`).
//!
//! Moved here unchanged from `qd-train-metal`'s `args` (Lappi v2 lane G, 2026-12-04) so every
//! device's trainer resolves the ids by one rule; `qd_train_metal::args` re-exports the names.

use std::path::PathBuf;

/// Where the D17 answer ids come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnswerIds {
    /// `--answer-ids`, as given.
    Given([u32; 17]),
    /// `--answer-ids-from-tokenizer`: read by [`answer_ids_from_tokenizer_json`] when the run
    /// starts (a command-line parser reads no file).
    FromTokenizer(PathBuf),
}

/// The answer letters in D17 order: `qd_data.schema.OPTION_LETTERS`, then `NOUL_LETTER`.
pub const ANSWER_LETTERS: [&str; 17] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Z",
];

/// The largest tokenizer.json read (Qwen3.5's is about 12 MiB).
pub const MAX_TOKENIZER_BYTES: u64 = 64 << 20;

impl AnswerIds {
    /// The ids, reading the tokenizer when they come from one.
    pub fn resolve(&self) -> Result<[u32; 17], String> {
        match self {
            AnswerIds::Given(ids) => Ok(*ids),
            AnswerIds::FromTokenizer(path) => {
                let len = std::fs::metadata(path)
                    .map_err(|e| format!("{}: {e}", path.display()))?
                    .len();
                if len > MAX_TOKENIZER_BYTES {
                    return Err(format!(
                        "{}: {len} bytes, over the {MAX_TOKENIZER_BYTES}-byte bound",
                        path.display()
                    ));
                }
                let text = std::fs::read_to_string(path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                answer_ids_from_tokenizer_json(&text)
                    .map_err(|e| format!("{}: {e}", path.display()))
            }
        }
    }
}

/// The 17 answer ids a tokenizer.json gives: `model.vocab[letter]` for each of
/// [`ANSWER_LETTERS`], in order. A letter missing from the vocabulary, or two letters on one id,
/// is refused: the torch arm (`lora_reference_run.answer_ids`) refuses the same.
pub fn answer_ids_from_tokenizer_json(text: &str) -> Result<[u32; 17], String> {
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("not a tokenizer.json: {e}"))?;
    let vocab = v
        .pointer("/model/vocab")
        .and_then(serde_json::Value::as_object)
        .ok_or("no model.vocab object")?;
    let mut ids = [0u32; 17];
    for (slot, letter) in ids.iter_mut().zip(ANSWER_LETTERS) {
        *slot = vocab
            .get(letter)
            .and_then(serde_json::Value::as_u64)
            .and_then(|id| u32::try_from(id).ok())
            .ok_or_else(|| format!("letter {letter:?} has no id in model.vocab"))?;
    }
    let mut sorted = ids;
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(format!("two answer letters share an id: {ids:?}"));
    }
    Ok(ids)
}

/// `--answer-ids`: exactly 17 comma-separated token ids, all distinct. The error is the usage
/// message a command line prints.
pub fn parse_answer_id_list(raw: &str) -> Result<[u32; 17], String> {
    let ids = raw
        .split(',')
        .map(|t| {
            t.parse::<u32>()
                .map_err(|_| format!("--answer-ids {t:?} is not a valid number"))
        })
        .collect::<Result<Vec<u32>, String>>()?;
    let n = ids.len();
    let ids: [u32; 17] = ids
        .try_into()
        .map_err(|_| format!("--answer-ids has {n} ids; D17 has 17 rows"))?;
    let mut sorted = ids;
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(format!(
            "--answer-ids {raw:?} repeats an id: two answer rows would be one embedding row"
        ));
    }
    Ok(ids)
}
