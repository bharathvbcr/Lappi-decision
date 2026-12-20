//! The Qwen tokenizer from the snapshot's `tokenizer.json`, and the answer-letter ids.
//!
//! Training scores the letter that follows `<|qd_answer|>` as the **last token of the row**
//! (`qd_train.shards.training_texts`: `target_index = lengths - 2`), so the letter id is the id
//! of the letter on its own, and the logits are read at the last prompt position. That holds only
//! if the tokenizer never merges the letter into the prompt's final token. [`QwenTokenizer::load`]
//! requires every letter to be exactly one token; `tools/dump_torch_reference.py` checks the
//! boundary itself (`ids(prompt) + [id(L)] == ids(prompt + L)` for all 17) on every parity prompt.

use std::path::Path;

use qd_runtime::render::{NOUL_LETTER, OPTION_LETTERS};

use crate::error::{MetalError, Result};

/// Rows of the letter slice: 16 option letters + the reserved noul row.
pub const LETTER_ROWS: usize = 17;

/// Token ids and each token's `(start, end)` byte span in the encoded text.
pub type Encoded = (Vec<u32>, Vec<(usize, usize)>);

pub struct QwenTokenizer {
    inner: tokenizers::Tokenizer,
    /// `A`..`P` then `Z`, in `qd_runtime::render::SlotRender::letter_for_row` order.
    letter_ids: [u32; LETTER_ROWS],
    /// Added tokens whose text looks like a control tag (`<`…`>`), cached at load time.
    added_tags: Vec<(u32, String)>,
    /// Maximum byte length among `added_tags` (0 when none are present).
    max_added_tag_len: usize,
    /// SHA-256 of `tokenizer.json`, hex.
    hash: String,
}

impl QwenTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| MetalError::Tokenizer(format!("{}: {e}", path.display())))?;
        let inner = tokenizers::Tokenizer::from_bytes(&bytes)
            .map_err(|e| MetalError::Tokenizer(format!("{}: {e}", path.display())))?;
        let added_tags = collect_added_tags(&inner);
        let max_added_tag_len = added_tags
            .iter()
            .map(|(_, content)| content.len())
            .max()
            .unwrap_or(0);
        let mut t = Self {
            inner,
            letter_ids: [0; LETTER_ROWS],
            added_tags,
            max_added_tag_len,
            hash: qd_runtime::hex(&qd_runtime::sha256(&bytes)),
        };
        let letters = OPTION_LETTERS
            .iter()
            .copied()
            .chain(std::iter::once(NOUL_LETTER));
        for (row, letter) in letters.enumerate() {
            let text = char::from(letter).to_string();
            let ids = t.encode(&text)?;
            let [id] = ids.as_slice() else {
                return Err(MetalError::Tokenizer(format!(
                    "letter {text:?} encodes to {ids:?}, not one token; the answer row would not \
                     be one logit"
                )));
            };
            if t.letter_ids[..row].contains(id) {
                return Err(MetalError::Tokenizer(format!(
                    "letter {text:?} shares id {id} with an earlier letter"
                )));
            }
            t.letter_ids[row] = *id;
        }
        Ok(t)
    }

    /// Token ids, no BOS/EOS added.
    ///
    /// This still emits added tokens that appear in the text. `<tool_call>` is an added token
    /// with `special: false`, and `add_special_tokens=false` does not stop the tokenizer from
    /// matching it. Parity against the Python reference uses this path. Untrusted context uses
    /// [`Self::encode_untrusted`].
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        encode_ids(&self.inner, text)
    }

    /// Encode text that may contain untrusted context.
    ///
    /// Added tokens whose text looks like a control tag (`<`…`>`) are not emitted. The Qwen
    /// snapshot's `<tool_call>` / `</tool_call>` are added tokens that are not marked special, and
    /// [`Self::encode`] still returns their ids. The renderer's `<|` escape does not cover them.
    pub fn encode_untrusted(&self, text: &str) -> Result<Vec<u32>> {
        encode_text_ids_without_added_tags(&self.inner, text, &self.added_tags)
    }

    /// [`Self::encode_untrusted`], and each token's `(start, end)` byte span in `text`. The span
    /// head maps a context line to the token whose span holds the line's first byte, so these are
    /// the offsets of the very tokens the model reads: where a control tag is split into one
    /// piece per character, each piece's offsets are shifted to its place in `text`.
    pub fn encode_untrusted_with_offsets(&self, text: &str) -> Result<Encoded> {
        encode_text_offsets_without_added_tags(&self.inner, text, &self.added_tags)
    }

    /// Maximum byte length among cached added control tags (`<`…`>`), or 0 if none.
    pub(crate) fn max_added_tag_len(&self) -> usize {
        self.max_added_tag_len
    }

    pub fn hash(&self) -> &str {
        &self.hash
    }

    /// All 17 letter ids: `A`..`P`, then `Z` (noul).
    pub fn letter_ids(&self) -> &[u32; LETTER_ROWS] {
        &self.letter_ids
    }

    /// The ids a slot of `rows` decode rows reads: the first `rows - 1` option letters, then noul.
    /// This is `SlotRender::letter_for_row` for every row.
    pub fn answer_ids(&self, rows: usize) -> Result<Vec<u32>> {
        answer_ids(&self.letter_ids, rows)
    }
}

/// The window's measure is the encoding `qd serve` prefills with ([`QwenTokenizer::encode_untrusted`]),
/// so a row the shard pre-pass cut and a request the runtime cut are measured by the same ids.
impl qd_runtime::window::PromptEncoder for QwenTokenizer {
    fn encode_with_offsets(
        &self,
        text: &str,
    ) -> std::result::Result<(Vec<u32>, Vec<(usize, usize)>), String> {
        self.encode_untrusted_with_offsets(text)
            .map_err(|e| e.to_string())
    }
}

fn encode_ids(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
    encode_ids_only(tok, text)
}

/// Token ids of `text` without allocating or shifting byte offsets.
fn encode_ids_only(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
    let encoding = tok
        .encode(text, false)
        .map_err(|error| MetalError::Tokenizer(format!("encode: {error}")))?;
    Ok(encoding.get_ids().to_vec())
}

/// Ids and byte offsets of `text`, the offsets shifted by `base`: `text`'s place in a longer string.
fn encode_ids_offsets(tok: &tokenizers::Tokenizer, text: &str, base: usize) -> Result<Encoded> {
    let encoding = tok
        .encode(text, false)
        .map_err(|error| MetalError::Tokenizer(format!("encode: {error}")))?;
    let offsets = encoding
        .get_offsets()
        .iter()
        .map(|&(s, e)| (s + base, e + base))
        .collect();
    Ok((encoding.get_ids().to_vec(), offsets))
}

fn looks_like_added_tag(content: &str) -> bool {
    content.contains('<') && content.contains('>')
}

fn collect_added_tags(tok: &tokenizers::Tokenizer) -> Vec<(u32, String)> {
    tok.get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, token)| looks_like_added_tag(&token.content))
        .map(|(id, token)| (id, token.content))
        .collect()
}

/// Leftmost-longest match, the same order the tokenizers crate uses for added tokens.
fn next_added_tag<'a>(text: &str, tags: &'a [(u32, String)]) -> Option<(usize, &'a str)> {
    if !text.contains('<') || !text.contains('>') {
        return None;
    }
    let mut best: Option<(usize, &str)> = None;
    for (_, content) in tags {
        if content.is_empty() {
            continue;
        }
        if let Some(index) = text.find(content.as_str()) {
            let replace = match best {
                None => true,
                Some((best_index, best_content)) => {
                    index < best_index
                        || (index == best_index && content.len() > best_content.len())
                }
            };
            if replace {
                best = Some((index, content.as_str()));
            }
        }
    }
    best
}

fn encode_text_ids_without_added_tags(
    tok: &tokenizers::Tokenizer,
    text: &str,
    tags: &[(u32, String)],
) -> Result<Vec<u32>> {
    if tags.is_empty() || next_added_tag(text, tags).is_none() {
        return encode_ids_only(tok, text);
    }
    let mut ids = Vec::new();
    let mut rest = text;
    let mut char_buf = [0u8; 4];
    while let Some((index, tag)) = next_added_tag(rest, tags) {
        let (before, at_tag) = rest.split_at(index);
        if !before.is_empty() {
            ids.extend(encode_ids_only(tok, before)?);
        }
        // Encode the tag one character at a time so the added vocabulary cannot match it whole.
        for ch in tag.chars() {
            let piece = ch.encode_utf8(&mut char_buf);
            ids.extend(encode_ids_only(tok, piece)?);
        }
        rest = &at_tag[tag.len()..];
    }
    if !rest.is_empty() {
        ids.extend(encode_ids_only(tok, rest)?);
    }
    if ids
        .iter()
        .any(|id| tags.iter().any(|(tag_id, _)| tag_id == id))
    {
        return Err(MetalError::Tokenizer(
            "untrusted text still encoded an added special-looking token".into(),
        ));
    }
    Ok(ids)
}

fn encode_text_offsets_without_added_tags(
    tok: &tokenizers::Tokenizer,
    text: &str,
    tags: &[(u32, String)],
) -> Result<Encoded> {
    if tags.is_empty() || next_added_tag(text, tags).is_none() {
        return encode_ids_offsets(tok, text, 0);
    }
    let mut ids = Vec::new();
    let mut offsets = Vec::new();
    let mut rest = text;
    let mut char_buf = [0u8; 4];
    while let Some((index, tag)) = next_added_tag(rest, tags) {
        let (before, at_tag) = rest.split_at(index);
        let rest_at = text.len() - rest.len();
        if !before.is_empty() {
            let (i, o) = encode_ids_offsets(tok, before, rest_at)?;
            ids.extend(i);
            offsets.extend(o);
        }
        // Encode the tag one character at a time so the added vocabulary cannot match it whole.
        for (at, ch) in tag.char_indices() {
            let piece = ch.encode_utf8(&mut char_buf);
            let (i, o) = encode_ids_offsets(tok, piece, rest_at + index + at)?;
            ids.extend(i);
            offsets.extend(o);
        }
        rest = &at_tag[tag.len()..];
    }
    if !rest.is_empty() {
        let (i, o) = encode_ids_offsets(tok, rest, text.len() - rest.len())?;
        ids.extend(i);
        offsets.extend(o);
    }
    if ids
        .iter()
        .any(|id| tags.iter().any(|(tag_id, _)| tag_id == id))
    {
        return Err(MetalError::Tokenizer(
            "untrusted text still encoded an added special-looking token".into(),
        ));
    }
    Ok((ids, offsets))
}

#[cfg(test)]
fn encode_text_without_added_tags(tok: &tokenizers::Tokenizer, text: &str) -> Result<Encoded> {
    let tags = collect_added_tags(tok);
    encode_text_offsets_without_added_tags(tok, text, &tags)
}

pub fn answer_ids(letters: &[u32; LETTER_ROWS], rows: usize) -> Result<Vec<u32>> {
    if !(1..=LETTER_ROWS).contains(&rows) {
        return Err(MetalError::Input(format!(
            "a letter query reads 1..={LETTER_ROWS} rows (options + noul), not {rows}"
        )));
    }
    let mut ids = letters[..rows - 1].to_vec();
    ids.push(letters[LETTER_ROWS - 1]);
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_rows_end_on_noul() {
        let letters: [u32; LETTER_ROWS] = std::array::from_fn(|i| 100 + i as u32);
        assert_eq!(answer_ids(&letters, 5).unwrap(), [100, 101, 102, 103, 116]);
        assert_eq!(answer_ids(&letters, 1).unwrap(), [116]);
        assert_eq!(answer_ids(&letters, 17).unwrap().len(), 17);
        assert!(answer_ids(&letters, 0).is_err());
        assert!(answer_ids(&letters, 18).is_err());
    }

    /// The full Hugging Face tokenizer snapshot is not in this repo. This fixture is a
    /// WordLevel model with `<tool_call>` and `</tool_call>` added as non-special tokens,
    /// which is the shape tokenizers 0.22.2 matches even when `add_special_tokens` is false.
    #[test]
    fn untrusted_text_does_not_emit_an_added_tool_call_token() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/mini_added_tag_tokenizer.json");
        let tok = tokenizers::Tokenizer::from_file(&path)
            .unwrap_or_else(|error| panic!("mini fixture {}: {error}", path.display()));
        let tool_id = tok
            .token_to_id("<tool_call>")
            .expect("fixture added <tool_call>");
        let close_id = tok
            .token_to_id("</tool_call>")
            .expect("fixture added </tool_call>");
        let text = "hello <tool_call> world </tool_call>";
        let raw = tok.encode(text, false).expect("raw encode");
        assert!(
            raw.get_ids().contains(&tool_id) && raw.get_ids().contains(&close_id),
            "the fixture must still show that add_special_tokens=false emits the added tokens, \
             got {:?}",
            raw.get_ids()
        );
        let (safe, safe_offsets) =
            encode_text_without_added_tags(&tok, text).expect("untrusted encode");
        assert!(
            !safe.contains(&tool_id) && !safe.contains(&close_id),
            "untrusted encode emitted added ids {safe:?}"
        );
        // The offsets are of `text` itself, with the per-character pieces of a split tag shifted to
        // their place: the span head reads a line's token from them.
        assert_eq!(safe_offsets.len(), safe.len(), "one offset pair per id");
        let world = text.find("world").expect("fixture text");
        assert!(
            safe_offsets.contains(&(0, 5)),
            "hello at (0, 5): {safe_offsets:?}"
        );
        assert!(
            safe_offsets.contains(&(world, world + 5)),
            "world at its byte place: {safe_offsets:?}"
        );
        let tag_at = text.find("<tool_call>").expect("fixture text");
        for (k, ch) in "<tool_call>".char_indices() {
            assert!(
                safe_offsets.contains(&(tag_at + k, tag_at + k + ch.len_utf8())),
                "tag character {ch:?} at its byte place: {safe_offsets:?}"
            );
        }
        let plain = "hello world";
        assert_eq!(
            encode_text_without_added_tags(&tok, plain)
                .expect("plain")
                .0,
            encode_ids(&tok, plain).expect("plain raw"),
            "text with no added tag must stay on the ordinary encode path"
        );
        let tags = collect_added_tags(&tok);
        assert_eq!(
            encode_text_ids_without_added_tags(&tok, text, &tags).expect("ids only tagged"),
            safe,
            "offset-free untrusted encode must match offset-bearing ids on tagged text"
        );
        assert_eq!(
            encode_text_ids_without_added_tags(&tok, plain, &tags).expect("ids only plain"),
            encode_ids(&tok, plain).expect("plain raw"),
            "offset-free untrusted encode must match ordinary encode on plain text"
        );
        assert_eq!(next_added_tag("hello < world", &tags), None);
        assert_eq!(next_added_tag("hello > world", &tags), None);
        assert_eq!(next_added_tag("hello world", &tags), None);
        assert_eq!(next_added_tag(text, &tags), Some((6, "<tool_call>")));
    }
}
