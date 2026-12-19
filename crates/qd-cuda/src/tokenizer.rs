//! Tokenizer wrapper for `qd-cuda`, enforcing the same 17-letter (`A`..`P` + noul) answer-id
//! contract and untrusted-text encoding as `qd-metal`.

use std::path::Path;

use qd_runtime::render::{NOUL_LETTER, OPTION_LETTERS};

use crate::error::{CudaError, Result};

/// 16 option letters (`A`..`P`) plus the reserved noul token.
pub const LETTER_ROWS: usize = OPTION_LETTERS.len() + 1;

/// Token IDs and each token's `(start, end)` byte offsets in the encoded text.
pub type Encoded = (Vec<u32>, Vec<(usize, usize)>);

/// Loaded Hugging Face `tokenizer.json` with verified answer-letter token IDs.
pub struct QwenTokenizer {
    tok: tokenizers::Tokenizer,
    letter_ids: [u32; LETTER_ROWS],
    file_hash: String,
}

impl QwenTokenizer {
    /// Load `<snapshot>/tokenizer.json` and resolve every answer-letter token ID.
    pub fn load(snapshot: &Path) -> Result<Self> {
        let path = snapshot.join("tokenizer.json");
        let bytes = std::fs::read(&path)
            .map_err(|e| CudaError::Tokenizer(format!("{}: {e}", path.display())))?;
        let file_hash = qd_runtime::hex(&qd_runtime::sha256(&bytes));
        let tok = tokenizers::Tokenizer::from_bytes(&bytes)
            .map_err(|e| CudaError::Tokenizer(format!("{}: {e}", path.display())))?;

        let mut letter_ids = [0u32; LETTER_ROWS];
        for (i, ch) in OPTION_LETTERS.iter().enumerate() {
            let s = ch.to_string();
            let id = single_token_id(&tok, &s)?;
            letter_ids[i] = id;
        }
        letter_ids[LETTER_ROWS - 1] = single_token_id(&tok, &NOUL_LETTER.to_string())?;

        Ok(Self {
            tok,
            letter_ids,
            file_hash,
        })
    }

    /// SHA-256 hex digest of `tokenizer.json`.
    pub fn file_hash(&self) -> &str {
        &self.file_hash
    }

    /// The 17 answer token IDs (`A`..`P`, then noul).
    pub fn letter_ids(&self) -> [u32; LETTER_ROWS] {
        self.letter_ids
    }

    /// Answer token IDs for a `rows`-row letter query (`rows - 1` option letters, then noul).
    pub fn answer_ids(&self, rows: usize) -> Result<Vec<u32>> {
        if !(1..=LETTER_ROWS).contains(&rows) {
            return Err(CudaError::Input(format!(
                "a letter query reads 1..={LETTER_ROWS} rows (options + noul), not {rows}"
            )));
        }
        let mut ids = self.letter_ids[..rows - 1].to_vec();
        ids.push(self.letter_ids[LETTER_ROWS - 1]);
        Ok(ids)
    }

    /// Encode text into token IDs (without adding special tokens).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tok
            .encode(text, false)
            .map_err(|e| CudaError::Tokenizer(format!("encode: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encode text into token IDs and byte offsets.
    pub fn encode_with_offsets(&self, text: &str) -> Result<Encoded> {
        let enc = self
            .tok
            .encode(text, false)
            .map_err(|e| CudaError::Tokenizer(format!("encode: {e}")))?;
        Ok((enc.get_ids().to_vec(), enc.get_offsets().to_vec()))
    }
}

impl qd_runtime::window::PromptEncoder for QwenTokenizer {
    fn encode_with_offsets(
        &self,
        text: &str,
    ) -> std::result::Result<(Vec<u32>, Vec<(usize, usize)>), String> {
        QwenTokenizer::encode_with_offsets(self, text).map_err(|e| e.to_string())
    }
}

fn single_token_id(tok: &tokenizers::Tokenizer, piece: &str) -> Result<u32> {
    if let Some(id) = tok.token_to_id(piece) {
        return Ok(id);
    }
    let enc = tok
        .encode(piece, false)
        .map_err(|e| CudaError::Tokenizer(format!("encode `{piece}`: {e}")))?;
    match enc.get_ids() {
        [id] => Ok(*id),
        other => Err(CudaError::Tokenizer(format!(
            "answer token `{piece}` encoded to {} ids ({other:?}), expected 1",
            other.len()
        ))),
    }
}
