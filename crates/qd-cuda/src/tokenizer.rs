//! Tokenizer wrapper for `qd-cuda`, implementing [`qd_runtime::window::PromptEncoder`].

use std::path::Path;

use qd_runtime::render::{NOUL_LETTER, OPTION_LETTERS};

use crate::error::{CudaServeError, Result};

/// Rows of the letter slice: 16 option letters (`A`..`P`) + noul (`Z`).
pub const LETTER_ROWS: usize = 17;

/// Token ids and each token's `(start, end)` byte offsets in the input text.
pub type Encoded = (Vec<u32>, Vec<(usize, usize)>);

/// Hugging Face `tokenizer.json` wrapper for CUDA serving.
pub struct CudaTokenizer {
    inner: tokenizers::Tokenizer,
    letter_ids: [u32; LETTER_ROWS],
    hash: String,
}

impl CudaTokenizer {
    /// Load `tokenizer.json` and validate that every answer letter (`A`..`P`, `Z`) encodes to
    /// exactly one distinct token id.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| CudaServeError::Tokenizer(format!("{}: {e}", path.display())))?;
        let inner = tokenizers::Tokenizer::from_bytes(&bytes)
            .map_err(|e| CudaServeError::Tokenizer(format!("{}: {e}", path.display())))?;
        let mut t = Self {
            inner,
            letter_ids: [0; LETTER_ROWS],
            hash: qd_runtime::hex(&qd_runtime::sha256(&bytes)),
        };
        let letters = OPTION_LETTERS
            .iter()
            .copied()
            .chain(std::iter::once(NOUL_LETTER));
        for (row, letter) in letters.enumerate() {
            let text = char::from(letter).to_string();
            let (ids, _) = t.encode_with_offsets(&text)?;
            let [id] = ids.as_slice() else {
                return Err(CudaServeError::Tokenizer(format!(
                    "letter {text:?} encodes to {ids:?}, expected exactly one token"
                )));
            };
            if t.letter_ids[..row].contains(id) {
                return Err(CudaServeError::Tokenizer(format!(
                    "letter {text:?} shares token id {id} with an earlier letter"
                )));
            }
            t.letter_ids[row] = *id;
        }
        Ok(t)
    }

    pub fn hash(&self) -> &str {
        &self.hash
    }

    pub fn letter_ids(&self) -> &[u32; LETTER_ROWS] {
        &self.letter_ids
    }

    /// Answer token ids for `rows` choices (`rows - 1` option letters followed by noul `Z`).
    pub fn answer_ids(&self, rows: usize) -> Result<Vec<u32>> {
        if !(2..=LETTER_ROWS).contains(&rows) {
            return Err(CudaServeError::Tokenizer(format!(
                "letter query rows must be in 2..={LETTER_ROWS}, got {rows}"
            )));
        }
        let mut out = Vec::with_capacity(rows);
        out.extend_from_slice(&self.letter_ids[..rows - 1]);
        out.push(self.letter_ids[LETTER_ROWS - 1]);
        Ok(out)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with_offsets(text).map(|(ids, _)| ids)
    }

    pub fn encode_with_offsets(&self, text: &str) -> Result<Encoded> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| CudaServeError::Tokenizer(format!("encode failed: {e}")))?;
        Ok((enc.get_ids().to_vec(), enc.get_offsets().to_vec()))
    }
}

impl qd_runtime::window::PromptEncoder for CudaTokenizer {
    fn encode_with_offsets(
        &self,
        text: &str,
    ) -> std::result::Result<(Vec<u32>, Vec<(usize, usize)>), String> {
        CudaTokenizer::encode_with_offsets(self, text).map_err(|e| e.to_string())
    }
}
