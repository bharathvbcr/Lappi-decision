//! Reject-on-match secret and PII screening for source code, text, and commit diffs, plus the
//! `qd-prep screen` wire protocol for Python pipelines.
//!
//! The screening rules themselves live in [`qd_runtime::code_screen`] so `qd-prep`, `qd-mutate`,
//! `qd-preflight`, and `qd-runtime` share one implementation and one oracle. This module
//! re-exports every screening symbol and implements the `QDPSRN01` / `QDPSOK01` batch frame
//! exposed by `qd-prep screen --input IN --output OUT` (`python/qd_data/code_screen.py`).

pub use qd_runtime::code_screen::{
    CodeRefusal, SECRET_PREFIXES, has_code_email, has_code_phone, screen_code, screen_code_fields,
    screen_json_strings, secret_like_prefix, shannon_entropy,
};

use crate::wire::Cursor;

/// Wire request magic for `qd-prep screen --input IN --output OUT` (little-endian).
///
/// Format:
/// ```text
/// magic[8] = "QDPSRN01" | n_records: u64
/// per record:
///   n_fields: u32
///   per field:
///     byte_len: u32 | utf8_bytes[byte_len]
/// ```
pub const INPUT_MAGIC: &[u8; 8] = b"QDPSRN01";
/// Wire reply magic for `qd-prep screen --input IN --output OUT` (little-endian).
///
/// Format:
/// ```text
/// magic[8] = "QDPSOK01" | n_records: u64
/// per record:
///   verdict: u8 (0 = clean, 1 = secret_like, 2 = pii_email, 3 = pii_phone)
///   detail_len: u16 | detail_utf8[detail_len]
/// ```
pub const OUTPUT_MAGIC: &[u8; 8] = b"QDPSOK01";
/// Upper bound on one `qd-prep screen` request file (1 GiB).
pub const MAX_INPUT_BYTES: u64 = 1 << 30;
/// Upper bound on records per `qd-prep screen` request.
pub const MAX_RECORDS: u64 = 1 << 24;
/// Upper bound on fields per record in one `qd-prep screen` request.
pub const MAX_FIELDS_PER_RECORD: u32 = 1 << 16;

const VERDICT_CLEAN: u8 = 0;
const VERDICT_SECRET_LIKE: u8 = 1;
const VERDICT_PII_EMAIL: u8 = 2;
const VERDICT_PII_PHONE: u8 = 3;

/// Parse a `QDPSRN01` batch screening request into per-record UTF-8 field slices.
pub fn parse_screen_request(buf: &[u8]) -> Result<Vec<Vec<&str>>, String> {
    let mut cur = Cursor::new(buf);
    let magic_range = cur.take(8, "screen request magic")?;
    let magic = &buf[magic_range];
    if magic != INPUT_MAGIC {
        return Err(format!(
            "screen request magic mismatch: expected {INPUT_MAGIC:?}, got {magic:?}"
        ));
    }
    let n_records_u64 = cur.u64("n_records")?;
    if n_records_u64 > MAX_RECORDS {
        return Err(format!(
            "screen request has {n_records_u64} records, over MAX_RECORDS={MAX_RECORDS}"
        ));
    }
    let n_records = usize::try_from(n_records_u64)
        .map_err(|_| format!("n_records {n_records_u64} overflows usize"))?;
    let mut records = Vec::with_capacity(n_records.min(65_536));
    for rec_idx in 0..n_records {
        let n_fields = cur.u32("n_fields")?;
        if n_fields > MAX_FIELDS_PER_RECORD {
            return Err(format!(
                "record {rec_idx} has {n_fields} fields, over MAX_FIELDS_PER_RECORD={MAX_FIELDS_PER_RECORD}"
            ));
        }
        let mut fields = Vec::with_capacity(n_fields as usize);
        for field_idx in 0..n_fields {
            let byte_len = cur.u32("field byte_len")? as usize;
            let raw_range = cur.take(byte_len, "field utf8 bytes")?;
            let text = std::str::from_utf8(&buf[raw_range]).map_err(|e| {
                format!("record {rec_idx} field {field_idx} is not valid UTF-8: {e}")
            })?;
            fields.push(text);
        }
        records.push(fields);
    }
    if cur.at != buf.len() {
        return Err(format!(
            "screen request has {} trailing byte(s) after {n_records} record(s)",
            buf.len() - cur.at
        ));
    }
    Ok(records)
}

/// Encode per-record screening verdicts as a `QDPSOK01` reply.
pub fn encode_screen_reply(verdicts: &[Option<CodeRefusal>]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(16 + verdicts.len() * 4);
    out.extend_from_slice(OUTPUT_MAGIC);
    out.extend_from_slice(&(verdicts.len() as u64).to_le_bytes());
    for verdict in verdicts {
        match verdict {
            None => {
                out.push(VERDICT_CLEAN);
                out.extend_from_slice(&0u16.to_le_bytes());
            }
            Some(CodeRefusal::SecretLike(detail)) => {
                let d = detail.as_bytes();
                let dlen = u16::try_from(d.len())
                    .map_err(|_| format!("secret detail length {} overflows u16", d.len()))?;
                out.push(VERDICT_SECRET_LIKE);
                out.extend_from_slice(&dlen.to_le_bytes());
                out.extend_from_slice(d);
            }
            Some(CodeRefusal::PiiEmail) => {
                out.push(VERDICT_PII_EMAIL);
                out.extend_from_slice(&0u16.to_le_bytes());
            }
            Some(CodeRefusal::PiiPhone) => {
                out.push(VERDICT_PII_PHONE);
                out.extend_from_slice(&0u16.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Execute `qd-prep screen`: parse `QDPSRN01`, screen every record deterministically across
/// `threads`, and encode `QDPSOK01`.
pub fn run_screen(buf: &[u8], threads: usize) -> Result<(Vec<u8>, String), String> {
    let records = parse_screen_request(buf)?;
    let n = records.len();
    let workers = threads.max(1).min(n.max(1));
    let mut verdicts: Vec<Option<CodeRefusal>> = vec![None; n];

    if workers == 1 || n < 64 {
        for (slot, fields) in verdicts.iter_mut().zip(&records) {
            *slot = screen_code_fields(fields);
        }
    } else {
        let chunk_size = n.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut rest = verdicts.as_mut_slice();
            let mut offset = 0usize;
            while !rest.is_empty() {
                let take = chunk_size.min(rest.len());
                let (out_chunk, tail) = rest.split_at_mut(take);
                rest = tail;
                let in_chunk = &records[offset..offset + take];
                offset += take;
                scope.spawn(move || {
                    for (slot, fields) in out_chunk.iter_mut().zip(in_chunk) {
                        *slot = screen_code_fields(fields);
                    }
                });
            }
        });
    }

    let refused = verdicts.iter().filter(|v| v.is_some()).count();
    let bytes = encode_screen_reply(&verdicts)?;
    Ok((
        bytes,
        format!("qd-prep screen: {n} record(s), {refused} refused on {workers} thread(s)"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_request(records: &[Vec<&str>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(INPUT_MAGIC);
        out.extend_from_slice(&(records.len() as u64).to_le_bytes());
        for fields in records {
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for f in fields {
                out.extend_from_slice(&(f.len() as u32).to_le_bytes());
                out.extend_from_slice(f.as_bytes());
            }
        }
        out
    }

    #[test]
    fn run_screen_wire_roundtrip_and_thread_determinism() {
        let secret = concat!("sk_li", "ve_0123456789abcdef");
        let mut records: Vec<Vec<&str>> = Vec::new();
        for i in 0..100 {
            match i % 4 {
                0 => records.push(vec!["fn clean() {}", "@MainActor"]),
                1 => records.push(vec!["ok", secret]),
                2 => records.push(vec!["// alice@example.com"]),
                _ => records.push(vec!["tel: (415) 555-1234"]),
            }
        }
        let req = encode_request(&records);
        let (reply_1, _) = run_screen(&req, 1).expect("single-thread");
        let (reply_4, _) = run_screen(&req, 4).expect("multi-thread");
        assert_eq!(reply_1, reply_4, "verdicts must be thread-count invariant");
        assert_eq!(&reply_1[..8], OUTPUT_MAGIC);
        let count = u64::from_le_bytes(reply_1[8..16].try_into().unwrap());
        assert_eq!(count, 100);
    }

    #[test]
    fn parse_screen_request_refuses_bad_magic_and_trailing_bytes() {
        let mut bad_magic = encode_request(&[vec!["clean"]]);
        bad_magic[0] = b'X';
        assert!(parse_screen_request(&bad_magic).is_err());

        let mut trailing = encode_request(&[vec!["clean"]]);
        trailing.push(0);
        assert!(parse_screen_request(&trailing).is_err());
    }
}
