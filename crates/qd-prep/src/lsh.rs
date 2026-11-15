//! Banded LSH candidate pairs: `qd_data.minhash.candidate_pairs`, pair for pair.
//!
//! The reference buckets every key of every band by `blake2b(b"|".join(v.to_bytes(8, "big")
//! for v in sig[lo:hi]), digest_size=16)`, walks the buckets of a band in the order their
//! first member arrived, sorts each bucket's keys, and adds every pair `(members[i],
//! members[j])`, `i < j`, to one set -- returning as soon as the set holds more than
//! `max_pairs`, with `truncated` true. This module does exactly that, in that order, so even a
//! truncated answer is the reference's set. Only the hashing runs on several threads (each
//! key's digest is independent of every other's); the bucket walk is sequential.
//!
//! It was 24.6 of the 78 s of the phase-4 `ft_splits` rebuild on the Mac (2026-10-01, one
//! unprofiled run at load ~40): a per-key, per-band Python loop of `int.to_bytes`,
//! `bytes.join` and `hashlib`, run twice per rebuild (`dedupe`'s content units, `split`'s
//! rows), and a `tools/real_ft_run.py` prelude with `--ood` rebuilds twice (the corpus and the
//! OOD record).
//!
//! Request (`QDPLSIN1`), little-endian throughout:
//!
//! ```text
//! magic 8 | bands u32 | rows u32 | max_pairs u64 | n_keys u64
//!         | n_keys x u32 key lengths | the keys' bytes, concatenated
//!         | signatures n_keys x (bands * rows) u64, key-major (only the banded prefix)
//! ```
//!
//! A `QDPLSIN2` request is the same with `| min_agreement_permille u32` after `rows`: v6's
//! prefilter (`BandConfig.min_agreement_permille`, GAP-DEDUPE-LSH-BAND-CANDIDATES-NOT-
//! DUPLICATES-2026-10-03). A pair a band proposes is then added only if the two keys' banded
//! values agree on `agree * 1000 >= permille * (bands * rows)` positions -- the reference's
//! integer comparison -- and a rejected pair never counts toward `max_pairs`. A `QDPLSIN1`
//! request is a permille of zero: no prefilter, v5's search exactly.
//!
//! Reply (`QDPLSOK1`): `magic 8 | truncated u8 | n_pairs u64 | n_pairs x (lo u32, hi u32)`, key
//! indices in the order the reference added the pairs, `key[lo] < key[hi]` bytewise.
//!
//! **Crossing pairs** (`QDPLSIN3`, Fable's ruling 2 of 2026-11-09,
//! `AUDIT/ojas-train-readiness-2026-11-09/fable-rulings-2026-11-09.md`). `qd_data.split`'s
//! cross-split checks ask only which candidate pairs cross a repo split (and, for the composed
//! file-level check, have a composed end). Returning every candidate pair to Python, which then
//! holds them as a set of string tuples, is what bounded the composed-file search at 12.5
//! million pairs. A `QDPLSIN3` request is a `QDPLSIN2` request followed by
//! `n_keys x u32 split label | n_keys x u8 touch flag`. The search is the same walk (same
//! pairs, same order, same `max_pairs` truncation over ALL candidates), and the reply
//! (`QDPLSOK2`) is
//! `magic 8 | truncated u8 | n_candidates u64 | n_crossing u64 | n_crossing x (lo u32, hi u32)`:
//! the count of every candidate pair, and only the pairs whose labels differ and one of whose
//! keys has its touch flag set (all flags set is `only_pairs_touching=None`), in the order
//! the walk added them.
//!
//! Keys are opaque bytes, ordered bytewise. The caller encodes each `str` key with UTF-8 and
//! `surrogatepass`, which writes every code point (a lone surrogate included) in UTF-8's bit
//! layout, so bytewise order is Python's code-point order for `str`. A bands or rows of zero
//! is the reference's too: no bands bands nothing, and zero rows hashes the empty chunk, so
//! every key shares every band's one bucket.

use std::collections::{HashMap, HashSet};

use crate::blake2b::Keyed;
use crate::wire::Cursor;

pub const INPUT_MAGIC: &[u8; 8] = b"QDPLSIN1";
/// The request with the agreement prefilter (see the module docs).
pub const INPUT_MAGIC_V2: &[u8; 8] = b"QDPLSIN2";
pub const OUTPUT_MAGIC: &[u8; 8] = b"QDPLSOK1";
/// The crossing-pairs request (see the module docs).
pub const INPUT_MAGIC_V3: &[u8; 8] = b"QDPLSIN3";
/// The crossing-pairs reply.
pub const OUTPUT_MAGIC_V2: &[u8; 8] = b"QDPLSOK2";
/// A per-mille prefilter cannot ask for more than every position.
pub const MAX_AGREEMENT_PERMILLE: u32 = 1000;
/// The phase-4 rebuild's largest call is ~280 thousand keys of 128 values, ~290 MB; J1's is
/// about twice that. 4 GiB is far past either: ~4.2 million keys of 128 u64 values. (It was
/// the MinHash request's bound too until that one went to 16 GiB for v5's shingle bytes.)
pub const MAX_INPUT_BYTES: u64 = 4 << 30;
/// Keys per call. Reply indices are u32.
pub const MAX_KEYS: u64 = 1 << 31;
/// `choose_bands` picks `bands * rows <= num_perm`, and `DataConfig` signs 128 permutations.
/// Bands and rows are each bounded by it as well, so zero rows cannot ask for 2^32 bands.
pub const MAX_BANDED_VALUES: u64 = 4096;
/// `qd_data.dedupe.DEFAULT_MAX_CANDIDATE_PAIRS` is five million; a bound far past it still
/// keeps the reply (8 bytes a pair) under a few GiB.
pub const MAX_PAIRS: u64 = 1 << 28;

/// A parsed request: the banding, the bound, each key's bytes and the banded signatures.
#[derive(Debug)]
pub struct Request<'b> {
    pub bands: usize,
    pub rows: usize,
    pub max_pairs: u64,
    pub keys: Vec<&'b [u8]>,
    /// `keys.len() x (bands * rows)` values, key-major.
    pub values: Vec<u64>,
    /// The agreement prefilter in per mille of `bands * rows`; 0 is none.
    pub min_agreement_permille: u32,
    /// A `QDPLSIN3` request's per-key split labels and touch flags.
    pub crossing: Option<Crossing>,
}

/// Which pairs a `QDPLSIN3` request returns: labels differ and one end is flagged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Crossing {
    pub labels: Vec<u32>,
    pub touch: Vec<bool>,
}

/// [`Request::crossing_pairs`]'s answer: the candidate total, the crossing pairs in walk order,
/// and whether the walk stopped past `max_pairs`.
pub type CrossingAnswer = (u64, Vec<(u32, u32)>, bool);

impl Crossing {
    /// Whether `(a, b)` crosses a split with a flagged end.
    pub fn keeps(&self, (a, b): (u32, u32)) -> bool {
        let (a, b) = (a as usize, b as usize);
        self.labels[a] != self.labels[b] && (self.touch[a] || self.touch[b])
    }
}

/// Parse and validate a request. Nothing is hashed until all of it has been read.
pub fn parse(buf: &[u8]) -> Result<Request<'_>, String> {
    if buf.len() as u64 > MAX_INPUT_BYTES {
        return Err(format!(
            "input is {} bytes; the bound is {MAX_INPUT_BYTES}",
            buf.len()
        ));
    }
    let mut c = Cursor::new(buf);
    let magic = c.take(8, "the magic")?;
    let (prefiltered, crossing) = match &buf[magic] {
        m if m == INPUT_MAGIC => (false, false),
        m if m == INPUT_MAGIC_V2 => (true, false),
        m if m == INPUT_MAGIC_V3 => (true, true),
        _ => {
            return Err(format!(
                "input does not start with {:?}, {:?} or {:?}",
                String::from_utf8_lossy(INPUT_MAGIC),
                String::from_utf8_lossy(INPUT_MAGIC_V2),
                String::from_utf8_lossy(INPUT_MAGIC_V3)
            ));
        }
    };
    let bands = c.u32("bands")? as u64;
    let rows = c.u32("rows")? as u64;
    if bands > MAX_BANDED_VALUES || rows > MAX_BANDED_VALUES || bands * rows > MAX_BANDED_VALUES {
        return Err(format!(
            "{bands} bands of {rows} rows: each, and their product, must be at most \
             {MAX_BANDED_VALUES}"
        ));
    }
    let min_agreement_permille = if prefiltered {
        let p = c.u32("min_agreement_permille")?;
        if p > MAX_AGREEMENT_PERMILLE {
            return Err(format!(
                "min_agreement_permille {p}; the bound is {MAX_AGREEMENT_PERMILLE}"
            ));
        }
        p
    } else {
        0
    };
    let max_pairs = c.u64("max_pairs")?;
    if max_pairs > MAX_PAIRS {
        return Err(format!("max_pairs {max_pairs}; the bound is {MAX_PAIRS}"));
    }
    let n_keys = c.u64("n_keys")?;
    if n_keys > MAX_KEYS {
        return Err(format!("{n_keys} keys; the bound is {MAX_KEYS}"));
    }
    // The lengths are taken before anything is allocated for them, so a header claiming more
    // keys than the file holds is refused by the cursor, not by the allocator.
    let lengths = c.take(n_keys as usize * 4, "key lengths")?;
    let mut keys = Vec::with_capacity(n_keys as usize);
    for len in buf[lengths].as_chunks::<4>().0 {
        let range = c.take(u32::from_le_bytes(*len) as usize, "key bytes")?;
        keys.push(&buf[range]);
    }
    let width = (bands * rows) as usize;
    let n_values = keys
        .len()
        .checked_mul(width)
        .ok_or("the signature count overflows")?;
    let raw = c.take(
        n_values
            .checked_mul(8)
            .ok_or("the signature bytes overflow")?,
        "signatures",
    )?;
    let crossing = if crossing {
        let labels = c.take(keys.len() * 4, "split labels")?;
        let touch = c.take(keys.len(), "touch flags")?;
        let touch: Vec<bool> = buf[touch]
            .iter()
            .map(|&f| match f {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(format!("a touch flag of {other}; 0 or 1")),
            })
            .collect::<Result<_, _>>()?;
        Some(Crossing {
            labels: buf[labels]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect(),
            touch,
        })
    } else {
        None
    };
    if c.at != buf.len() {
        return Err(format!(
            "{} bytes follow the last of {n_keys} signatures; refusing a file that is not \
             exactly what its header describes",
            buf.len() - c.at
        ));
    }
    let values = buf[raw]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| u64::from_le_bytes(*v))
        .collect();
    Ok(Request {
        bands: bands as usize,
        rows: rows as usize,
        max_pairs,
        keys,
        values,
        min_agreement_permille,
        crossing,
    })
}

impl Request<'_> {
    /// Every key's 16-byte digest for `band`, in key order, on up to `threads` threads.
    fn band_digests(&self, band: usize, threads: usize, hasher: &Keyed) -> Vec<[u8; 16]> {
        let width = self.bands * self.rows;
        let (lo, hi) = (band * self.rows, (band + 1) * self.rows);
        let mut out = vec![[0u8; 16]; self.keys.len()];
        if out.is_empty() {
            return out;
        }
        let threads = threads.clamp(1, out.len());
        let per = out.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for (chunk_index, slots) in out.chunks_mut(per).enumerate() {
                scope.spawn(move || {
                    // `b"|".join(v.to_bytes(8, "big") for v in sig[lo:hi])`.
                    let mut chunk = Vec::with_capacity(self.rows * 9);
                    for (offset, slot) in slots.iter_mut().enumerate() {
                        let key = chunk_index * per + offset;
                        let sig = &self.values[key * width..(key + 1) * width];
                        chunk.clear();
                        for (j, v) in sig[lo..hi].iter().enumerate() {
                            if j > 0 {
                                chunk.push(b'|');
                            }
                            chunk.extend_from_slice(&v.to_be_bytes());
                        }
                        slot.copy_from_slice(&hasher.digest(&chunk));
                    }
                });
            }
        });
        out
    }

    /// Whether keys `a` and `b` pass the agreement prefilter: their banded values agree on
    /// `agree * 1000 >= permille * width` positions, in integers, as the reference compares.
    fn agrees(&self, a: u32, b: u32) -> bool {
        let width = self.bands * self.rows;
        let (sa, sb) = (
            &self.values[a as usize * width..(a as usize + 1) * width],
            &self.values[b as usize * width..(b as usize + 1) * width],
        );
        let agree = sa.iter().zip(sb).filter(|(x, y)| x == y).count() as u64;
        agree * 1000 >= u64::from(self.min_agreement_permille) * width as u64
    }

    /// The reference's pairs, in the order it added them, and whether it stopped at
    /// `max_pairs`. The result does not depend on `threads`.
    pub fn candidate_pairs(&self, threads: usize) -> Result<(Vec<(u32, u32)>, bool), String> {
        let mut order: Vec<(u32, u32)> = Vec::new();
        let (_, truncated) = self.walk(threads, |pair| order.push(pair))?;
        Ok((order, truncated))
    }

    /// `candidate_pairs`' walk, handing each pair to `on_pair` in the order the reference adds
    /// it. Returns how many pairs were added and whether the walk stopped past `max_pairs`.
    /// The walk holds the set of pairs seen (as the reference does), not their order.
    pub fn walk(
        &self,
        threads: usize,
        mut on_pair: impl FnMut((u32, u32)),
    ) -> Result<(u64, bool), String> {
        let hasher = Keyed::new(&[], 16)?;
        let mut seen: HashSet<(u32, u32)> = HashSet::new();
        // Pairs the prefilter turned down, so a pair two bands propose is compared once.
        let mut rejected: HashSet<(u32, u32)> = HashSet::new();
        let mut added: u64 = 0;
        for band in 0..self.bands {
            let digests = self.band_digests(band, threads, &hasher);
            // Buckets in the order their first member arrived: a Python dict's iteration.
            let mut slot_of: HashMap<[u8; 16], usize> = HashMap::new();
            let mut buckets: Vec<Vec<u32>> = Vec::new();
            for (key, digest) in digests.iter().enumerate() {
                let slot = *slot_of.entry(*digest).or_insert_with(|| {
                    buckets.push(Vec::new());
                    buckets.len() - 1
                });
                buckets[slot].push(key as u32);
            }
            for mut members in buckets {
                if members.len() < 2 {
                    continue;
                }
                members.sort_by(|a, b| self.keys[*a as usize].cmp(self.keys[*b as usize]));
                for i in 0..members.len() {
                    for j in i + 1..members.len() {
                        let pair = (members[i], members[j]);
                        if self.min_agreement_permille > 0 && !seen.contains(&pair) {
                            if rejected.contains(&pair) {
                                continue;
                            }
                            if !self.agrees(pair.0, pair.1) {
                                rejected.insert(pair);
                                continue;
                            }
                        }
                        if seen.insert(pair) {
                            on_pair(pair);
                            added += 1;
                            if added > self.max_pairs {
                                return Ok((added, true));
                            }
                        }
                    }
                }
            }
        }
        Ok((added, false))
    }

    /// A `QDPLSIN3` request's answer: every candidate pair counted, the crossing ones kept in
    /// the walk's order, and whether the walk stopped past `max_pairs`.
    pub fn crossing_pairs(&self, threads: usize) -> Result<CrossingAnswer, String> {
        let crossing = self
            .crossing
            .as_ref()
            .ok_or("not a QDPLSIN3 request: it carries no split labels")?;
        let mut kept = Vec::new();
        let (n, truncated) = self.walk(threads, |pair| {
            if crossing.keeps(pair) {
                kept.push(pair);
            }
        })?;
        Ok((n, kept, truncated))
    }
}

/// A `QDPLSOK2` reply's bytes.
pub fn encode_crossing_output(n_candidates: u64, pairs: &[(u32, u32)], truncated: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 1 + 8 + 8 + pairs.len() * 8);
    out.extend_from_slice(OUTPUT_MAGIC_V2);
    out.push(u8::from(truncated));
    out.extend_from_slice(&n_candidates.to_le_bytes());
    out.extend_from_slice(&(pairs.len() as u64).to_le_bytes());
    for (lo, hi) in pairs {
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&hi.to_le_bytes());
    }
    out
}

/// The reply's bytes.
pub fn encode_output(pairs: &[(u32, u32)], truncated: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 1 + 8 + pairs.len() * 8);
    out.extend_from_slice(OUTPUT_MAGIC);
    out.push(u8::from(truncated));
    out.extend_from_slice(&(pairs.len() as u64).to_le_bytes());
    for (lo, hi) in pairs {
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&hi.to_le_bytes());
    }
    out
}

/// `qd-prep lsh`: request bytes in, reply bytes and a summary line out.
pub fn run_lsh(buf: &[u8], threads: usize) -> Result<(Vec<u8>, String), String> {
    let request = parse(buf)?;
    if request.crossing.is_some() {
        let (n, kept, truncated) = request.crossing_pairs(threads)?;
        return Ok((
            encode_crossing_output(n, &kept, truncated),
            format!(
                "qd-prep lsh: {} keys x {} bands of {} rows (agreement >= {} per mille) -> {n} \
                 pairs{}, {} crossing a split with a touched end, on {threads} thread(s)",
                request.keys.len(),
                request.bands,
                request.rows,
                request.min_agreement_permille,
                if truncated { " (truncated)" } else { "" },
                kept.len(),
            ),
        ));
    }
    let (pairs, truncated) = request.candidate_pairs(threads)?;
    Ok((
        encode_output(&pairs, truncated),
        format!(
            "qd-prep lsh: {} keys x {} bands of {} rows{} -> {} pairs{} on {threads} thread(s)",
            request.keys.len(),
            request.bands,
            request.rows,
            if request.min_agreement_permille > 0 {
                format!(
                    " (agreement >= {} per mille)",
                    request.min_agreement_permille
                )
            } else {
                String::new()
            },
            pairs.len(),
            if truncated { " (truncated)" } else { "" },
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(bands: u32, rows: u32, max_pairs: u64, keys: &[&str], sigs: &[Vec<u64>]) -> Vec<u8> {
        let mut out = INPUT_MAGIC.to_vec();
        out.extend_from_slice(&bands.to_le_bytes());
        out.extend_from_slice(&rows.to_le_bytes());
        out.extend_from_slice(&max_pairs.to_le_bytes());
        out.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for k in keys {
            out.extend_from_slice(&(k.len() as u32).to_le_bytes());
        }
        for k in keys {
            out.extend_from_slice(k.as_bytes());
        }
        for s in sigs {
            for v in s {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// A `QDPLSIN2` request: `request`'s bytes with the permille after `rows`.
    fn request_v2(
        bands: u32,
        rows: u32,
        permille: u32,
        max_pairs: u64,
        keys: &[&str],
        sigs: &[Vec<u64>],
    ) -> Vec<u8> {
        let v1 = request(bands, rows, max_pairs, keys, sigs);
        let mut out = INPUT_MAGIC_V2.to_vec();
        out.extend_from_slice(&v1[8..16]);
        out.extend_from_slice(&permille.to_le_bytes());
        out.extend_from_slice(&v1[16..]);
        out
    }

    fn pairs(buf: &[u8], threads: usize) -> (Vec<(u32, u32)>, bool) {
        parse(buf).unwrap().candidate_pairs(threads).unwrap()
    }

    /// `test_minhash._low_jaccard_band_twins`: band 0 shared, 38 of 128 positions agreeing.
    fn low_jaccard_band_twins() -> Vec<Vec<u64>> {
        let a: Vec<u64> = (0..128).collect();
        let b: Vec<u64> = (0..38).chain((0..90).map(|i| 10_000 + i)).collect();
        vec![a, b]
    }

    #[test]
    fn a_band_collision_at_low_jaccard_is_not_a_candidate_under_the_prefilter() {
        let sigs = low_jaccard_band_twins();
        assert_eq!(
            pairs(&request(16, 8, 10, &["a", "b"], &sigs), 2),
            (vec![(0, 1)], false)
        );
        assert_eq!(
            pairs(&request_v2(16, 8, 0, 10, &["a", "b"], &sigs), 2),
            (vec![(0, 1)], false),
            "a permille of zero is v5's search"
        );
        assert_eq!(
            pairs(&request_v2(16, 8, 650, 10, &["a", "b"], &sigs), 2),
            (vec![], false)
        );
    }

    #[test]
    fn the_prefilter_compares_whole_counts_at_the_boundary() {
        for (agree, want) in [(83u64, false), (84, true)] {
            let a: Vec<u64> = (0..128).collect();
            let b: Vec<u64> = (0..agree)
                .chain((0..128 - agree).map(|i| 10_000 + i))
                .collect();
            let got = pairs(&request_v2(16, 8, 650, 5, &["a", "b"], &[a, b]), 1);
            assert_eq!(!got.0.is_empty(), want, "{agree} of 128 agreeing");
        }
    }

    #[test]
    fn a_pair_the_prefilter_rejects_does_not_count_toward_the_bound() {
        // test_minhash.test_a_pair_the_prefilter_rejects_does_not_count_toward_the_bound.
        let mut keys: Vec<String> = (0..6).map(|i| format!("low{i}")).collect();
        let mut sigs: Vec<Vec<u64>> = (0..6u64)
            .map(|i| {
                (0..8)
                    .chain((0..120).map(|j| 1_000 * (i + 1) + j))
                    .collect()
            })
            .collect();
        let hi0: Vec<u64> = (0..128).map(|j| 5_000_000 + j).collect();
        let hi1: Vec<u64> = hi0[..100]
            .iter()
            .copied()
            .chain((0..28).map(|j| 9_000_000 + j))
            .collect();
        keys.extend(["hi0".to_string(), "hi1".to_string()]);
        sigs.extend([hi0, hi1]);
        let names: Vec<&str> = keys.iter().map(String::as_str).collect();
        assert!(pairs(&request(16, 8, 3, &names, &sigs), 1).1);
        assert_eq!(
            pairs(&request_v2(16, 8, 650, 3, &names, &sigs), 3),
            (vec![(6, 7)], false)
        );
    }

    #[test]
    fn a_permille_past_a_thousand_is_refused() {
        let bad = request_v2(1, 1, 1001, 3, &["a"], &[vec![1]]);
        assert!(parse(&bad).unwrap_err().contains("min_agreement_permille"));
        assert!(parse(&request_v2(1, 1, 1000, 3, &["a"], &[vec![1]])).is_ok());
    }

    #[test]
    fn keys_sharing_a_band_pair_up_in_key_order() {
        // b and a agree on band 0 only; c on band 1 with a. Pairs come out in band order,
        // each with the bytewise-smaller key first.
        let keys = ["b", "a", "c"];
        let sigs = [vec![1, 2, 3, 4], vec![1, 2, 9, 9], vec![7, 7, 9, 9]];
        let buf = request(2, 2, 100, &keys, &sigs);
        assert_eq!(pairs(&buf, 1), (vec![(1, 0), (1, 2)], false));
        assert_eq!(pairs(&buf, 3), (vec![(1, 0), (1, 2)], false));
    }

    #[test]
    fn a_pair_seen_in_two_bands_counts_once_and_the_bound_truncates() {
        let keys = ["k0", "k1", "k2"];
        let sigs = [vec![5, 5], vec![5, 5], vec![5, 5]];
        let all = request(2, 1, 100, &keys, &sigs);
        assert_eq!(pairs(&all, 2), (vec![(0, 1), (0, 2), (1, 2)], false));
        // The pair that crosses the bound is kept, as the reference's set.add precedes its check.
        assert_eq!(
            pairs(&request(2, 1, 1, &keys, &sigs), 1),
            (vec![(0, 1), (0, 2)], true)
        );
        assert_eq!(
            pairs(&request(2, 1, 0, &keys, &sigs), 1),
            (vec![(0, 1)], true)
        );
        assert!(!pairs(&request(2, 1, 3, &keys, &sigs), 1).1);
    }

    #[test]
    fn no_keys_no_pairs() {
        assert_eq!(pairs(&request(4, 2, 10, &[], &[]), 8), (vec![], false));
    }

    #[test]
    fn a_band_digest_is_pythons_blake2b_of_the_big_endian_chunk() {
        // hashlib.blake2b(b"|".join(v.to_bytes(8, "big") for v in sig[lo:hi]), digest_size=16)
        let hex = |d: &[u8; 16]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let hasher = Keyed::new(&[], 16).unwrap();
        let two = request(2, 1, 0, &["a", "b"], &[vec![1, 7], vec![u64::MAX, 7]]);
        let r = parse(&two).unwrap();
        assert_eq!(
            hex(&r.band_digests(1, 2, &hasher)[0]),
            "5ab07ffcb868c737f9ce09bfb5044208"
        );
        let wide = request(1, 2, 0, &["a"], &[vec![1, u64::MAX]]);
        let w = parse(&wide).unwrap();
        assert_eq!(
            hex(&w.band_digests(0, 1, &hasher)[0]),
            "584b6c118233cd4c469d6e0251d3569b"
        );
        let empty = request(1, 0, 0, &["a"], &[vec![]]);
        let e = parse(&empty).unwrap();
        assert_eq!(
            hex(&e.band_digests(0, 1, &hasher)[0]),
            "cae66941d9efbd404e4d88758ea67670"
        );
    }

    #[test]
    fn zero_rows_buckets_every_key_together_and_zero_bands_bands_nothing() {
        let keys = ["c", "a", "b"];
        let none: Vec<Vec<u64>> = vec![vec![], vec![], vec![]];
        assert_eq!(
            pairs(&request(2, 0, 10, &keys, &none), 2),
            (vec![(1, 2), (1, 0), (2, 0)], false)
        );
        assert_eq!(pairs(&request(0, 3, 10, &keys, &none), 2), (vec![], false));
    }

    #[test]
    fn keys_order_bytewise_whatever_their_encoding() {
        // U+00E9 (C3 A9) sorts after z (7A), as its code point does; a lone surrogate arrives
        // from Python's surrogatepass as ED A0 80 and sorts after both, as U+D800 does.
        let keys = ["\u{e9}", "z", "\u{e9}!"];
        let mut buf = request(1, 1, 10, &keys, &[vec![3], vec![3], vec![3]]);
        // Rewrite the third key ("\u{e9}!", three bytes) as the surrogate's three bytes.
        let third = buf.len() - 3 * 8 - 3;
        buf[third..third + 3].copy_from_slice(&[0xED, 0xA0, 0x80]);
        assert_eq!(pairs(&buf, 1), (vec![(1, 0), (1, 2), (0, 2)], false));
    }

    #[test]
    fn malformed_requests_are_refused() {
        let good = request(1, 2, 3, &["a"], &[vec![1, 2]]);
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert!(parse(&bad_magic).unwrap_err().contains("does not start"));
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(parse(&trailing).unwrap_err().contains("follow the last"));
        assert!(
            parse(&good[..good.len() - 1])
                .unwrap_err()
                .contains("signatures")
        );
        let many_bands = request(MAX_BANDED_VALUES as u32 + 1, 0, 3, &["a"], &[vec![]]);
        assert!(parse(&many_bands).unwrap_err().contains("must be at most"));
        let wide = request(65, 64, 3, &[], &[]);
        assert!(parse(&wide).unwrap_err().contains("must be at most"));
        let mut claims_more = request(1, 2, 3, &["a"], &[vec![1, 2]]);
        let n_keys_at = 8 + 4 + 4 + 8;
        claims_more[n_keys_at..n_keys_at + 8].copy_from_slice(&MAX_KEYS.to_le_bytes());
        assert!(parse(&claims_more).unwrap_err().contains("key lengths"));
        let too_many = request(1, 1, MAX_PAIRS + 1, &["a"], &[vec![1]]);
        assert!(parse(&too_many).unwrap_err().contains("max_pairs"));
    }

    #[test]
    fn the_reply_is_magic_flag_count_and_pairs() {
        let bytes = encode_output(&[(0, 2)], true);
        assert_eq!(&bytes[..8], OUTPUT_MAGIC);
        assert_eq!(bytes[8], 1);
        assert_eq!(u64::from_le_bytes(bytes[9..17].try_into().unwrap()), 1);
        assert_eq!(&bytes[17..], &[0, 0, 0, 0, 2, 0, 0, 0]);
    }

    /// A `QDPLSIN3` request: `request_v2`'s bytes, then the labels and touch flags.
    fn request_v3(v2: Vec<u8>, labels: &[u32], touch: &[u8]) -> Vec<u8> {
        let mut out = INPUT_MAGIC_V3.to_vec();
        out.extend_from_slice(&v2[8..]);
        for l in labels {
            out.extend_from_slice(&l.to_le_bytes());
        }
        out.extend_from_slice(touch);
        out
    }

    /// Forty keys whose 4 bands of 2 rows draw from three values each, so many pairs collide and
    /// the prefilter (500 per mille) rejects some. Deterministic.
    fn crowd() -> (Vec<String>, Vec<Vec<u64>>) {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % 3
        };
        let keys: Vec<String> = (0..40).map(|i| format!("u{i:02}")).collect();
        let sigs = keys
            .iter()
            .map(|_| (0..8).map(|_| next()).collect())
            .collect();
        (keys, sigs)
    }

    /// The crossing reply is the V2 walk filtered: the same total, and exactly the V2 pairs that
    /// cross a label with a touched end, in V2's order. Holds truncated and not, on 1 and 4
    /// threads, with every flag set (`only_pairs_touching=None`) and with some.
    #[test]
    fn crossing_pairs_are_the_filtered_walk() {
        let (keys, sigs) = crowd();
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let labels: Vec<u32> = (0..40).map(|i| i % 3).collect();
        for touch in [
            vec![1u8; 40],
            (0..40).map(|i| u8::from(i % 5 == 0)).collect(),
        ] {
            for max_pairs in [1_000_000u64, 25, 0] {
                let v2 = request_v2(4, 2, 500, max_pairs, &refs, &sigs);
                let (all, truncated) = pairs(&v2, 1);
                let v3 = request_v3(v2.clone(), &labels, &touch);
                let req = parse(&v3).unwrap();
                for threads in [1, 4] {
                    let (n, kept, t) = req.crossing_pairs(threads).unwrap();
                    assert_eq!((n, t), (all.len() as u64, truncated));
                    let want: Vec<(u32, u32)> = all
                        .iter()
                        .copied()
                        .filter(|&(a, b)| {
                            labels[a as usize] != labels[b as usize]
                                && (touch[a as usize] == 1 || touch[b as usize] == 1)
                        })
                        .collect();
                    assert_eq!(kept, want);
                }
                assert!(!all.is_empty());
            }
        }
    }

    #[test]
    fn a_crossing_request_must_be_exact_and_its_flags_binary() {
        let (keys, sigs) = crowd();
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let v2 = request_v2(4, 2, 500, 100, &refs, &sigs);
        let labels = vec![0u32; 40];
        let mut bad = vec![0u8; 40];
        bad[3] = 2;
        assert!(
            parse(&request_v3(v2.clone(), &labels, &bad))
                .unwrap_err()
                .contains("touch flag")
        );
        let mut short = request_v3(v2.clone(), &labels, &[0u8; 40]);
        short.pop();
        assert!(parse(&short).is_err());
        let mut long = request_v3(v2.clone(), &labels, &[0u8; 40]);
        long.push(0);
        assert!(parse(&long).is_err());
        // A V2 request carries no labels, so it cannot be asked for crossing pairs.
        assert!(parse(&v2).unwrap().crossing_pairs(1).is_err());
    }

    #[test]
    fn the_crossing_reply_is_magic_flag_total_count_and_pairs() {
        let bytes = encode_crossing_output(7, &[(0, 2)], true);
        assert_eq!(&bytes[..8], OUTPUT_MAGIC_V2);
        assert_eq!(bytes[8], 1);
        assert_eq!(u64::from_le_bytes(bytes[9..17].try_into().unwrap()), 7);
        assert_eq!(u64::from_le_bytes(bytes[17..25].try_into().unwrap()), 1);
        assert_eq!(&bytes[25..], &[0, 0, 0, 0, 2, 0, 0, 0]);
        let (keys, sigs) = crowd();
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let v3 = request_v3(
            request_v2(4, 2, 500, 100, &refs, &sigs),
            &[0u32; 40],
            &[1u8; 40],
        );
        let (reply, line) = run_lsh(&v3, 2).unwrap();
        assert_eq!(&reply[..8], OUTPUT_MAGIC_V2);
        // One label for every key: nothing crosses.
        assert_eq!(u64::from_le_bytes(reply[17..25].try_into().unwrap()), 0);
        assert!(line.contains("0 crossing"), "{line}");
    }
}
