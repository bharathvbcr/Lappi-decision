//! Shared boilerplate-aware exact 8-gram deduplication rules (`V2_T5` and audit variants).
//!
//! Used by both [`crate::job_split`] (for successor job-data splits) and
//! [`crate::job_dedupe_audit`] (for auditing the frozen 2026-11-09 J2 split against variants
//! `V0`..`V3` per `campaign/job-data-v2-dedupe-audit-prereg.json`).
//!
//! No teacher reading, annotation, label, slot value, or class is read here.

use std::collections::HashMap;

use crate::posting_door::{CONTAINMENT_THRESHOLD, Hit, JACCARD_THRESHOLD};

/// Boilerplate thresholds: an 8-gram that occurs in postings of at least `T` distinct employers.
/// The pre-registration names T = 5 the primary ([`PRIMARY_T`]); 3 and 20 are sensitivity only.
pub const BOILERPLATE_T: [u32; 3] = [3, 5, 20];
/// Index of the primary threshold in [`BOILERPLATE_T`].
pub const PRIMARY_T: usize = 1;
/// Variant names, in the order of [`variant_edges`]' output.
pub const VARIANTS: [&str; 7] = [
    "V0",
    "V1",
    "V2_T3",
    "V2_T5",
    "V2_T20",
    "V2_T5_same_employer_kept",
    "V3",
];
/// Index of the primary `V2_T5` variant in [`VARIANTS`] and [`variant_edges`].
pub const V2_PRIMARY_INDEX: usize = 2 + PRIMARY_T;

/// Common trailing legal suffixes stripped by [`normalize_employer`] when at least one base
/// token remains.
const LEGAL_SUFFIXES: [&str; 11] = [
    "inc",
    "llc",
    "ltd",
    "corp",
    "corporation",
    "co",
    "company",
    "plc",
    "gmbh",
    "lp",
    "llp",
];

/// Normalizes an employer name: lowercases, trims, strips punctuation, collapses internal
/// whitespace, and removes common trailing legal suffixes while preserving single-token names.
pub fn normalize_employer(company: &str) -> String {
    let lower = company.to_lowercase();
    let mut tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    while tokens.len() > 1 && tokens.last().is_some_and(|t| LEGAL_SUFFIXES.contains(t)) {
        tokens.pop();
    }
    tokens.join(" ")
}

/// The number of thresholds in [`BOILERPLATE_T`] that `df` reaches. A gram is non-boilerplate at
/// threshold index `t` exactly when its class is at most `t`.
pub fn df_class(df: u32) -> u8 {
    BOILERPLATE_T.iter().filter(|&&t| df >= t).count() as u8
}

/// One posting's distinct 8-grams (sorted), each gram's [`df_class`], and how many grams are
/// non-boilerplate at each threshold.
#[derive(Clone, Debug, Default)]
pub struct Grams {
    pub grams: Vec<u64>,
    pub class: Vec<u8>,
    pub free: [u32; 3],
}

impl Grams {
    /// Builds the class vector and free counts from a document-frequency lookup.
    pub fn classify(grams: Vec<u64>, df: impl Fn(u64) -> u32) -> Self {
        let class: Vec<u8> = grams.iter().map(|&g| df_class(df(g))).collect();
        let mut free = [0u32; 3];
        for &c in &class {
            for (t, slot) in free.iter_mut().enumerate() {
                if usize::from(c) <= t {
                    *slot += 1;
                }
            }
        }
        Self { grams, class, free }
    }
}

/// Computes distinct-employer document frequency of every 8-gram across `raw_grams` and their
/// corresponding `companies` (normalized with [`normalize_employer`]).
///
/// Returns `(df, company_ids, distinct_employers)` where `df[g]` is the number of distinct
/// normalized employers whose postings contain 8-gram `g`, and `company_ids[i]` is the dense
/// employer id of item `i`.
pub fn employer_df<'a>(
    raw_grams: &[Vec<u64>],
    companies: impl IntoIterator<Item = &'a str>,
) -> (HashMap<u64, u32>, Vec<u32>, usize) {
    let mut company_id: HashMap<String, u32> = HashMap::new();
    let company: Vec<u32> = companies
        .into_iter()
        .map(|c| {
            let norm = normalize_employer(c);
            let next = company_id.len() as u32;
            *company_id.entry(norm).or_insert(next)
        })
        .collect();
    assert_eq!(
        company.len(),
        raw_grams.len(),
        "company count must match raw_grams count"
    );
    let n = raw_grams.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| company[i]);
    let mut df_state: HashMap<u64, (u32, u32)> = HashMap::new();
    for &i in &order {
        let cid = company[i];
        for &g in &raw_grams[i] {
            let e = df_state.entry(g).or_insert((0, u32::MAX));
            if e.1 != cid {
                e.0 += 1;
                e.1 = cid;
            }
        }
    }
    let df: HashMap<u64, u32> = df_state.into_iter().map(|(g, (d, _))| (g, d)).collect();
    let distinct_employers = company_id.len();
    (df, company, distinct_employers)
}

/// The exact figures for one candidate pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairFacts {
    pub kind: Hit,
    pub same_employer: bool,
    pub shared: u64,
    pub exact_jaccard: f64,
    /// Shared distinct 8-grams over the smaller set: the frozen rule's containment, either way.
    pub exact_containment: f64,
    /// The same over non-boilerplate 8-grams only, per threshold; 0 when either side has none.
    pub free_containment: [f64; 3],
    /// The larger 8-gram set's size over the smaller's.
    pub size_ratio: f64,
}

/// Exact figures for a pair from both sides' grams. Classes are global, so `a`'s are used.
pub fn pair_facts(a: &Grams, b: &Grams, kind: Hit, same_employer: bool) -> PairFacts {
    let (mut i, mut j) = (0, 0);
    let mut shared = 0u64;
    let mut shared_free = [0u64; 3];
    while i < a.grams.len() && j < b.grams.len() {
        match a.grams[i].cmp(&b.grams[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                let c = usize::from(a.class[i]);
                for (t, slot) in shared_free.iter_mut().enumerate() {
                    if c <= t {
                        *slot += 1;
                    }
                }
                i += 1;
                j += 1;
            }
        }
    }
    let (m, k) = (a.grams.len() as u64, b.grams.len() as u64);
    let lo = m.min(k).max(1);
    let union = (m + k - shared).max(1);
    let mut free_containment = [0.0; 3];
    for (t, slot) in free_containment.iter_mut().enumerate() {
        let lo_free = u64::from(a.free[t].min(b.free[t]));
        if lo_free > 0 {
            *slot = shared_free[t] as f64 / lo_free as f64;
        }
    }
    PairFacts {
        kind,
        same_employer,
        shared,
        exact_jaccard: shared as f64 / union as f64,
        exact_containment: shared as f64 / lo as f64,
        free_containment,
        size_ratio: m.max(k) as f64 / lo as f64,
    }
}

/// Whether a V0 candidate pair is an edge under each variant, in [`VARIANTS`] order.
pub fn variant_edges(f: &PairFacts) -> [bool; 7] {
    let jac = f.exact_jaccard >= JACCARD_THRESHOLD;
    let v1 = jac || f.exact_containment >= CONTAINMENT_THRESHOLD;
    let v2 = |t: usize| jac || f.free_containment[t] >= CONTAINMENT_THRESHOLD;
    [
        true,
        v1,
        v2(0),
        v2(1),
        v2(2),
        v2(PRIMARY_T) || (f.same_employer && v1),
        f.kind == Hit::Jaccard,
    ]
}

/// Classifies a V0 MinHash candidate pair under the primary boilerplate-aware exact 8-gram rule
/// (`V2_T5`):
/// - `Some(Hit::Jaccard)` when exact 8-gram Jaccard over all 8-grams is >= [`JACCARD_THRESHOLD`].
/// - `Some(Hit::ContainmentOnly)` when below the Jaccard threshold and boilerplate-free exact
///   8-gram containment at [`PRIMARY_T`] (`T = 5` distinct employers) is >=
///   [`CONTAINMENT_THRESHOLD`].
/// - `None` otherwise.
pub fn v2_primary_hit(a: &Grams, b: &Grams, candidate_kind: Hit) -> Option<Hit> {
    let f = pair_facts(a, b, candidate_kind, false);
    if !variant_edges(&f)[V2_PRIMARY_INDEX] {
        return None;
    }
    if f.exact_jaccard >= JACCARD_THRESHOLD {
        Some(Hit::Jaccard)
    } else {
        Some(Hit::ContainmentOnly)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_employer_collapses_variants_without_collapsing_empty_or_distinct_names() {
        assert_eq!(normalize_employer("Acme, Inc."), "acme");
        assert_eq!(normalize_employer("acme inc"), "acme");
        assert_eq!(normalize_employer("  ACME  LLC "), "acme");
        assert_eq!(normalize_employer("Acme Corp., Ltd."), "acme");
        assert_eq!(normalize_employer("Acme Corporation"), "acme");
        assert_eq!(normalize_employer("Acme Co."), "acme");
        assert_eq!(normalize_employer("Acme Company"), "acme");
        assert_eq!(normalize_employer("Acme PLC"), "acme");
        assert_eq!(normalize_employer("Acme GmbH"), "acme");
        assert_eq!(normalize_employer("Acme LP"), "acme");
        assert_eq!(normalize_employer("Acme LLP"), "acme");
        assert_eq!(
            normalize_employer("  Acme   Systems,  Inc. "),
            "acme systems"
        );

        // Empty / whitespace / punctuation-only stay empty.
        assert_eq!(normalize_employer(""), "");
        assert_eq!(normalize_employer("   "), "");
        assert_eq!(normalize_employer(".,-"), "");

        // Single-token legal-suffix names do not collapse to empty.
        assert_eq!(normalize_employer("Inc."), "inc");
        assert_eq!(normalize_employer("LLC"), "llc");

        // Distinct names stay distinct.
        assert_ne!(
            normalize_employer("Acme, Inc."),
            normalize_employer("Beta, Inc.")
        );
        assert_ne!(
            normalize_employer("Acme, Inc."),
            normalize_employer("Acme Labs, Inc.")
        );
    }

    #[test]
    fn employer_df_normalizes_case_and_whitespace_and_counts_distinct_employers() {
        let raw = vec![vec![10, 20], vec![10, 30], vec![10, 20], vec![10, 40]];
        let companies = ["  Acme Corp ", "acme corp", "Beta LLC", "  BETA LLC  "];
        let (df, ids, distinct) = employer_df(&raw, companies);
        assert_eq!(distinct, 2);
        assert_eq!(ids[0], ids[1]);
        assert_eq!(ids[2], ids[3]);
        assert_ne!(ids[0], ids[2]);
        assert_eq!(df[&10], 2);
        assert_eq!(df[&20], 2);
        assert_eq!(df[&30], 1);
        assert_eq!(df[&40], 1);
    }

    #[test]
    fn v2_primary_hit_distinguishes_exact_jaccard_free_containment_and_boilerplate() {
        let boiler: HashMap<u64, u32> = (100..160).map(|x| (x, 5)).collect();
        let classify = |mut grams: Vec<u64>| {
            grams.sort_unstable();
            Grams::classify(grams, |x| boiler.get(&x).copied().unwrap_or(1))
        };
        // Boilerplate-only overlap across 5 employers: rejected.
        let a = classify((1..=40).chain(100..160).collect());
        let b = classify((1000..1600).chain(100..160).collect());
        assert_eq!(v2_primary_hit(&a, &b, Hit::ContainmentOnly), None);

        // Distinctive containment: accepted as ContainmentOnly.
        let short = classify((1..=80).chain(100..160).collect());
        let long = classify((1..=80).chain(100..160).chain(5000..9000).collect());
        assert_eq!(
            v2_primary_hit(&short, &long, Hit::ContainmentOnly),
            Some(Hit::ContainmentOnly)
        );

        // Exact Jaccard >= 0.8 (uses all 8-grams, even if all are boilerplate): accepted as Jaccard.
        let j1 = classify((100..160).collect());
        let j2 = classify((100..160).collect());
        assert_eq!(v2_primary_hit(&j1, &j2, Hit::Jaccard), Some(Hit::Jaccard));
    }
}
