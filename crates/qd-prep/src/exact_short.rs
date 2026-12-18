//! The exact whole-text tier for short targets: ONE matcher for the builder and the gate.
//!
//! The word n-gram scan (`containment`) cannot see a target under n words: it has no n-gram
//! (`GAP-CLINC-TEST-TARGETS-8GRAM-BLIND-2026-10-06`: 2,343 of CLINC's 5,500 test utterances).
//! This tier is the owner's ruling of 2026-10-19
//! (`AUDIT/harden-2026-10-17/human-ruling-2026-10-19.md`, Fable Q22/Q23): a source row is a hit
//! of a short target (1 to n-1 words) exactly when its WHOLE template-stripped text,
//! lower-cased and reduced to its `\w+` words joined by one space ([`normalised`]), equals the
//! target's. A target equal to one line inside a longer row is not a hit; it is an *embedded*
//! match ([`ShortTargets::embedded`]), reported as a counted residual and never dropped
//! silently.
//!
//! `qd-prep containment` runs it on every source row too short to have an n-gram (a row that
//! can equal a short target has fewer than n words, so it has none), writing its pairs and its
//! exclusion keys through the same `pairs.tsv` / `exclusions.txt` seam as the n-gram scan.
//! `qd-train-data` calls the same functions over the train set's text. The text both read is
//! the strip-v2 text (`qd_train.containment_strip`); this module does not strip.

use std::collections::{BTreeMap, BTreeSet};

use crate::pyunicode;

/// Minimum `\w+` token count for a line-embedded short-target match to be promoted from a
/// residual to an enforced hit. Guards against common 1- or 2-word English lines (e.g. "yes",
/// "ok", "thank you") causing excessive false positives.
pub const EMBEDDED_MIN_TOKENS: usize = 3;

/// Minimum normalised character length for a line-embedded short-target match to be enforced
/// (guards against degenerate 3-token lines like "a b c").
pub const EMBEDDED_MIN_CHARS: usize = 10;

/// Return `true` when a normalised short target meets the minimum token and length guard to
/// be enforced as a line-embedded match inside a longer training row.
pub fn qualifies_for_embedded(normalised_target: &str) -> bool {
    let tokens = normalised_target
        .split(' ')
        .filter(|w| !w.is_empty())
        .count();
    tokens >= EMBEDDED_MIN_TOKENS && normalised_target.len() >= EMBEDDED_MIN_CHARS
}

/// The rule's name, written into the containment attestation (`exact_short.rule`) and required
/// by `qd_train.exclusions.read_exclusions`, so a list made without this tier is refused.
pub const EXACT_SHORT_RULE: &str = "exact-short-v2: a source row whose whole template-stripped \
    text, lower-cased and reduced to its \\w+ words joined by one space, equals a target of 1 to \
    n-1 words is a hit (pairs carry shared=0 target_ngrams=0); a target of >= 3 words and >= 10 \
    normalised chars equal to one line inside a longer row is also an enforced embedded hit";

/// `text` lower-cased and reduced to its `\w+` words joined by one space.
pub fn normalised(text: &str) -> String {
    let lowered = pyunicode::lower(text);
    pyunicode::words(&lowered).join(" ")
}

/// How many `\w+` words `text` has.
pub fn word_count(text: &str) -> usize {
    let lowered = pyunicode::lower(text);
    pyunicode::words(&lowered).len()
}

/// A target set's short targets (1 to n-1 words), by normalised text.
#[derive(Clone, Debug, Default)]
pub struct ShortTargets {
    /// Normalised text -> the target rows (indices into the set) holding it, ascending.
    by_text: BTreeMap<String, Vec<usize>>,
    n: usize,
}

impl ShortTargets {
    /// The short targets among `texts` (`(row index, text)`), for n-grams of `n` words.
    pub fn build<'a>(texts: impl IntoIterator<Item = (usize, &'a str)>, n: usize) -> Self {
        let mut by_text: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (i, text) in texts {
            let norm = normalised(text);
            let words = norm.split(' ').filter(|w| !w.is_empty()).count();
            if (1..n).contains(&words) {
                by_text.entry(norm).or_default().push(i);
            }
        }
        ShortTargets { by_text, n }
    }

    /// The n this was built for.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Short target rows (not distinct texts).
    pub fn rows(&self) -> usize {
        self.by_text.values().map(Vec::len).sum()
    }

    /// Distinct short target texts.
    pub fn distinct(&self) -> usize {
        self.by_text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_text.is_empty()
    }

    /// Every distinct normalised short target text and its rows, in text order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[usize])> {
        self.by_text.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
    }

    /// Every distinct normalised short target that meets [`qualifies_for_embedded`], in text order.
    pub fn qualifying_embedded_iter(&self) -> impl Iterator<Item = (&str, &[usize])> {
        self.by_text
            .iter()
            .filter(|(k, _)| qualifies_for_embedded(k))
            .map(|(k, v)| (k.as_str(), v.as_slice()))
    }

    /// The target rows whose normalised text equals the whole of `text`'s: the whole-text hit.
    pub fn whole(&self, text: &str) -> Option<&[usize]> {
        self.by_text.get(&normalised(text)).map(Vec::as_slice)
    }

    /// The qualifying normalised short targets (meeting [`qualifies_for_embedded`]) that appear
    /// as a whole line, blank-line-separated block, or the whole text of `text`: enforced
    /// embedded hits.
    pub fn embedded<'a>(&'a self, text: &str) -> Vec<&'a str> {
        let mut found: BTreeSet<&str> = BTreeSet::new();
        let mut probe = |segment: &str| {
            let norm = normalised(segment);
            if qualifies_for_embedded(&norm)
                && let Some((key, _)) = self.by_text.get_key_value(&norm)
            {
                found.insert(key.as_str());
            }
        };
        probe(text);
        for block in text.split("\n\n") {
            probe(block);
        }
        for line in text.lines() {
            probe(line);
        }
        found.into_iter().collect()
    }

    /// Target row indices matched by qualifying line- or block-embedded short targets, sorted
    /// and unique.
    pub fn embedded_rows(&self, text: &str) -> Vec<usize> {
        let mut rows: BTreeSet<usize> = BTreeSet::new();
        let mut probe = |segment: &str| {
            let norm = normalised(segment);
            if qualifies_for_embedded(&norm)
                && let Some(ts) = self.by_text.get(&norm)
            {
                rows.extend(ts.iter().copied());
            }
        };
        probe(text);
        for block in text.split("\n\n") {
            probe(block);
        }
        for line in text.lines() {
            probe(line);
        }
        rows.into_iter().collect()
    }

    /// Target row indices matched by either [`Self::whole`] or qualifying [`Self::embedded_rows`],
    /// sorted and deduplicated in ascending target-row order.
    pub fn matching_rows(&self, text: &str) -> Vec<usize> {
        let mut rows: BTreeSet<usize> = BTreeSet::new();
        if let Some(ts) = self.whole(text) {
            rows.extend(ts.iter().copied());
        }
        for block in text.split("\n\n") {
            let norm = normalised(block);
            if qualifies_for_embedded(&norm)
                && let Some(ts) = self.by_text.get(&norm)
            {
                rows.extend(ts.iter().copied());
            }
        }
        for line in text.lines() {
            let norm = normalised(line);
            if qualifies_for_embedded(&norm)
                && let Some(ts) = self.by_text.get(&norm)
            {
                rows.extend(ts.iter().copied());
            }
        }
        rows.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalisation_lowers_and_drops_punctuation() {
        assert_eq!(
            normalised("  Set a Timer, for TEN minutes! "),
            "set a timer for ten minutes"
        );
        assert_eq!(normalised("what's up"), "what s up");
        assert_eq!(word_count("what's up"), 3);
    }

    #[test]
    fn whole_matches_any_short_target_and_embedded_enforces_minimum_token_guard() {
        let targets = ShortTargets::build(
            [
                (0, "yes"),
                (1, "Thank you!"),
                (2, "Set a Timer for ten minutes"),
                (3, "a much longer target of many words here today"),
            ],
            8,
        );
        assert_eq!(targets.distinct(), 3);
        // Whole-text matching still catches 1- and 2-word targets.
        assert_eq!(targets.whole("YES"), Some(&[0][..]));
        assert_eq!(targets.whole("thank  YOU"), Some(&[1][..]));
        assert_eq!(targets.whole("please thank you"), None);

        // Common 1- or 2-word lines below the minimum token guard are NOT promoted as embedded hits.
        let short_line_row = "a longer row\nyes\nthank you\nmore text";
        assert_eq!(targets.whole(short_line_row), None);
        assert!(targets.embedded(short_line_row).is_empty());
        assert!(targets.embedded_rows(short_line_row).is_empty());
        assert!(targets.matching_rows(short_line_row).is_empty());

        // Qualifying embedded short targets (>= 3 tokens, >= 10 chars) ARE enforced.
        let qualifying_row = "which intent is this\nSet a timer for TEN minutes!\nmore text";
        assert_eq!(targets.whole(qualifying_row), None);
        assert_eq!(
            targets.embedded(qualifying_row),
            vec!["set a timer for ten minutes"]
        );
        assert_eq!(targets.embedded_rows(qualifying_row), vec![2]);
        assert_eq!(targets.matching_rows(qualifying_row), vec![2]);
    }

    #[test]
    fn a_target_of_n_or_more_words_is_not_short_and_an_empty_one_is_nothing() {
        let t = ShortTargets::build([(0, "one two three"), (1, "..."), (2, "x")], 3);
        assert_eq!(t.rows(), 1, "only 'x' is under 3 words and non-empty");
        assert_eq!(t.whole("one two three"), None);
    }
}
