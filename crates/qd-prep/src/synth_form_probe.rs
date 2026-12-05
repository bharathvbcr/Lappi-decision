//! The shortcut probe for the synthetic form rows (lane E2, after lane DB's audit of lane E).
//!
//! A row is only evidence of the task when a solver that never reads the task cannot pass it.
//! This module scores trivial solvers on every family's train and val rows (and on the val rows
//! built from attributes and skills train never shows) and refuses a generator on which any of
//! them beats chance by more than a margin fixed before any measurement:
//!
//! - **chance** for a split of a family is the accuracy of the better of the two guessers that
//!   read nothing: guess uniformly among a row's options and never abstain, which wins
//!   (1 - q) * the mean over the rows that have a gold option of 1 / options; or always abstain,
//!   which wins q, the split's share of 'noul' gold. A mix of the two is a weighted average of
//!   them, so it cannot be better than the better one. (The first draft counted a row's 'noul'
//!   as one more option for every row; that undercounts the first guesser whenever abstain is
//!   rare, and it was replaced before any run on the changed generator.) 'noul' being rare is
//!   checked on its own: a family whose abstain share passes 1/5 fails
//!   'noul_is_a_minority_in_every_family_that_has_it'.
//! - **margin** is three binomial standard errors of that chance at the split's row count,
//!   3 * sqrt(c * (1 - c) / n): a solver whose label-independent accuracy is exactly chance
//!   exceeds it with probability 0.13% (one-sided), so a solver over it is reading a feature
//!   that carries the label. The margin grows as a split shrinks, so a small val split is not
//!   failed for noise.
//!
//! The solvers read no catalog and no family name; they see what a model sees (context,
//! question, options) and the train rows' label frequencies.

use std::collections::{BTreeMap, BTreeSet};

use crate::decisions::{Candidate, Gold};
use crate::synth::{Config, Kind, assemble, tests::cfg};
use crate::synth_form::{FAMILIES, generate};

/// What a solver answers: an option position or the abstain row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pred {
    Option(usize),
    Noul,
}

pub(crate) const SOLVERS: [&str; 8] = [
    "substring",
    "longest_option",
    "shortest_option",
    "word_overlap",
    "first_option",
    "majority_class",
    "overlap_count_lookup",
    "length_lookup",
];

/// The part of a bullet row's context that carries the requirement and the bullet.
const BULLET_SPLIT: &str = "\n\nResume bullet:\n";

const STOP: [&str; 17] = [
    "the", "and", "for", "you", "are", "with", "that", "this", "has", "have", "our", "your", "who",
    "its", "from", "will", "any",
];

/// The content words of a text, each cut to its first four letters so 'year' and 'years', or
/// 'employer' and 'employee', count as one: the solver reads word stems, not whole words.
pub(crate) fn words(s: &str) -> BTreeSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|w| w.chars().count() >= 3 && !STOP.contains(&w.as_str()))
        .map(|w| w.chars().take(4).collect())
        .collect()
}

fn class_of(c: &Candidate) -> String {
    match c.gold {
        Gold::Option(i) => c.options[i].clone(),
        Gold::Noul => "noul".to_owned(),
    }
}

fn of_class(c: &Candidate, class: &str) -> Pred {
    if class == "noul" {
        return Pred::Noul;
    }
    c.options
        .iter()
        .position(|o| o == class)
        .map_or(Pred::Option(0), Pred::Option)
}

/// Overlap feature of a fixed-option row: the content words shared by the requirement and the
/// bullet. Rows without that shape have none.
fn overlap_count(c: &Candidate) -> Option<usize> {
    let (posting, bullet) = c.context.split_once(BULLET_SPLIT)?;
    Some(words(posting).intersection(&words(bullet)).count())
}

fn majority_of<'a>(labels: impl Iterator<Item = &'a String>) -> Option<String> {
    let mut n: BTreeMap<&String, usize> = BTreeMap::new();
    for l in labels {
        *n.entry(l).or_default() += 1;
    }
    // Most frequent; ties go to the first in sorted order, so the choice is deterministic.
    n.into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(a.0)))
        .map(|(l, _)| l.clone())
}

/// What the lookup solvers learn from one family's train rows.
pub(crate) struct Fit {
    majority: String,
    overlap_map: BTreeMap<usize, String>,
    length_cuts: [usize; 3],
    length_map: BTreeMap<usize, String>,
    noul_allowed: bool,
}

fn bucket(cuts: &[usize; 3], len: usize) -> usize {
    cuts.iter().filter(|&&c| len > c).count()
}

impl Fit {
    pub(crate) fn from(train: &[&Candidate], noul_allowed: bool) -> Self {
        let classes: Vec<String> = train.iter().map(|c| class_of(c)).collect();
        let majority = majority_of(classes.iter()).unwrap_or_default();
        let mut by_n: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for (c, k) in train.iter().zip(&classes) {
            if let Some(n) = overlap_count(c) {
                by_n.entry(n).or_default().push(k.clone());
            }
        }
        let overlap_map = by_n
            .into_iter()
            .filter_map(|(n, v)| majority_of(v.iter()).map(|m| (n, m)))
            .collect();
        let mut lens: Vec<usize> = train.iter().map(|c| c.context.len()).collect();
        lens.sort_unstable();
        let at = |q: usize| lens.get(lens.len() * q / 4).copied().unwrap_or(0);
        let length_cuts = [at(1), at(2), at(3)];
        let mut by_b: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for (c, k) in train.iter().zip(&classes) {
            by_b.entry(bucket(&length_cuts, c.context.len()))
                .or_default()
                .push(k.clone());
        }
        let length_map = by_b
            .into_iter()
            .filter_map(|(b, v)| majority_of(v.iter()).map(|m| (b, m)))
            .collect();
        Self {
            majority,
            overlap_map,
            length_cuts,
            length_map,
            noul_allowed,
        }
    }

    /// What no option supports: the abstain row where the family has one, else the first option.
    fn nothing(&self) -> Pred {
        if self.noul_allowed {
            Pred::Noul
        } else {
            Pred::Option(0)
        }
    }

    pub(crate) fn solve(&self, solver: &str, c: &Candidate) -> Pred {
        let ctx = c.context.to_lowercase();
        let by_len = |pick_longest: bool| {
            let key = |o: &String| o.chars().count();
            let best = if pick_longest {
                c.options.iter().map(key).max()
            } else {
                c.options.iter().map(key).min()
            };
            c.options
                .iter()
                .position(|o| Some(key(o)) == best)
                .map_or(Pred::Option(0), Pred::Option)
        };
        match solver {
            "substring" => c
                .options
                .iter()
                .position(|o| !o.is_empty() && ctx.contains(&o.to_lowercase()))
                .map_or_else(|| self.nothing(), Pred::Option),
            "longest_option" => by_len(true),
            "shortest_option" => by_len(false),
            "word_overlap" => {
                let cw = words(&c.context);
                let scores: Vec<usize> = c
                    .options
                    .iter()
                    .map(|o| words(o).intersection(&cw).count())
                    .collect();
                match scores.iter().max() {
                    Some(&m) if m > 0 => Pred::Option(scores.iter().position(|&s| s == m).unwrap()),
                    _ => self.nothing(),
                }
            }
            "first_option" => Pred::Option(0),
            "majority_class" => of_class(c, &self.majority),
            "overlap_count_lookup" => match overlap_count(c).and_then(|n| self.overlap_map.get(&n))
            {
                Some(class) => of_class(c, class),
                None => of_class(c, &self.majority),
            },
            "length_lookup" => {
                let b = bucket(&self.length_cuts, c.context.len());
                of_class(c, self.length_map.get(&b).unwrap_or(&self.majority))
            }
            other => panic!("no solver {other}"),
        }
    }
}

fn correct(p: Pred, c: &Candidate) -> bool {
    match (p, &c.gold) {
        (Pred::Option(i), Gold::Option(g)) => i == *g,
        (Pred::Noul, Gold::Noul) => true,
        _ => false,
    }
}

/// One cell of the report: a solver's accuracy against the split's chance and margin.
#[derive(Clone, Debug)]
pub(crate) struct Cell {
    pub family: String,
    pub split: &'static str,
    pub solver: &'static str,
    pub rows: usize,
    pub accuracy: f64,
    pub chance: f64,
    pub margin: f64,
}

impl Cell {
    pub(crate) fn over(&self) -> bool {
        self.accuracy > self.chance + self.margin
    }
}

/// The splits a family's rows are scored on: train, val, and the val rows whose attribute or
/// skills train never shows (template names starting 'unseen:').
fn splits<'a>(rows: &[&'a Candidate]) -> Vec<(&'static str, Vec<&'a Candidate>)> {
    let unseen = |c: &&Candidate| c.group_key.starts_with("unseen:");
    vec![
        (
            "train",
            rows.iter()
                .copied()
                .filter(|c| c.split == "train")
                .collect(),
        ),
        (
            "val",
            rows.iter().copied().filter(|c| c.split == "val").collect(),
        ),
        (
            "val_unseen",
            rows.iter()
                .copied()
                .filter(|c| c.split == "val")
                .filter(unseen)
                .collect(),
        ),
    ]
}

/// Every solver on every family's train, val and unseen-val rows of the pool a config builds.
pub(crate) fn measure(c: &Config) -> Vec<Cell> {
    let g = generate(c).unwrap();
    let a = assemble(c, &g.drafts).unwrap();
    let mut cells = Vec::new();
    for family in FAMILIES {
        let rows: Vec<&Candidate> = a
            .candidates
            .iter()
            .filter(|r| r.family_id == family)
            .collect();
        let noul_allowed = rows.iter().any(|r| r.gold == Gold::Noul);
        let parts = splits(&rows);
        let fit = Fit::from(&parts[0].1, noul_allowed);
        for (split, part) in &parts {
            if part.is_empty() {
                continue;
            }
            let n = part.len();
            let noul = part.iter().filter(|r| r.gold == Gold::Noul).count();
            let q = noul as f64 / n as f64;
            let blind_pick = part
                .iter()
                .map(|r| 1.0 / r.options.len() as f64)
                .sum::<f64>()
                / n as f64;
            let chance = q.max((1.0 - q) * blind_pick);
            let margin = 3.0 * (chance * (1.0 - chance) / n as f64).sqrt();
            for solver in SOLVERS {
                let hits = part
                    .iter()
                    .filter(|r| correct(fit.solve(solver, r), r))
                    .count();
                cells.push(Cell {
                    family: family.to_owned(),
                    split,
                    solver,
                    rows: n,
                    accuracy: hits as f64 / n as f64,
                    chance,
                    margin,
                });
            }
        }
    }
    cells
}

pub(crate) fn table(cells: &[Cell]) -> String {
    let mut out =
        String::from("family | split | solver | rows | accuracy | chance | margin | over\n");
    for c in cells {
        out.push_str(&format!(
            "{} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {}\n",
            c.family,
            c.split,
            c.solver,
            c.rows,
            c.accuracy,
            c.chance,
            c.margin,
            if c.over() { "OVER" } else { "" }
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The acceptance test: no trivial solver beats chance by more than the stated margin on any
    /// family's train, val or unseen-val rows.
    #[test]
    fn no_trivial_solver_beats_chance_by_more_than_the_margin() {
        let cells = measure(&cfg(Kind::Form));
        let t = table(&cells);
        eprintln!("{t}");
        let over: Vec<&Cell> = cells.iter().filter(|c| c.over()).collect();
        assert!(
            over.is_empty(),
            "{} solver cell(s) beat chance by more than the margin:\n{t}",
            over.len()
        );
    }

    /// Abstain is the reserved minority row: one family row in five at most, so always abstaining
    /// is not a baseline worth beating and the 'noul' class is not what the model learns first.
    #[test]
    fn noul_is_a_minority_in_every_family_that_has_it() {
        let c = cfg(Kind::Form);
        let a = assemble(&c, &generate(&c).unwrap().drafts).unwrap();
        for family in FAMILIES {
            let rows: Vec<&Candidate> = a
                .candidates
                .iter()
                .filter(|r| r.family_id == family)
                .collect();
            let noul = rows.iter().filter(|r| r.gold == Gold::Noul).count();
            assert!(
                noul * 5 <= rows.len(),
                "{family}: {noul} abstain rows of {}",
                rows.len()
            );
        }
    }

    /// A pass on train and in-distribution val alone says nothing about a field or a skill the
    /// model has not met: every family must also have unseen-val rows, and enough of them to
    /// measure (the margin at fewer than 50 rows is over 0.2).
    #[test]
    fn every_family_has_unseen_val_rows_to_score() {
        let cells = measure(&cfg(Kind::Form));
        for family in FAMILIES {
            let n = cells
                .iter()
                .find(|c| c.family == family && c.split == "val_unseen")
                .map_or(0, |c| c.rows);
            assert!(n >= 50, "{family}: {n} unseen-val rows");
        }
    }

    /// Rows follow templates x rows per template, and the exact-duplicate dedupe takes almost none
    /// of them: lane E's report that relevance 'drafts 1296 and keeps 432' because 'the catalog has
    /// only 32 skills' is not reproduced (the unmodified generator kept 1295 of 1296 at 18 rows per
    /// template). What bounds a family is its templates x rows until a template's own distinct
    /// context space is spent: a template of an unseen relevance row has 8 * 7 ordered skills * 4
    /// alias pairs * 8 fillers = 1792 contexts, so it loses rows to the dedupe from about 40 rows a
    /// template on.
    #[test]
    fn the_dedupe_drops_almost_no_rows_as_rows_per_template_grows() {
        for rpt in [6usize, 18, 60] {
            let mut c = cfg(Kind::Form);
            c.rows_per_template = rpt;
            let g = generate(&c).unwrap();
            let a = assemble(&c, &g.drafts).unwrap();
            for family in FAMILIES {
                let drafts = g.drafts.iter().filter(|d| d.family_id == family).count();
                let templates: BTreeSet<&str> = g
                    .drafts
                    .iter()
                    .filter(|d| d.family_id == family)
                    .map(|d| d.template.as_str())
                    .collect();
                let kept = a
                    .candidates
                    .iter()
                    .filter(|r| r.family_id == family)
                    .count();
                eprintln!(
                    "COUNT rpt {rpt} | {family} | templates {} | drafts {drafts} | kept {kept} | duplicates {}",
                    templates.len(),
                    drafts - kept
                );
                assert!(
                    kept * 100 >= drafts * 98,
                    "{family} at {rpt}: {kept} of {drafts}"
                );
                if rpt == 6 {
                    assert_eq!(kept, drafts, "{family}: a duplicate at the default rows");
                }
            }
        }
    }
}
