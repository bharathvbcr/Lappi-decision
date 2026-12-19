//! The seam every v6 pool producer writes through, after its own rows are made: the pinned
//! decontamination targets read, the containment scan, the examples file and the facts a
//! manifest records about the rows (strata, `noul` count, gold positions). A producer builds
//! [`Candidate`]s its own way (`qd-prep synth` by rule, `qd-prep convert` from downloaded
//! sources) and hands them here, so the scan and the row format have one owner.
//!
//! `qd-prep decisions` predates this module and keeps its own copy of the same steps (its
//! `run`), which also applies the cap table; folding it in here is the rebuild lane's work
//! (GAP-V6-THREE-POOL-PRODUCERS-CAPS-APPLIED-IN-DECISIONS-ONLY-2026-10-06).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde_json::{Value, json};

use crate::containment;
use crate::decisions::{self, Candidate, Gold, TargetSet};
use crate::sha256::{Sha256, sha256_hex};

/// The gold's class: its option text, or `"noul"`.
/// Uses `.get(i)` so an out-of-range gold never panics before structural checks run.
pub fn gold_class_of<'a>(options: &'a [String], gold: &Gold) -> &'a str {
    match *gold {
        Gold::Option(i) => options.get(i).map(String::as_str).unwrap_or(""),
        Gold::Noul => "noul",
    }
}

/// The gold's class for a [`Candidate`]: its option text, or `"noul"`.
pub fn gold_class(c: &Candidate) -> &str {
    gold_class_of(&c.options, &c.gold)
}

/// Deterministic split priority for exact-duplicate resolution:
/// `heldout` (2), then `val` (1), then `train` (0).
pub fn split_rank(split: &str) -> u8 {
    match split {
        "heldout" => 2,
        "val" => 1,
        _ => 0,
    }
}

/// Canonical prompt key: `(family_id, rendered_context, sorted options)`, length-prefixed and
/// hashed with SHA-256. Excludes `gold` and `group_key` so identical prompts from different
/// groups or with disagreeing labels always collide.
pub fn prompt_key(family_id: &str, rendered_context: &str, options: &[String]) -> [u8; 32] {
    let mut opts: Vec<&str> = options.iter().map(String::as_str).collect();
    opts.sort_unstable();
    let mut h = Sha256::new();
    for part in [family_id, rendered_context] {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.update(&(opts.len() as u64).to_le_bytes());
    for o in opts {
        h.update(&(o.len() as u64).to_le_bytes());
        h.update(o.as_bytes());
    }
    h.finish()
}

/// Canonical prompt key for a [`Candidate`].
pub fn candidate_prompt_key(c: &Candidate) -> [u8; 32] {
    prompt_key(&c.family_id, &c.rendered_context(), &c.options)
}

/// Outcome for each input item under conflict-aware exact deduplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DedupeOutcome {
    /// Surviving representative of its canonical prompt key group.
    Keep,
    /// Dropped because another item with the same canonical prompt key and agreeing gold
    /// survived (carries the winning item's input index).
    ExactDuplicate { winner: usize },
    /// Dropped because its canonical prompt key group carried more than one distinct
    /// `gold_class` value; every item in the group is dropped with no winner chosen.
    ConflictingGold,
}

/// Result of [`plan_exact_dedupe`]: per-item outcomes in input order and summary counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DedupePlan {
    pub outcomes: Vec<DedupeOutcome>,
    pub kept: usize,
    pub exact_duplicates: usize,
    pub conflicting_gold_duplicates_dropped: usize,
}

/// Plan conflict-aware exact deduplication over any slice of items.
///
/// Items are grouped by canonical prompt key (`[u8; 32]`, from [`prompt_key`]).
/// - Any group with more than one distinct `gold_class` drops every item in the group
///   ([`DedupeOutcome::ConflictingGold`]); no winner is chosen.
/// - Any group where all items agree on `gold_class` keeps one item chosen by deterministic
///   split priority ([`split_rank`]: `heldout`, then `val`, then `train`) and earlier input
///   order, marking the rest as [`DedupeOutcome::ExactDuplicate`].
pub fn plan_exact_dedupe<T, K, G, S>(items: &[T], key_of: K, gold_of: G, split_of: S) -> DedupePlan
where
    K: Fn(&T) -> [u8; 32],
    G: Fn(&T) -> &str,
    S: Fn(&T) -> &str,
{
    let mut groups: BTreeMap<[u8; 32], Vec<usize>> = BTreeMap::new();
    for (i, item) in items.iter().enumerate() {
        groups.entry(key_of(item)).or_default().push(i);
    }
    let mut outcomes = vec![DedupeOutcome::Keep; items.len()];
    let (mut kept, mut exact_duplicates, mut conflicting) = (0usize, 0usize, 0usize);
    for idx in groups.values() {
        let first_gold = gold_of(&items[idx[0]]);
        if idx.iter().any(|&i| gold_of(&items[i]) != first_gold) {
            for &i in idx {
                outcomes[i] = DedupeOutcome::ConflictingGold;
            }
            conflicting += idx.len();
            continue;
        }
        let winner = idx
            .iter()
            .copied()
            .max_by(|&a, &b| {
                split_rank(split_of(&items[a]))
                    .cmp(&split_rank(split_of(&items[b])))
                    .then(b.cmp(&a))
            })
            .expect("group is non-empty");
        outcomes[winner] = DedupeOutcome::Keep;
        kept += 1;
        for &i in idx {
            if i != winner {
                outcomes[i] = DedupeOutcome::ExactDuplicate { winner };
                exact_duplicates += 1;
            }
        }
    }
    DedupePlan {
        outcomes,
        kept,
        exact_duplicates,
        conflicting_gold_duplicates_dropped: conflicting,
    }
}

/// Conflict-aware exact deduplication over [`Candidate`]s, preserving input order of survivors.
pub fn dedupe_candidates(rows: Vec<Candidate>) -> (Vec<Candidate>, DedupePlan) {
    let plan = plan_exact_dedupe(&rows, candidate_prompt_key, gold_class, |c| c.split);
    let kept = rows
        .into_iter()
        .zip(plan.outcomes.iter())
        .filter_map(|(c, o)| (*o == DedupeOutcome::Keep).then_some(c))
        .collect();
    (kept, plan)
}

/// Every `--target NAME=FILE` set, read as `{"id", "text"}` JSONL and checked against the
/// config's sha256 pin. The given names must be exactly the pinned names; an empty set is
/// refused, because a scan against nothing is not a check.
pub fn read_targets(
    pins: &BTreeMap<String, String>,
    given: &[(String, PathBuf)],
) -> Result<(Vec<TargetSet>, BTreeMap<String, String>), String> {
    let names: BTreeSet<&String> = given.iter().map(|(n, _)| n).collect();
    let pinned: BTreeSet<&String> = pins.keys().collect();
    if names != pinned || names.len() != given.len() {
        return Err(format!(
            "targets {names:?} are not exactly the config's pinned {pinned:?}, each once"
        ));
    }
    let mut out = Vec::new();
    let mut digests = BTreeMap::new();
    for (name, path) in given {
        let (set, got) = read_target_file(name, path)?;
        decisions::check_pin(
            path,
            &got.sha256,
            &pins[name],
            &format!("the config (target {name})"),
        )?;
        decisions::record_input(&mut digests, format!("target/{name}"), got);
        out.push(set);
    }
    Ok((out, digests))
}

/// One target set read as `{"id", "text"}` JSONL, with the file's sha256 and line facts. The one
/// reader every caller shares (`read_targets` pins the sha against the config's; `qd-train-data`
/// reports it). A repeated id and an empty set are refused: a scan against nothing is not a
/// check, and an id names one row, since the scan reports exclusions by id.
pub fn read_target_file(
    name: &str,
    path: &std::path::Path,
) -> Result<(TargetSet, decisions::Lines), String> {
    let mut rows = Vec::new();
    // Refused with both line numbers.
    let mut first_line: BTreeMap<String, usize> = BTreeMap::new();
    let got = decisions::for_lines(path, decisions::Role::Reference, |n, r| {
        let what = format!("{name}:{n}");
        let id = decisions::get_str(&r, "id", &what)?.to_owned();
        if let Some(first) = first_line.insert(id.clone(), n) {
            return Err(format!(
                "{}:{n}: target set {name}: id {id:?} repeats line {first}",
                path.display()
            ));
        }
        rows.push((id, decisions::get_str(&r, "text", &what)?.to_owned()));
        Ok(())
    })?;
    if rows.is_empty() {
        return Err(format!(
            "target set {name} is empty: a scan against nothing is not a check"
        ));
    }
    Ok(((name.to_owned(), rows), got))
}

/// One row of an `examples.jsonl` as the scan reads it: what the model is shown, which is
/// [`decisions::Candidate::text`] (the rendered context, then every option, one per line).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExampleText {
    pub id: String,
    pub source_id: String,
    pub family_id: String,
    pub text: String,
}

/// Every row of an `examples.jsonl` (`example_json`'s shape), none dropped: a row that cannot be
/// read refuses the file, because a dropped row is an unscanned row. Returns the file's sha256
/// and line facts beside the rows.
pub fn read_example_texts(
    path: &std::path::Path,
) -> Result<(Vec<ExampleText>, decisions::Lines), String> {
    let mut rows = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let got = decisions::for_lines(path, decisions::Role::Reference, |n, r| {
        let what = format!("{}:{n}", path.display());
        let id = decisions::get_str(&r, "id", &what)?.to_owned();
        if !seen.insert(id.clone()) {
            return Err(format!("{what}: id {id:?} repeats an earlier line"));
        }
        let mut text = decisions::get_str(&r, "context", &what)?.to_owned();
        let options = r
            .get("options")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{what}: \"options\" is not a list"))?;
        for o in options {
            text.push('\n');
            text.push_str(
                o.as_str()
                    .ok_or_else(|| format!("{what}: an option is not a string"))?,
            );
        }
        rows.push(ExampleText {
            id,
            source_id: decisions::get_str(&r, "source_id", &what)?.to_owned(),
            family_id: decisions::get_str(&r, "family_id", &what)?.to_owned(),
            text,
        });
        Ok(())
    })?;
    if rows.is_empty() {
        return Err(format!(
            "{}: no rows: a scan of nothing is not a check",
            path.display()
        ));
    }
    Ok((rows, got))
}

/// The rows that survived the scan, the containment record and the manifest's account of it.
pub struct Scanned<'c> {
    pub clean: Vec<&'c Candidate>,
    pub written: containment::Written,
    pub report: Value,
}

/// Scan `candidates` against every target set by word n-gram containment (the scan
/// `qd-prep decisions` runs) and drop every hit. Refuses when nothing survives.
pub fn decontaminate<'c>(
    ngram_n: u32,
    threshold: f64,
    tool: &Value,
    candidate_set: &str,
    candidates: &'c [Candidate],
    targets: &[TargetSet],
    threads: usize,
) -> Result<Scanned<'c>, String> {
    let scanned = scan(
        ngram_n,
        threshold,
        tool,
        candidate_set,
        candidates,
        targets,
        threads,
    )?;
    if scanned.clean.is_empty() {
        return Err("no row survived decontamination: a pool of nothing is refused".into());
    }
    Ok(scanned)
}

/// [`decontaminate`] without the refusal of a pool nothing survived. A producer cannot use a
/// pool of nothing, but a guard asking "is any benchmark item in this train set" must be able to
/// say *every row is one*; that is a finding, not an unrunnable scan. Everything else, the
/// positive control included, is the same.
pub fn scan<'c>(
    ngram_n: u32,
    threshold: f64,
    tool: &Value,
    candidate_set: &str,
    candidates: &'c [Candidate],
    targets: &[TargetSet],
    threads: usize,
) -> Result<Scanned<'c>, String> {
    // Refused here, not only by `read_targets`: this is `pub`, and a caller that built its
    // target sets another way must not get a scan against nothing reported as a scan.
    if targets.is_empty() {
        return Err("no target set: a decontamination against nothing is not a check".into());
    }
    if let Some((name, _)) = targets.iter().find(|(_, rows)| rows.is_empty()) {
        return Err(format!(
            "target set {name} is empty: a scan against nothing is not a check"
        ));
    }
    let Some(scaffold) = candidates.first() else {
        return Err("no candidate to scan: a pool of nothing is refused".into());
    };
    let control = positive_control(ngram_n, threshold, tool, scaffold, targets, threads)?;
    let request_bytes = decisions::containment_request_with(
        ngram_n,
        threshold,
        tool,
        candidate_set,
        candidates,
        targets,
    );
    let request = containment::parse(&request_bytes)?;
    let found = request.scan(threads)?;
    let mut hit: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for p in &found.pairs {
        let scan = request.scans[p.scan];
        let key = request.sets[scan.source][p.source_row].key;
        hit.entry(request.set_names[scan.target].to_owned())
            .or_default()
            .insert(key.to_owned());
    }
    let excluded: BTreeSet<&str> = hit.values().flatten().map(String::as_str).collect();
    let clean: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| !excluded.contains(c.id.as_str()))
        .collect();
    let report = json!({
        "n": ngram_n, "threshold": threshold,
        "excluded_by_target": hit.iter().map(|(k, v)| (k.clone(), json!(v.len())))
            .collect::<serde_json::Map<_, _>>(),
        "excluded_total": excluded.len(),
        // Beside the total: whether this scan could have excluded anything at all.
        "positive_control": control,
        // A row shorter than n words has no n-grams: it cannot be matched, and an unscanned
        // row must not read as clean.
        "rows_too_short_by_set": request.set_names.iter().zip(&found.sets)
            .map(|(name, s)| ((*name).to_owned(), json!({"rows": s.rows, "too_short": s.too_short})))
            .collect::<serde_json::Map<_, _>>(),
    });
    Ok(Scanned {
        clean,
        written: request.render(&found),
        report,
    })
}

/// How many missed target ids a failed control names.
const CONTROL_MISSES_NAMED: usize = 8;

/// The planted-copy control for every target set, run before the pool's own scan. A zero
/// exclusion count is what a disjoint pool reports, and also what a scan reports when its
/// targets can never match (GAP-SYNTH-POOLS-ZERO-EXCLUSION-NOT-POSITIVE-CONTROLLED-2026-10-06).
/// So per set, one planted candidate per target row: `scaffold` (a real candidate, carrying
/// the pool's shared question and options) with the target row's text as its context, under the
/// target row's id. It is scanned by itself against that set with the pool's n and threshold,
/// so no planted row reaches the pool's exclusion record or its count.
///
/// A target row with at least n words is checkable, and its planted copy must hit that same
/// row. A set with no checkable row, or a checkable row whose copy was missed, is refused: the
/// scan's zero would then say nothing about the pool. Every row is planted, never a sample, so
/// `planted` is the set's row count.
fn positive_control(
    ngram_n: u32,
    threshold: f64,
    tool: &Value,
    scaffold: &Candidate,
    targets: &[TargetSet],
    threads: usize,
) -> Result<Value, String> {
    let mut out = serde_json::Map::new();
    for set in targets {
        let (name, rows) = set;
        let planted: Vec<Candidate> = rows
            .iter()
            .map(|(id, text)| Candidate {
                id: id.clone(),
                group_key: id.clone(),
                context: text.clone(),
                ..scaffold.clone()
            })
            .collect();
        let bytes = decisions::containment_request_with(
            ngram_n,
            threshold,
            tool,
            "positive-control",
            &planted,
            std::slice::from_ref(set),
        );
        let request = containment::parse(&bytes)?;
        let found = request.scan(threads)?;
        let mut hit: BTreeSet<&str> = BTreeSet::new();
        for p in &found.pairs {
            let scan = request.scans[p.scan];
            let copy = request.sets[scan.source][p.source_row].key;
            if copy == request.sets[scan.target][p.target_row].key {
                hit.insert(copy);
            }
        }
        // Set 0 is the planted copies, set 1 the target set.
        // With the unified code-aware + short-target scan enabled, every target row with at least
        // one normalized token (both long code hunks and short operator-only patches) is checkable.
        let ngram_indexed = found.sets[1].indexed;
        let too_short = found.sets[1].too_short;
        let checkable = request.sets[1]
            .iter()
            .filter(|r| !crate::exact_short::code_tokens(r.text).is_empty())
            .count();
        if checkable == 0 {
            return Err(format!(
                "target set {name}: none of its {} rows has any checkable token, so no candidate \
                 can ever match it and a planted copy of each was not excluded; a scan of it \
                 reports zero exclusions whatever the pool holds",
                rows.len()
            ));
        }
        if hit.len() != checkable {
            let not_hit: Vec<&str> = request.sets[1]
                .iter()
                .filter(|r| !crate::exact_short::code_tokens(r.text).is_empty())
                .map(|r| r.key)
                .filter(|k| !hit.contains(k))
                .take(CONTROL_MISSES_NAMED)
                .collect();
            return Err(format!(
                "target set {name}: {} of {checkable} checkable rows' planted copy was not \
                 excluded by its own row (n {ngram_n}, threshold {threshold}); rows not hit, \
                 first {CONTROL_MISSES_NAMED}: {not_hit:?}",
                checkable.saturating_sub(hit.len())
            ));
        }
        out.insert(
            name.clone(),
            json!({"state": "passed", "planted": rows.len(), "checkable": checkable,
                   "ngram_indexed": ngram_indexed, "too_short": too_short,
                   "excluded": hit.len()}),
        );
    }
    Ok(Value::Object(out))
}

/// `examples.jsonl`'s bytes and what the manifest records about them.
pub struct Examples {
    pub bytes: Vec<u8>,
    pub sha256: String,
    pub rows: usize,
    /// Per stratum: `{"train", "val"}` row counts.
    pub selected: Value,
    pub noul: usize,
    /// Per family: rows by the gold option's position, or `noul`. A source whose gold sits in
    /// one position is visible here (the PriDe lever).
    pub gold_position: Value,
    /// Strata and families with val rows and no train rows
    /// ([`decisions::val_strata_without_train`]): a val row there measures something the model
    /// never trained on. Report only; nothing is dropped (rule 2).
    pub val_without_train: Value,
}

/// The manifest's `allocation.state` when a cap table chose the rows (`qd-prep decisions`).
pub const ALLOCATION_APPLIED: &str = "applied";
/// The manifest's `allocation.state` for a candidate pool no cap table has drawn from yet
/// (`qd-prep synth`, `qd-prep convert`).
pub const ALLOCATION_NOT_APPLIED: &str = "not_applied";

/// The manifest's `allocation` block. `qd_data.decisions.load_decision_pool` admits only
/// [`ALLOCATION_APPLIED`], so a candidate pool cannot enter a mixture until an allocation over
/// every pool has drawn from it: otherwise families would be weighted by how many rows a
/// generator or source happens to yield
/// (GAP-V6-THREE-POOL-PRODUCERS-CAPS-APPLIED-IN-DECISIONS-ONLY-2026-10-06).
pub fn allocation(applied: bool, detail: &str) -> Value {
    let state = if applied {
        ALLOCATION_APPLIED
    } else {
        ALLOCATION_NOT_APPLIED
    };
    json!({"state": state, "detail": detail})
}

/// Serialise `rows` in the `qd-decisions/v1` row format (`decisions::example_json`).
pub fn examples(rows: &[&Candidate]) -> Result<Examples, String> {
    let mut bytes = Vec::new();
    let mut selected: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut gold_position: BTreeMap<&str, BTreeMap<String, usize>> = BTreeMap::new();
    let mut noul = 0usize;
    for c in rows {
        // The last gate before bytes: a row a producer let through malformed is refused here by
        // name, never written (and never a panic on an out-of-range gold).
        if let Some(reason) = decisions::structural_refusal(c) {
            return Err(format!(
                "pool row {}: {reason}; every row is checked before it is written",
                c.id
            ));
        }
        if c.split != "train" && c.split != "val" {
            return Err(format!(
                "pool row {}: split {:?}; a pool holds only train and val rows",
                c.id, c.split
            ));
        }
        serde_json::to_writer(&mut bytes, &decisions::example_json(c))
            .map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        let s = selected.entry(c.stratum.as_str()).or_default();
        if c.split == "val" {
            s.1 += 1;
        } else {
            s.0 += 1;
        }
        let pos = match c.gold {
            Gold::Option(i) => i.to_string(),
            Gold::Noul => {
                noul += 1;
                "noul".to_owned()
            }
        };
        *gold_position
            .entry(c.family_id.as_str())
            .or_default()
            .entry(pos)
            .or_default() += 1;
    }
    let avail: BTreeMap<String, decisions::Avail> = selected
        .iter()
        .map(|(k, (t, v))| ((*k).to_owned(), decisions::Avail { train: *t, val: *v }))
        .collect();
    Ok(Examples {
        val_without_train: decisions::val_without_train_json(&avail),
        sha256: sha256_hex(&bytes),
        bytes,
        rows: rows.len(),
        selected: selected
            .iter()
            .map(|(k, (t, v))| ((*k).to_owned(), json!({"train": t, "val": v})))
            .collect::<serde_json::Map<_, _>>()
            .into(),
        noul,
        gold_position: json!(gold_position),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(id: &str, context: &str, gold: Gold, split: &'static str) -> Candidate {
        Candidate {
            id: id.to_owned(),
            source_id: "t/source",
            family_id: "t.family".to_owned(),
            stratum: "t.family/x".to_owned(),
            group_key: id.to_owned(),
            licence: "mit".to_owned(),
            context: context.to_owned(),
            question: "Which?".to_owned(),
            slot_name: "answer".to_owned(),
            options: vec!["alpha".into(), "beta".into()],
            gold,
            label_basis: "hard",
            split,
        }
    }

    #[test]
    fn a_row_containing_a_target_is_dropped_and_counted() {
        let target_text = "the quick brown fox jumps over the lazy dog near the river bank today";
        let rows = vec![
            cand("a", target_text, Gold::Option(0), "train"),
            cand(
                "b",
                "an entirely unrelated sentence about compilers and parsers and grammars here",
                Gold::Option(1),
                "val",
            ),
        ];
        let targets: Vec<TargetSet> = vec![(
            "t".to_owned(),
            vec![("t1".to_owned(), target_text.to_owned())],
        )];
        let s =
            decontaminate(8, 0.5, &json!({"tool": "test"}), "rows", &rows, &targets, 1).unwrap();
        let ids: Vec<&str> = s.clean.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, ["b"]);
        assert_eq!(s.report["excluded_total"], 1);
        assert_eq!(s.report["excluded_by_target"]["t"], 1);
    }

    #[test]
    fn a_repeated_target_id_is_refused_with_both_line_numbers() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("qd-prep-pool-dup-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.jsonl");
        let body = b"{\"id\":\"a\",\"text\":\"x\"}\n{\"id\":\"b\",\"text\":\"y\"}\n{\"id\":\"a\",\"text\":\"z\"}\n";
        std::fs::write(&path, body).unwrap();
        let pins: BTreeMap<String, String> = [("t".to_owned(), sha256_hex(body))].into();
        let Err(err) = read_targets(&pins, &[("t".to_owned(), path)]) else {
            panic!("not refused")
        };
        assert!(
            err.contains("t.jsonl:3:") && err.contains("repeats line 1"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_scan_with_no_target_set_or_an_empty_one_is_refused() {
        let rows = vec![cand("a", "some text to scan", Gold::Option(0), "train")];
        let Err(err) = decontaminate(8, 0.5, &json!({}), "rows", &rows, &[], 1) else {
            panic!("not refused")
        };
        assert!(err.contains("against nothing"), "{err}");
        let empty: Vec<TargetSet> = vec![("t".to_owned(), Vec::new())];
        let Err(err) = decontaminate(8, 0.5, &json!({}), "rows", &rows, &empty, 1) else {
            panic!("not refused")
        };
        assert!(err.contains("target set t is empty"), "{err}");
    }

    /// A target set no candidate can match: every row has 0 words (punctuation only), so neither
    /// n-grams nor exact_short can match it.
    #[test]
    fn a_target_set_no_candidate_can_match_is_refused_not_reported_clean() {
        let rows = vec![cand(
            "a",
            "the quick brown fox jumps over the lazy dog near the river bank today",
            Gold::Option(0),
            "train",
        )];
        let empty: Vec<TargetSet> = vec![(
            "empty".to_owned(),
            vec![
                ("s1".to_owned(), "   // comment only".to_owned()),
                ("s2".to_owned(), "\n# comment only".to_owned()),
            ],
        )];
        let Err(err) = decontaminate(8, 0.5, &json!({}), "rows", &rows, &empty, 1) else {
            panic!("a scan that cannot match anything was reported as a scan")
        };
        assert!(
            err.contains("target set empty") && err.contains("planted copy"),
            "{err}"
        );
    }

    /// The control on a set that can match: a planted copy of every target row (both long and
    /// short) is excluded by its own row, the report says so beside `excluded_total`, and the
    /// planted rows reach neither the clean rows nor the exclusion count.
    #[test]
    fn every_checkable_target_rows_planted_copy_is_excluded_and_reported() {
        let rows = vec![
            cand(
                "a",
                "an entirely unrelated sentence about compilers and parsers and grammars here",
                Gold::Option(0),
                "train",
            ),
            cand(
                "b",
                "a second unrelated sentence about linkers loaders and object files today",
                Gold::Option(1),
                "val",
            ),
        ];
        let targets: Vec<TargetSet> = vec![(
            "t".to_owned(),
            vec![
                (
                    "t1".to_owned(),
                    "the quick brown fox jumps over the lazy dog near the river bank today"
                        .to_owned(),
                ),
                ("t2".to_owned(), "+a != b // fix".to_owned()),
            ],
        )];
        let s = decontaminate(8, 0.5, &json!({}), "rows", &rows, &targets, 1).unwrap();
        assert_eq!(s.clean.len(), 2);
        assert_eq!(s.report["excluded_total"], 0);
        assert_eq!(
            s.report["positive_control"]["t"],
            json!({"state": "passed", "planted": 2, "checkable": 2, "ngram_indexed": 1,
                   "too_short": 1, "excluded": 2})
        );
    }

    #[test]
    fn pool_scan_excludes_candidate_embedding_a_short_target() {
        let rows = vec![
            cand(
                "clean",
                "an entirely unrelated sentence about compilers and parsers and grammars here",
                Gold::Option(0),
                "train",
            ),
            cand(
                "leaked",
                "intro line\nSet a timer for TEN minutes!\noutro line",
                Gold::Option(1),
                "train",
            ),
        ];
        let targets: Vec<TargetSet> = vec![(
            "t".to_owned(),
            vec![
                (
                    "t1".to_owned(),
                    "the quick brown fox jumps over the lazy dog near the river bank today"
                        .to_owned(),
                ),
                ("t2".to_owned(), "Set a Timer for ten minutes".to_owned()),
            ],
        )];
        let s = decontaminate(8, 0.5, &json!({}), "rows", &rows, &targets, 1).unwrap();
        assert_eq!(s.clean.len(), 1);
        assert_eq!(s.clean[0].id, "clean");
        assert_eq!(s.report["excluded_total"], 1);
        assert_eq!(s.report["excluded_by_target"]["t"], 1);
    }

    #[test]
    fn pool_decontaminate_excludes_candidate_matching_short_target() {
        let rows = vec![
            cand(
                "short-leak",
                "Set a timer for TEN minutes!",
                Gold::Option(0),
                "train",
            ),
            cand(
                "clean",
                "an entirely unrelated sentence about compilers and parsers and grammars here",
                Gold::Option(1),
                "val",
            ),
        ];
        let targets: Vec<TargetSet> = vec![(
            "t".to_owned(),
            vec![
                (
                    "t-long".to_owned(),
                    "the quick brown fox jumps over the lazy dog near the river bank today"
                        .to_owned(),
                ),
                (
                    "t-short".to_owned(),
                    "Set a timer for ten minutes".to_owned(),
                ),
            ],
        )];
        let s = decontaminate(8, 0.5, &json!({}), "rows", &rows, &targets, 1).unwrap();
        let ids: Vec<&str> = s.clean.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, ["clean"]);
        assert_eq!(s.report["excluded_total"], 1);
        assert_eq!(s.report["positive_control"]["t"]["checkable"], 2);
        assert_eq!(s.report["positive_control"]["t"]["excluded"], 2);
    }

    #[test]
    fn a_short_operator_patch_embedded_in_a_pool_candidate_is_excluded() {
        let rows = vec![
            cand(
                "hit",
                "fn check(a: i32, b: i32) -> bool {\n    if a != b {\n        return true;\n    }\n    false\n}",
                Gold::Option(0),
                "train",
            ),
            cand(
                "clean-flipped-op",
                "fn check(a: i32, b: i32) -> bool {\n    if a == b {\n        return true;\n    }\n    false\n}",
                Gold::Option(1),
                "val",
            ),
        ];
        let targets: Vec<TargetSet> = vec![(
            "code".to_owned(),
            vec![("p1".to_owned(), "+a != b // security fix".to_owned())],
        )];
        let s = decontaminate(8, 0.5, &json!({}), "rows", &rows, &targets, 1).unwrap();
        let kept: Vec<&str> = s.clean.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(kept, vec!["clean-flipped-op"]);
        assert_eq!(s.report["excluded_total"], 1);
    }

    #[test]
    fn nothing_surviving_is_refused() {
        let text = "the quick brown fox jumps over the lazy dog near the river bank today";
        let rows = vec![cand("a", text, Gold::Option(0), "train")];
        let targets: Vec<TargetSet> =
            vec![("t".to_owned(), vec![("t1".to_owned(), text.to_owned())])];
        assert!(decontaminate(8, 0.5, &json!({}), "rows", &rows, &targets, 1).is_err());
    }

    #[test]
    fn examples_count_strata_noul_and_gold_positions() {
        let rows = [
            cand("a", "x", Gold::Option(1), "train"),
            cand("b", "y", Gold::Noul, "val"),
        ];
        let refs: Vec<&Candidate> = rows.iter().collect();
        let e = examples(&refs).unwrap();
        assert_eq!(e.rows, 2);
        assert_eq!(e.noul, 1);
        assert_eq!(e.selected["t.family/x"]["train"], 1);
        assert_eq!(e.selected["t.family/x"]["val"], 1);
        assert_eq!(e.gold_position["t.family"]["1"], 1);
        assert_eq!(e.gold_position["t.family"]["noul"], 1);
        assert_eq!(e.bytes.iter().filter(|b| **b == b'\n').count(), 2);
        assert_eq!(e.sha256, sha256_hex(&e.bytes));
    }

    /// The last gate before bytes refuses by name what a producer let through: before this
    /// check an out-of-range gold panicked in `example_json`'s index (exit 101), and a held-out
    /// row was written as train.
    #[test]
    fn examples_refuse_a_malformed_or_held_out_row_by_name() {
        let bad_gold = cand("g", "x", Gold::Option(5), "train");
        let Err(err) = examples(&[&bad_gold]) else {
            panic!("not refused")
        };
        assert!(err.contains("pool row g: gold_not_in_options"), "{err}");
        let mut many = cand("m", "x", Gold::Option(0), "train");
        many.options = (0..=decisions::MAX_OPTIONS)
            .map(|i| format!("o{i}"))
            .collect();
        let Err(err) = examples(&[&many]) else {
            panic!("not refused")
        };
        assert!(err.contains("too_many_options"), "{err}");
        let held = cand("h", "x", Gold::Option(0), "heldout");
        let Err(err) = examples(&[&held]) else {
            panic!("not refused")
        };
        assert!(err.contains("split \"heldout\""), "{err}");
    }

    /// A stratum with val rows and no train row is reported at the seam, so every producer
    /// (synth and convert, not only decisions) names it; nothing is dropped.
    #[test]
    fn a_val_only_stratum_is_reported_and_kept() {
        let mut only_val = cand("c", "z", Gold::Option(0), "val");
        only_val.stratum = "t.family/val-only".to_owned();
        let rows = [
            cand("a", "x", Gold::Option(1), "train"),
            cand("b", "y", Gold::Option(0), "val"),
            only_val,
        ];
        let refs: Vec<&Candidate> = rows.iter().collect();
        let e = examples(&refs).unwrap();
        assert_eq!(e.rows, 3);
        assert_eq!(
            e.val_without_train,
            json!({"strata": {"t.family/val-only": 1}, "families": {}})
        );
    }

    #[test]
    fn a_target_set_not_pinned_or_given_twice_is_refused() {
        let pins: BTreeMap<String, String> = [("a".to_owned(), "0".repeat(64))].into();
        let twice = [
            ("a".to_owned(), PathBuf::from("/x")),
            ("a".to_owned(), PathBuf::from("/y")),
        ];
        assert!(read_targets(&pins, &twice).is_err());
        let other = [("b".to_owned(), PathBuf::from("/x"))];
        assert!(read_targets(&pins, &other).is_err());
    }

    #[test]
    fn conflict_aware_dedupe_drops_disagreeing_groups_and_keeps_split_priority_winner() {
        let mut train_first = cand("a", "same prompt", Gold::Option(0), "train");
        train_first.group_key = "g1".to_owned();
        let mut val_reordered = cand("b", "same prompt", Gold::Option(1), "val");
        val_reordered.group_key = "g2".to_owned();
        val_reordered.options = vec!["beta".into(), "alpha".into()];
        let mut heldout_copy = cand("c", "same prompt", Gold::Option(0), "heldout");
        heldout_copy.group_key = "g3".to_owned();

        let (kept, plan) = dedupe_candidates(vec![train_first, val_reordered, heldout_copy]);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].id, "c");
        assert_eq!(plan.kept, 1);
        assert_eq!(plan.exact_duplicates, 2);
        assert_eq!(plan.conflicting_gold_duplicates_dropped, 0);

        // Disagreeing gold labels across different group_keys and option orders drop the whole group.
        let mut conflict_a = cand("x1", "ambiguous", Gold::Option(0), "heldout");
        conflict_a.group_key = "ga".to_owned();
        let mut conflict_b = cand("x2", "ambiguous", Gold::Option(0), "train");
        conflict_b.group_key = "gb".to_owned();
        conflict_b.options = vec!["beta".into(), "alpha".into()];
        let distinct = cand("x3", "unique", Gold::Noul, "train");

        let (kept, plan) = dedupe_candidates(vec![conflict_a, conflict_b, distinct]);
        let ids: Vec<&str> = kept.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, ["x3"]);
        assert_eq!(plan.kept, 1);
        assert_eq!(plan.exact_duplicates, 0);
        assert_eq!(plan.conflicting_gold_duplicates_dropped, 2);
    }
}
