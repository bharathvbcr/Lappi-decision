//! **`qd-prep label-free-set`** (lane QB, Lappi v2 R9/R9a/R9c, 2026-12-05): the label-free flip set the
//! quantised arms' C1 comparison reads, built from the job model's single-teacher pools.
//!
//! **What it is.** Per slot, one row per posting of the Sonnet- and d1-single pools
//! (`qd-prep job-pool`) that no trained row names: the arms' predictions on these rows are compared
//! for flips; no label is read into the set, and no row of it is ever a training input.
//!
//! **The rule (R9c, the weaker one).** A pool posting is excluded when its exact `posting_key` is the
//! key of any trained row, in any slot. Each slot then keeps ONE row per posting: the first line
//! for that (slot, posting) in the order the pools are given, earliest line first. So n for
//! `m(n)` is the row count per slot. Two consequences are stated in every manifest:
//!
//! 1. near-duplicates (reposts) of trained postings can remain in the set, because the exclusion is
//!    by exact key, not by repost cluster (the persisted cluster ids cover non-train postings only,
//!    `job_pairs::run_clusters`, and re-running the closure would read the held-out door);
//! 2. near-duplicates inside the set make the true n smaller than the row count, so `m(n)` is
//!    tighter than it should be, which works against the quantised arm (the safe direction for an
//!    "as good as bf16" claim).
//!
//! **The door.** Refused before anything is written: a run target off the Mac (real Vani rows stay on
//! the Mac; [`run`] passes this host's target); an input or output path carrying a held-out marker,
//! as written or where it resolves; an input whose sha256 is not its pin; a line that is not JSON,
//! lacks `posting_key` or `slot`, names a slot outside the four job slots, or whose `split` is not
//! `train` (no val, test or held-out line is read into anything); no trained row read; a pool line
//! without `context`; an output that exists. Every slot has a count in the manifest, zero when absent.
//!
//! **What is written.** `rows.jsonl` (`posting_key`, `slot`, `context`, `pool`: no label, no
//! reading, no teacher field) and `manifest.json` ([`FORMAT`]: the input pins, the rule, the rows
//! file's sha256 and counts per slot), both mode 0444. The summary line is counts only.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::files;
use crate::job_pairs::SLOTS;
use crate::sha256::sha256_hex;
use qd_train::pool_rule::RunTarget;

/// The manifest's format.
pub const FORMAT: &str = "qd-label-free-flip-set.v1";
/// The only run target the set is written for: its rows stay on this Mac.
pub const RUN_TARGET: &str = "mac-local";
/// The largest input file read (the d1-single pool is about 85 MB).
pub const MAX_INPUT_BYTES: u64 = 512 << 20;
/// The rule, as the manifest states it.
pub const RULE: &str = "exclude a pool posting whose exact posting_key is the key of any trained \
    row in any slot; per slot keep one row per posting (the first line for that slot and posting, \
    pools in the order given, earliest line first); n = rows per slot";
/// The rule's two stated consequences (R9c).
pub const CONSEQUENCES: [&str; 2] = [
    "near-duplicates (reposts) of trained postings can remain in the set: the exclusion is by \
     exact posting key, not by repost cluster",
    "near-duplicates inside the set make the true n smaller than the row count, so m(n) is tighter \
     than it should be, which works against the quantised arm (the safe direction for an 'as good \
     as bf16' claim)",
];

/// One input file and the sha256 it must hash to.
#[derive(Debug, Clone)]
pub struct Pinned {
    pub path: PathBuf,
    pub sha256: String,
}

/// What one build reads and writes.
#[derive(Debug, Clone)]
pub struct Inputs {
    /// Every trained row (the agreed pool's `rows.jsonl`): their keys are excluded in every slot.
    pub trained: Vec<Pinned>,
    /// The pools the set is drawn from, in priority order (a posting's first line wins).
    pub pools: Vec<Pinned>,
    /// The directory to create.
    pub out_dir: PathBuf,
}

/// A held-out marker in `path` as given or where it really leads (the owner's matcher,
/// [`crate::heldout`]), or a `..` segment, behind which a marker would not say where the file is.
///
/// The path's own segments are checked first; then its nearest existing ancestor is resolved
/// (`canonicalize`) and the rest of the path appended, so neither a symlink into a held-out
/// directory nor a relative path from inside one passes. An ancestor that exists but cannot be
/// resolved is an error, never a pass. Kept here rather than in `heldout::marker_segment`: that
/// matcher is also `check_held_out_path`'s positive predicate for evaluation outputs, whose
/// callers ask about the path as written.
fn held_out_marked(path: &Path) -> Result<bool, String> {
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
        || crate::heldout::marker_segment(path).is_some()
    {
        return Ok(true);
    }
    let mut base = path;
    let mut rest: Vec<&std::ffi::OsStr> = Vec::new();
    loop {
        match std::fs::canonicalize(base) {
            Ok(real) => {
                let full = rest.iter().rev().fold(real, |p, seg| p.join(seg));
                return Ok(crate::heldout::marker_segment(&full).is_some());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let (Some(parent), Some(name)) = (base.parent(), base.file_name()) else {
                    return Err(format!(
                        "{}: no existing ancestor to resolve",
                        path.display()
                    ));
                };
                rest.push(name);
                base = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
            }
            Err(e) => return Err(format!("{}: {e}", base.display())),
        }
    }
}

/// One input's lines, through the door: pinned, every line JSON with a string posting_key and
/// slot and split "train".
fn read_lines(p: &Pinned, what: &str) -> Result<Vec<Value>, String> {
    let bytes = files::read_bounded(&p.path, MAX_INPUT_BYTES, what)?;
    let got = sha256_hex(&bytes);
    if got != p.sha256 {
        return Err(format!(
            "{what} {}: sha256 is {got}, not the pinned {}",
            p.path.display(),
            p.sha256
        ));
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| format!("{what} {}: not UTF-8: {e}", p.path.display()))?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let at = || format!("{what} {} line {}", p.path.display(), n + 1);
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("{}: not JSON: {e}", at()))?;
        for key in ["posting_key", "slot"] {
            if !v
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
            {
                return Err(format!("{}: no {key}", at()));
            }
        }
        let slot = v["slot"].as_str().unwrap_or_default();
        if !SLOTS.contains(&slot) {
            return Err(format!(
                "{}: slot {slot:?} is not one of the four job slots {SLOTS:?}",
                at()
            ));
        }
        let split = v.get("split").and_then(Value::as_str);
        if split != Some("train") {
            return Err(format!(
                "{}: split is {split:?}; the set reads train lines only (no val, test or held-out line)",
                at()
            ));
        }
        out.push(v);
    }
    Ok(out)
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SlotCounts {
    pub pool_lines: u64,
    pub excluded_trained_key: u64,
    pub duplicate_posting_dropped: u64,
    pub rows: u64,
}

/// The rule on lines already through the door: per slot, the kept rows (posting_key, slot,
/// context, pool index) and the counts.
pub fn select(
    trained_keys: &HashSet<String>,
    pools: &[Vec<Value>],
) -> Result<(Vec<Value>, BTreeMap<String, SlotCounts>), String> {
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let mut rows = Vec::new();
    // Every slot has a count, a zero one when no pool line names it.
    let mut counts: BTreeMap<String, SlotCounts> = SLOTS
        .iter()
        .map(|s| ((*s).to_owned(), SlotCounts::default()))
        .collect();
    for (i, lines) in pools.iter().enumerate() {
        for v in lines {
            let key = v["posting_key"].as_str().unwrap_or_default().to_owned();
            let slot = v["slot"].as_str().unwrap_or_default().to_owned();
            let c = counts.entry(slot.clone()).or_default();
            c.pool_lines += 1;
            if trained_keys.contains(&key) {
                c.excluded_trained_key += 1;
                continue;
            }
            if !seen.insert((slot.clone(), key.clone())) {
                c.duplicate_posting_dropped += 1;
                continue;
            }
            let context = v
                .get("context")
                .filter(|c| !c.is_null())
                .ok_or_else(|| format!("pool {i}: a kept line in slot {slot} has no context"))?
                .clone();
            c.rows += 1;
            rows.push(json!({"posting_key": key, "slot": slot, "context": context, "pool": i}));
        }
    }
    Ok((rows, counts))
}

fn set_read_only(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Build the set on this host ([`RunTarget::this_host`]). The returned line is counts only.
pub fn run(io: &Inputs) -> Result<String, String> {
    run_on(io, &RunTarget::this_host())
}

/// [`run`] for a stated target: anything but the Mac is refused before a file is read. Only
/// tests state a target; the binary passes this host's.
pub fn run_on(io: &Inputs, target: &RunTarget) -> Result<String, String> {
    if *target != RunTarget::Mac {
        return Err(format!(
            "the label-free set holds real Vani rows, which stay on the Mac: refused for run \
             target {}",
            target.render()
        ));
    }
    for p in io.trained.iter().chain(&io.pools) {
        if held_out_marked(&p.path)? {
            return Err(format!(
                "{} carries a held-out marker or a '..' segment: the set reads no held-out file",
                p.path.display()
            ));
        }
        if !(p.sha256.len() == 64
            && p.sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        {
            return Err(format!(
                "the pin of {} is not 64 lowercase hex",
                p.path.display()
            ));
        }
    }
    if held_out_marked(&io.out_dir)? {
        return Err(format!(
            "{} carries a held-out marker; the set is train-partition data",
            io.out_dir.display()
        ));
    }
    if io.out_dir.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            io.out_dir.display()
        ));
    }
    let mut trained_keys: HashSet<String> = HashSet::new();
    let mut trained_lines = 0u64;
    for p in &io.trained {
        for v in read_lines(p, "trained rows")? {
            trained_lines += 1;
            trained_keys.insert(v["posting_key"].as_str().unwrap_or_default().to_owned());
        }
    }
    if trained_lines == 0 {
        return Err(
            "no trained row was read from the trained files: with nothing to exclude, every \
             pool posting would enter the set"
                .to_owned(),
        );
    }
    let pools: Vec<Vec<Value>> = io
        .pools
        .iter()
        .map(|p| read_lines(p, "pool"))
        .collect::<Result<_, _>>()?;
    let (rows, counts) = select(&trained_keys, &pools)?;
    let mut body = String::new();
    for r in &rows {
        body.push_str(&r.to_string());
        body.push('\n');
    }
    let rows_sha256 = sha256_hex(body.as_bytes());
    let pin = |p: &Pinned| {
        json!({"file": p.path.file_name().map(|n| n.to_string_lossy().into_owned()),
                                  "parent": p.path.parent().and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned()),
                                  "sha256": p.sha256})
    };
    let per_slot: BTreeMap<&String, Value> = counts
        .iter()
        .map(|(s, c)| {
            (
                s,
                json!({"pool_lines": c.pool_lines, "excluded_trained_key": c.excluded_trained_key,
                       "duplicate_posting_dropped": c.duplicate_posting_dropped, "rows": c.rows,
                       "n_for_m": c.rows}),
            )
        })
        .collect();
    let manifest = json!({
        "format": FORMAT,
        "run_target": RUN_TARGET,
        "off_mac": "never",
        "purpose": "label-free flip measurement for the quantised arms (R9a C1); never a training input",
        "rule": RULE,
        "consequences": CONSEQUENCES,
        "trained": io.trained.iter().map(pin).collect::<Vec<_>>(),
        "pools": io.pools.iter().map(pin).collect::<Vec<_>>(),
        "trained_lines": trained_lines,
        "trained_distinct_keys": trained_keys.len(),
        "rows_file": "rows.jsonl",
        "rows_sha256": rows_sha256,
        "rows": rows.len(),
        "per_slot": per_slot,
        "fields": ["posting_key", "slot", "context", "pool"],
        "not_copied": "label, readings, teachers and every other field of a pool line",
    });
    let mut text = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    text.push('\n');
    files::write_new_dir(&io.out_dir, |dir| {
        let r = dir.join("rows.jsonl");
        files::write_synced_new(&r, body.as_bytes())?;
        set_read_only(&r)?;
        let m = dir.join("manifest.json");
        files::write_synced_new(&m, text.as_bytes())?;
        set_read_only(&m)
    })?;
    let slots: Vec<String> = counts
        .iter()
        .map(|(s, c)| {
            format!(
                "{s} {} (of {} lines; {} trained-key, {} duplicate)",
                c.rows, c.pool_lines, c.excluded_trained_key, c.duplicate_posting_dropped
            )
        })
        .collect();
    Ok(format!(
        "qd-prep label-free-set: {} rows; per slot: {}; rows sha256 {rows_sha256}",
        rows.len(),
        slots.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every build here states the Mac target: [`run`] takes this host's, which off the Mac is
    /// refused before the case under test is reached.
    fn mac(io: &Inputs) -> Result<String, String> {
        run_on(io, &RunTarget::Mac)
    }

    fn line(key: &str, slot: &str, split: &str) -> String {
        json!({"posting_key": key, "slot": slot, "split": split, "context": format!("synthetic {key}"), "label": "x"}).to_string()
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("qd-label-free-{tag}-{}", std::process::id()));
        let _ignored = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn pinned(dir: &Path, name: &str, lines: &[String]) -> Pinned {
        let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
        let path = dir.join(name);
        std::fs::write(&path, &body).unwrap();
        Pinned {
            path,
            sha256: sha256_hex(body.as_bytes()),
        }
    }

    #[test]
    fn trained_keys_leave_every_slot_and_one_row_per_posting_stays() {
        let d = scratch("rule");
        let trained = pinned(&d, "agreed.jsonl", &[line("k1", "role_fit", "train")]);
        let a = pinned(
            &d,
            "d1.jsonl",
            &[
                line("k1", "seniority", "train"), // trained in another slot: excluded
                line("k2", "role_fit", "train"),
                line("k2", "role_fit", "train"), // same pool, same slot: dropped
                line("k3", "work_mode", "train"),
            ],
        );
        let b = pinned(
            &d,
            "sonnet.jsonl",
            &[
                line("k2", "role_fit", "train"), // already kept from the first pool: dropped
                line("k2", "seniority", "train"), // another slot: kept
            ],
        );
        let out = d.join("set");
        let summary = mac(&Inputs {
            trained: vec![trained],
            pools: vec![a, b],
            out_dir: out.clone(),
        })
        .unwrap();
        assert!(
            !summary.contains("synthetic"),
            "the summary is counts only: {summary}"
        );
        let rows: Vec<Value> = std::fs::read_to_string(out.join("rows.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let keys: Vec<(String, String, u64)> = rows
            .iter()
            .map(|r| {
                (
                    r["posting_key"].as_str().unwrap().to_owned(),
                    r["slot"].as_str().unwrap().to_owned(),
                    r["pool"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            keys,
            vec![
                ("k2".into(), "role_fit".into(), 0),
                ("k3".into(), "work_mode".into(), 0),
                ("k2".into(), "seniority".into(), 1),
            ]
        );
        assert!(
            rows.iter().all(|r| r.get("label").is_none()),
            "no label is copied"
        );
        let m: Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(m["format"], FORMAT);
        assert_eq!(m["per_slot"]["role_fit"]["rows"], 1);
        assert_eq!(m["per_slot"]["role_fit"]["duplicate_posting_dropped"], 2);
        assert_eq!(m["per_slot"]["seniority"]["excluded_trained_key"], 1);
        assert_eq!(m["per_slot"]["seniority"]["n_for_m"], 1);
        assert_eq!(m["consequences"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn a_target_off_the_mac_is_refused_before_anything_is_read() {
        let d = scratch("target");
        let trained = pinned(&d, "agreed.jsonl", &[line("k1", "role_fit", "train")]);
        let pool = pinned(&d, "pool.jsonl", &[line("k2", "role_fit", "train")]);
        for target in [
            RunTarget::Cloud,
            RunTarget::CloudTrainRows {
                exception: "EXC-x".into(),
            },
        ] {
            let e = run_on(
                &Inputs {
                    trained: vec![trained.clone()],
                    pools: vec![pool.clone()],
                    out_dir: d.join("o"),
                },
                &target,
            )
            .unwrap_err();
            assert!(e.contains("stay on the Mac"), "{e}");
            assert!(!d.join("o").exists());
        }
        let parent = mac(&Inputs {
            trained: vec![Pinned {
                path: d.join("../x/agreed.jsonl"),
                sha256: trained.sha256.clone(),
            }],
            pools: vec![pool],
            out_dir: d.join("o2"),
        })
        .unwrap_err();
        assert!(parent.contains("held-out marker"), "{parent}");
    }

    #[test]
    fn the_door_refuses_non_train_lines_bad_pins_held_out_paths_and_an_existing_output() {
        let d = scratch("door");
        let trained = pinned(&d, "agreed.jsonl", &[line("k1", "role_fit", "train")]);
        let try_run = |pools: Vec<Pinned>, out: &str| {
            mac(&Inputs {
                trained: vec![trained.clone()],
                pools,
                out_dir: d.join(out),
            })
        };
        for split in ["val", "test_time", "heldout_owner"] {
            let p = pinned(
                &d,
                &format!("{split}.jsonl"),
                &[line("k9", "role_fit", split)],
            );
            let e = try_run(vec![p], &format!("o-{split}")).unwrap_err();
            assert!(e.contains("train lines only"), "{e}");
            assert!(!d.join(format!("o-{split}")).exists());
        }
        let mut bad = pinned(&d, "pool.jsonl", &[line("k2", "role_fit", "train")]);
        bad.sha256 = "0".repeat(64);
        assert!(
            try_run(vec![bad], "o-pin")
                .unwrap_err()
                .contains("not the pinned")
        );
        let hd = d.join("heldout");
        std::fs::create_dir_all(&hd).unwrap();
        let marked = pinned(&hd, "pool.jsonl", &[line("k2", "role_fit", "train")]);
        assert!(
            try_run(vec![marked], "o-marked")
                .unwrap_err()
                .contains("held-out marker")
        );
        let good = pinned(&d, "good.jsonl", &[line("k2", "role_fit", "train")]);
        assert!(
            try_run(vec![good.clone()], "heldout/o")
                .unwrap_err()
                .contains("held-out marker")
        );
        std::fs::create_dir_all(d.join("exists")).unwrap();
        assert!(
            try_run(vec![good.clone()], "exists")
                .unwrap_err()
                .contains("exists")
        );
        let nokey = pinned(
            &d,
            "nokey.jsonl",
            &[json!({"slot": "role_fit", "split": "train", "context": "c"}).to_string()],
        );
        assert!(
            try_run(vec![nokey], "o-nokey")
                .unwrap_err()
                .contains("no posting_key")
        );
        let noctx = pinned(
            &d,
            "noctx.jsonl",
            &[json!({"posting_key": "k5", "slot": "role_fit", "split": "train"}).to_string()],
        );
        assert!(
            try_run(vec![noctx], "o-noctx")
                .unwrap_err()
                .contains("no context")
        );
        try_run(vec![good], "o-good").unwrap();
    }

    /// The door resolves paths: a symlink into a held-out directory, for an input or for the
    /// output's parent, is refused as the marked path itself is.
    #[test]
    fn a_symlink_into_a_held_out_directory_is_refused_for_an_input_and_the_output() {
        let d = scratch("link");
        let trained = pinned(&d, "agreed.jsonl", &[line("k1", "role_fit", "train")]);
        let hd = d.join("heldout");
        std::fs::create_dir_all(&hd).unwrap();
        let real = pinned(&hd, "pool.jsonl", &[line("k2", "role_fit", "train")]);
        let link = d.join("pool-link.jsonl");
        std::os::unix::fs::symlink(&real.path, &link).unwrap();
        let e = mac(&Inputs {
            trained: vec![trained.clone()],
            pools: vec![Pinned {
                path: link,
                sha256: real.sha256.clone(),
            }],
            out_dir: d.join("o-in"),
        })
        .unwrap_err();
        assert!(e.contains("held-out marker"), "{e}");
        assert!(!d.join("o-in").exists());
        let good = pinned(&d, "good.jsonl", &[line("k2", "role_fit", "train")]);
        let out_link = d.join("out-link");
        std::os::unix::fs::symlink(&hd, &out_link).unwrap();
        let e = mac(&Inputs {
            trained: vec![trained],
            pools: vec![good],
            out_dir: out_link.join("set"),
        })
        .unwrap_err();
        assert!(e.contains("held-out marker"), "{e}");
        assert!(!hd.join("set").exists());
    }

    #[test]
    fn a_build_that_read_no_trained_row_is_refused() {
        let d = scratch("notrained");
        let empty = pinned(&d, "agreed.jsonl", &[]);
        let pool = pinned(&d, "pool.jsonl", &[line("k2", "role_fit", "train")]);
        let e = mac(&Inputs {
            trained: vec![empty],
            pools: vec![pool],
            out_dir: d.join("o"),
        })
        .unwrap_err();
        assert!(e.contains("no trained row"), "{e}");
        assert!(!d.join("o").exists());
    }

    #[test]
    fn a_slot_outside_the_four_is_refused_and_an_absent_slot_counts_zero() {
        let d = scratch("slots");
        let trained = pinned(&d, "agreed.jsonl", &[line("k1", "role_fit", "train")]);
        let odd = pinned(&d, "odd.jsonl", &[line("k2", "salary", "train")]);
        let e = mac(&Inputs {
            trained: vec![trained.clone()],
            pools: vec![odd],
            out_dir: d.join("o-odd"),
        })
        .unwrap_err();
        assert!(e.contains("salary"), "{e}");
        assert!(!d.join("o-odd").exists());
        let pool = pinned(&d, "pool.jsonl", &[line("k2", "role_fit", "train")]);
        let out = d.join("o");
        let summary = mac(&Inputs {
            trained: vec![trained],
            pools: vec![pool],
            out_dir: out.clone(),
        })
        .unwrap();
        let m: Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("manifest.json")).unwrap())
                .unwrap();
        for slot in crate::job_pairs::SLOTS {
            assert!(m["per_slot"][slot].is_object(), "{slot}: {}", m["per_slot"]);
            assert!(summary.contains(slot), "{summary}");
        }
        assert_eq!(m["per_slot"]["sponsorship"]["rows"], 0);
        assert_eq!(m["per_slot"]["role_fit"]["rows"], 1);
    }
}
