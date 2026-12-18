//! Tests for [`super`]: the frozen rules, exact closure at scale, thread invariance, parity with
//! the earlier single-thread implementation, the closure report and its stops, and the version
//! door.

use super::*;
use crate::posting_door::PostingDoor;
use std::path::PathBuf;
use std::process::Command;

fn freeze_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../campaign/job-model-split-2026-11-09.json")
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("qd-job-split-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(p.join("heldout")).unwrap();
    p
}

fn employer_with_bucket(salt: &str, want: u8) -> String {
    for i in 0..5000 {
        let name = format!("employer-{i}");
        if employer_bucket(salt, &name) == want {
            return name;
        }
    }
    panic!("no employer landed in bucket {want}");
}

fn posting(key: &str, company: &str, day: &str, text: &str) -> JobPosting {
    JobPosting {
        key: key.into(),
        company: company.into(),
        first_seen: day.into(),
        text: text.into(),
        url: String::new(),
        description_sha256: String::new(),
    }
}

const FAR: &str = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa";
const HELD: &str =
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen";

fn write_door(dir: &Path, rows: &[(&str, &str)]) -> PathBuf {
    let path = dir.join("heldout").join("signatures.json");
    let owned: Vec<(String, String)> = rows
        .iter()
        .map(|(k, t)| ((*k).to_owned(), (*t).to_owned()))
        .collect();
    let door = PostingDoor::build(20260919, &owned).unwrap();
    door.write(&path).unwrap();
    path
}

fn splits(a: &Assignment) -> Vec<String> {
    a.placements.iter().map(|p| p.split.clone()).collect()
}

/// Distinct filler words, so two postings share no 8-gram unless a test plants one.
fn words(tag: &str, n: usize) -> String {
    (0..n)
        .map(|i| format!("w{tag}x{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The single-thread implementation this module replaced (HEAD 9353bb91), kept as the oracle
/// the threaded closure must equal on every pool it accepted (at most 1,024 postings).
fn reference_assign(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
) -> Result<Vec<String>, String> {
    if postings.len() > 1024 {
        return Err("over the reference bound".into());
    }
    let freeze = load_freeze(freeze_path)?;
    let mut splits: Vec<&str> = Vec::with_capacity(postings.len());
    for posting in postings {
        let bucket = employer_bucket(&freeze.salt, &posting.company);
        splits.push(initial(posting, &freeze, owner_keys, bucket));
    }
    let signer = OwnedSigner::from_seed(door_seed)?;
    let mut signed = Vec::with_capacity(postings.len());
    for posting in postings {
        signed.push(signer.sign(&posting.text)?);
    }
    let mut parent: Vec<usize> = (0..postings.len()).collect();
    for i in 0..postings.len() {
        for j in (i + 1)..postings.len() {
            let same_sha = !postings[i].description_sha256.is_empty()
                && postings[i].description_sha256 == postings[j].description_sha256;
            let url_i = postings[i].url.trim();
            let url_j = postings[j].url.trim();
            let same_url = !url_i.is_empty() && url_i == url_j;
            let near = match (&signed[i], &signed[j]) {
                (Some((m, a)), Some((k, b))) => posting_door::either_way_hit(*m, a, *k, b),
                _ => false,
            };
            if same_sha || same_url || near {
                union(&mut parent, i, j);
            }
        }
    }
    let mut best = splits.clone();
    for (i, split) in splits.iter().enumerate() {
        let root = find(&mut parent, i);
        if rank(split) > rank(best[root]) {
            best[root] = split;
        }
    }
    Ok((0..postings.len())
        .map(|i| best[find(&mut parent, i)].to_owned())
        .collect())
}

/// A pool with chains of reposts, a containment pair, short texts, shared URLs and shas, late
/// postings and every employer bucket, so every rule and edge kind is exercised.
fn mixed_pool(salt: &str, n: usize) -> Vec<JobPosting> {
    assert!(n >= 200, "the planted rows need at least 200");
    let companies: Vec<String> = (0..10).map(|b| employer_with_bucket(salt, b)).collect();
    let mut rows: Vec<JobPosting> = (0..n)
        .map(|i| {
            let day = if i % 7 == 0 {
                "2026-11-04"
            } else {
                "2026-10-01"
            };
            posting(
                &format!("k{i}"),
                &companies[(i * 3) % 10],
                day,
                &words(&i.to_string(), 10),
            )
        })
        .collect();
    for i in (3..n.saturating_sub(3)).step_by(11) {
        let a = words(&format!("chain{i}a"), 9);
        let b = words(&format!("chain{i}b"), 9);
        rows[i].text = a.clone();
        rows[i + 1].text = format!("{a} {b}");
        rows[i + 2].text = b;
    }
    // A short posting inside a long one: containment only.
    let core = words("contained", 12);
    rows[5].text = core.clone();
    rows[n - 5].text = format!("{core} {}", words("padding", 60));
    // An identical pair far apart: a Jaccard edge.
    let twin = words("twin", 15);
    rows[20].text = twin.clone();
    rows[n - 20].text = twin;
    rows[9].text = "too short to sign".into();
    rows[10].text = "too short to sign".into();
    rows[50].url = "https://example.test/same".into();
    rows[n - 50].url = " https://example.test/same ".into();
    rows[60].description_sha256 = "d".repeat(64);
    rows[n - 60].description_sha256 = "d".repeat(64);
    rows
}

#[test]
fn a_missing_empty_or_corrupt_fingerprint_file_admits_no_row() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    assert_eq!(loaded.time_cutoff, "2026-11-03");
    let company = employer_with_bucket(&loaded.salt, 2);
    let row = posting("job-a", &company, "2026-10-01", FAR);
    let owners = HashSet::new();
    let dir = scratch("missing");
    let missing = dir.join("heldout").join("no-such.json");
    assert!(admit_train(&freeze, &missing, &owners, std::slice::from_ref(&row)).is_err());

    let empty = dir.join("heldout").join("empty.json");
    std::fs::write(&empty, b"").unwrap();
    assert!(admit_train(&freeze, &empty, &owners, std::slice::from_ref(&row)).is_err());

    let corrupt = dir.join("heldout").join("corrupt.json");
    std::fs::write(&corrupt, b"{not json").unwrap();
    assert!(admit_train(&freeze, &corrupt, &owners, &[row]).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_near_duplicate_of_a_held_out_posting_is_not_train_and_a_repost_does_not_straddle() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let company = employer_with_bucket(&loaded.salt, 2);
    assert_ne!(employer_bucket(&loaded.salt, &company), 0);
    assert_ne!(employer_bucket(&loaded.salt, &company), 1);
    let dir = scratch("place");
    let signatures = write_door(&dir, &[("held-1", HELD)]);
    let owners = HashSet::new();

    let clear = posting("clear", &company, "2026-10-01", FAR);
    let admitted = admit_train(&freeze, &signatures, &owners, &[clear]).unwrap();
    assert_eq!(admitted.train, vec!["clear".to_string()]);

    let near = posting("repost-of-held", &company, "2026-10-01", HELD);
    let admitted = admit_train(&freeze, &signatures, &owners, &[near]).unwrap();
    assert!(admitted.train.is_empty(), "{admitted:?}");
    assert_eq!(admitted.door_refused.len(), 1, "{admitted:?}");

    let early = posting("early", &company, "2026-10-01", FAR);
    let late = posting("late", &company, "2026-11-04", FAR);
    let placed = assign(&freeze, 20260919, &owners, &[early.clone(), late.clone()]).unwrap();
    assert_eq!(placed.placements[0].split, placed.placements[1].split);
    assert_ne!(placed.placements[0].split, "train", "{placed:?}");
    assert_eq!(placed.placements[0].initial, "train");
    assert_eq!(placed.report.moved_out_of_train, 1);
    let admitted = admit_train(&freeze, &signatures, &owners, &[early, late]).unwrap();
    assert!(admitted.train.is_empty(), "{admitted:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_closure_covers_a_snapshot_sized_pool_and_a_repost_far_apart_does_not_straddle() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let company = employer_with_bucket(&loaded.salt, 2);
    let n = 3000;
    let mut rows: Vec<JobPosting> = (0..n)
        .map(|i| {
            posting(
                &format!("k{i}"),
                &company,
                "2026-10-01",
                &words(&i.to_string(), 12),
            )
        })
        .collect();
    // The last posting is late (test_time) and the first is a repost of it: the first must
    // follow it out of train even though 2,999 postings sit between them.
    let shared = words("shared", 20);
    rows[0].text = shared.clone();
    rows[n - 1].text = shared;
    rows[n - 1].first_seen = "2026-11-05".into();
    let owners = HashSet::new();
    let placed = assign(&freeze, 20260919, &owners, &rows).unwrap();
    assert_eq!(placed.placements.len(), n);
    assert_eq!(placed.placements[n - 1].split, "test_time");
    assert_eq!(
        placed.placements[0].split, "test_time",
        "the repost straddled"
    );
    assert_eq!(placed.placements[1].split, "train");
    assert_eq!(placed.report.edges_jaccard, 1);
    assert_eq!(placed.report.largest_component, 2);
    // The cluster roots name exactly the merge the closure made (step 11's cluster ids).
    assert_eq!(placed.cluster.len(), n);
    assert_eq!(
        placed.cluster[0],
        placed.cluster[n - 1],
        "the repost pair shares a root"
    );
    let distinct: HashSet<usize> = placed.cluster.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        n - 1,
        "every other posting is its own cluster"
    );
}

#[test]
fn cluster_roots_do_not_depend_on_the_thread_count_and_match_the_splits() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let rows = mixed_pool(&loaded.salt, 400);
    let owners: HashSet<String> = ["k17".to_string()].into();
    let one = assign_with_threads(&freeze, 20260919, &owners, &rows, 1).unwrap();
    let many = assign_with_threads(&freeze, 20260919, &owners, &rows, 8).unwrap();
    assert_eq!(one.cluster, many.cluster);
    // Postings that share a root share their cluster's split (the closure's rule).
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            if one.cluster[i] == one.cluster[j]
                && one.placements[i].split != SPLIT_UNSIGNABLE
                && one.placements[j].split != SPLIT_UNSIGNABLE
            {
                assert_eq!(one.placements[i].split, one.placements[j].split, "{i} {j}");
            }
        }
    }
    assert_eq!(one.cluster[50], one.cluster[350]);
    assert_eq!(one.cluster[5], one.cluster[395]);
}

#[test]
fn placements_and_the_report_do_not_depend_on_the_thread_count() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let rows = mixed_pool(&loaded.salt, 400);
    let owners: HashSet<String> = ["k17".to_string()].into();
    let one = assign_with_threads(&freeze, 20260919, &owners, &rows, 1).unwrap();
    for threads in [2, 3, 8] {
        let many = assign_with_threads(&freeze, 20260919, &owners, &rows, threads).unwrap();
        assert_eq!(one.placements, many.placements, "{threads} threads");
        assert_eq!(one.report, many.report, "{threads} threads");
    }
    let r = &one.report;
    assert!(r.edges_jaccard > 0 && r.edges_containment_only > 0, "{r:?}");
    assert_eq!((r.sha_links, r.url_links), (1, 1));
    let short: u64 = r.short_text.values().sum();
    assert_eq!(short, 2, "{r:?}");
    let s = splits(&one);
    assert_eq!(s[50], s[350]);
    assert_eq!(s[60], s[340]);
    assert_eq!(s[5], s[395], "the containment pair straddled");
    assert!(assign_with_threads(&freeze, 20260919, &owners, &rows, 0).is_err());
    assert!(assign_with_threads(&freeze, 20260919, &owners, &rows, MAX_THREADS + 1).is_err());
}

#[test]
fn the_threaded_closure_equals_the_single_thread_implementation_it_replaced() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    for n in [200, 400, 1024] {
        let rows = mixed_pool(&loaded.salt, n);
        let owners: HashSet<String> = ["k17".to_string(), "k33".to_string()].into();
        let want = reference_assign(&freeze, 20260919, &owners, &rows).unwrap();
        let got = assign(&freeze, 20260919, &owners, &rows).unwrap();
        assert_eq!(splits(&got), want, "pool of {n}");
    }
}

#[test]
fn an_unsignable_posting_is_in_no_split_and_still_pulls_its_cluster_out_of_train() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let company = employer_with_bucket(&loaded.salt, 2);
    let mut late = posting("late-huge", &company, "2026-11-05", "");
    late.text = "word ".repeat(posting_door::MAX_POSTING_BYTES / 4);
    late.url = "https://example.test/one".into();
    let early = JobPosting {
        url: "https://example.test/one".into(),
        ..posting("early", &company, "2026-10-01", FAR)
    };
    let alone = posting("alone", &company, "2026-10-01", &words("alone", 12));
    let owners = HashSet::new();
    let placed = assign(&freeze, 20260919, &owners, &[late, early, alone]).unwrap();
    assert_eq!(placed.placements[0].split, SPLIT_UNSIGNABLE);
    assert_eq!(placed.placements[0].initial, "test_time");
    assert_eq!(
        placed.placements[1].split, "test_time",
        "the URL edge still holds"
    );
    assert_eq!(placed.placements[2].split, "train");
    let r = &placed.report;
    assert_eq!(r.unsignable.get("test_time:over_byte_bound"), Some(&1));
    assert_eq!(
        r.unsignable_by_initial.get("test_time:over_byte_bound"),
        Some(&1)
    );
    // One unsignable posting of two in test_time is over 0.5%: a stop.
    assert!(r.stops().iter().any(|s| s.contains("unsignable")), "{r:?}");
}

#[test]
fn closure_moving_over_ten_percent_of_train_is_a_stop_and_ten_percent_is_not() {
    let base = ClosureReport {
        initially_train: 100,
        moved_out_of_train: 10,
        ..ClosureReport::default()
    };
    assert!(base.stops().is_empty(), "{:?}", base.stops());
    let over = ClosureReport {
        moved_out_of_train: 11,
        ..base.clone()
    };
    assert_eq!(over.stops().len(), 1);
    assert!(over.stops()[0].contains("over 10%"));
    let mut held = base;
    held.cluster_split.insert("heldout_owner".into(), 200);
    held.unsignable
        .insert("heldout_owner:unassigned_code_point".into(), 1);
    assert!(held.stops().is_empty(), "1 of 200 is exactly 0.5%");
    held.unsignable
        .insert("heldout_owner:over_byte_bound".into(), 1);
    assert_eq!(held.stops().len(), 1);
}

#[test]
fn a_key_given_twice_is_refused() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let company = employer_with_bucket(&loaded.salt, 2);
    let a = posting("same", &company, "2026-10-01", FAR);
    let owners = HashSet::new();
    assert!(assign(&freeze, 20260919, &owners, &[a.clone(), a]).is_err());
}

#[test]
fn size_buckets_are_powers_of_two() {
    let got: Vec<String> = [1, 2, 3, 4, 5, 8, 9, 1000].map(size_bucket).to_vec();
    assert_eq!(
        got,
        ["1", "2", "3-4", "3-4", "5-8", "5-8", "9-16", "513-1024"]
    );
}

fn place(key: &str, split: &str) -> Placement {
    Placement {
        key: key.into(),
        initial: split.into(),
        split: split.into(),
    }
}

fn version(key: &str, text: &str) -> Version {
    Version {
        key: key.into(),
        sha256: sha256_hex(text.as_bytes()),
        text: text.into(),
    }
}

#[test]
fn the_version_door_stops_a_later_version_that_leaks_and_never_touches_a_held_out_key() {
    let dir = scratch("vdoor");
    let path = write_door(&dir, &[("owner-1", HELD)]);
    let door = PostingDoor::load(&path).unwrap();
    let test_text = words("testpost", 14);
    let placements = vec![
        place("t-clean", "train"),
        place("t-later-leaks", "train"),
        place("t-later-held", "train"),
        place("t-same-sha", "train"),
        place("t-short", "train"),
        place("v-clean", "val"),
        place("v-leaks", "val"),
        place("v-short", "val"),
        place("test-1", "test_time"),
        place("owner-1", "heldout_owner"),
    ];
    let val_text = words("valpost", 14);
    let versions = vec![
        version("t-clean", &words("a", 12)),
        version("t-clean", &words("a2", 12)),
        version("t-later-leaks", &words("b", 12)),
        // Its second version is the val posting's text with two words more.
        version("t-later-leaks", &format!("{val_text} extra words")),
        version("t-later-held", &words("c", 12)),
        version("t-later-held", HELD),
        version("t-same-sha", &test_text),
        version("t-short", &words("d", 12)),
        version("t-short", "only five words in here"),
        version("v-clean", &val_text),
        version("v-leaks", &words("e", 12)),
        version("v-leaks", &format!("{test_text} and more")),
        version("v-short", "short val text"),
        version("test-1", &test_text),
        version("owner-1", HELD),
    ];
    for threads in [1, 3, 8] {
        let got = version_door(&door, &placements, &versions, threads).unwrap();
        let mut train: Vec<&str> = got.train.iter().map(String::as_str).collect();
        train.sort();
        let mut val: Vec<&str> = got.val.iter().map(String::as_str).collect();
        val.sort();
        assert_eq!(train, ["t-clean"], "{threads} threads: {:?}", got.counts);
        assert_eq!(val, ["v-clean", "v-short"], "{:?}", got.counts);
        let c = &got.counts;
        assert_eq!(
            c.get("train:near_duplicate_outside_train"),
            Some(&1),
            "{c:?}"
        );
        assert_eq!(c.get("train:door_near_duplicate"), Some(&1), "{c:?}");
        assert_eq!(c.get("train:sha_match_outside_train"), Some(&1), "{c:?}");
        assert_eq!(c.get("train:door_unscannable"), Some(&1), "{c:?}");
        assert_eq!(c.get("val:near_duplicate_held_out"), Some(&1), "{c:?}");
        assert_eq!(c.get("val:passed"), Some(&2), "{c:?}");
        assert!(
            !c.keys()
                .any(|k| k.starts_with("test") || k.starts_with("heldout"))
        );
    }
    let orphan = vec![version("nobody", &words("z", 12))];
    assert!(version_door(&door, &placements, &orphan, 1).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn vani_export_loads_through_the_posting_door() {
    let vani = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../apps/Vani");
    assert!(
        vani.join("go.mod").is_file(),
        "Vani checkout at {}",
        vani.display()
    );
    let dir = scratch("vani");
    let path = dir.join("heldout").join("signatures.json");
    let status = Command::new("go")
        .args([
            "test",
            "-count=1",
            "-run",
            "TestExportDoorFingerprintFile",
            "./internal/eval",
        ])
        .current_dir(&vani)
        .env("VANI_DOOR_EXPORT_OUT", &path)
        .status()
        .expect("go test");
    assert!(status.success(), "Vani fingerprint export failed");
    let door = PostingDoor::load(&path).expect("the door loads Vani's file");
    assert!(!door.is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn legacy_freeze_defaults_to_v0_and_freeze_policy_fields_parse_and_validate() {
    let legacy = load_freeze(&freeze_path()).unwrap();
    assert_eq!(legacy.closure_policy, ClosurePolicy::default());
    assert_eq!(legacy.closure_policy.mode, ClosureMode::V0);
    assert_eq!(
        legacy.closure_policy.boilerplate_employer_df,
        DEFAULT_BOILERPLATE_EMPLOYER_DF
    );
    assert_eq!(
        legacy.closure_policy.min_non_boilerplate_grams,
        DEFAULT_MIN_NON_BOILERPLATE_GRAMS
    );
    assert_eq!(legacy.closure_policy.min_val_retention, None);
    assert_eq!(legacy.closure_policy.max_component_size, None);
    assert_eq!(legacy.closure_policy.min_val_postings, None);

    let dir = scratch("freeze-policy");
    let mut v: Value =
        serde_json::from_str(&std::fs::read_to_string(freeze_path()).unwrap()).unwrap();
    v["splits"]["repost_closure"]["policy"] = json!("v2_same_employer_kept");
    v["splits"]["repost_closure"]["boilerplate_employer_df"] = json!(6);
    v["splits"]["repost_closure"]["min_non_boilerplate_grams"] = json!(4);
    v["splits"]["repost_closure"]["guardrails"] = json!({
        "min_val_retention": 0.65,
        "max_component_size": 256,
        "min_val_postings": 500,
    });
    let custom_path = dir.join("custom-freeze.json");
    std::fs::write(&custom_path, v.to_string()).unwrap();
    let loaded = load_freeze(&custom_path).unwrap();
    assert_eq!(loaded.closure_policy.mode, ClosureMode::V2SameEmployerKept);
    assert_eq!(loaded.closure_policy.boilerplate_employer_df, 6);
    assert_eq!(loaded.closure_policy.min_non_boilerplate_grams, 4);
    assert_eq!(loaded.closure_policy.min_val_retention, Some(0.65));
    assert_eq!(loaded.closure_policy.max_component_size, Some(256));
    assert_eq!(loaded.closure_policy.min_val_postings, Some(500));

    // Invalid policy mode, out-of-range retention, and zero component cap are refused.
    for (label, mutate) in [
        (
            "bad-mode",
            Box::new(|doc: &mut Value| {
                doc["splits"]["repost_closure"]["policy"] = json!("v99");
            }) as Box<dyn Fn(&mut Value)>,
        ),
        (
            "bad-retention",
            Box::new(|doc: &mut Value| {
                doc["splits"]["repost_closure"]["guardrails"]["min_val_retention"] = json!(1.5);
            }),
        ),
        (
            "zero-cap",
            Box::new(|doc: &mut Value| {
                doc["splits"]["repost_closure"]["guardrails"]["max_component_size"] = json!(0);
            }),
        ),
        (
            "zero-df",
            Box::new(|doc: &mut Value| {
                doc["splits"]["repost_closure"]["boilerplate_employer_df"] = json!(0);
            }),
        ),
    ] {
        let mut bad = v.clone();
        mutate(&mut bad);
        let p = dir.join(format!("{label}.json"));
        std::fs::write(&p, bad.to_string()).unwrap();
        assert!(load_freeze(&p).is_err(), "{label} should fail");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Finds `count` distinct employer names that all land in `want` bucket.
fn employers_in_bucket(salt: &str, want: u8, count: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(count);
    for i in 0..50_000 {
        let name = format!("emp-b{want}-{i}");
        if employer_bucket(salt, &name) == want {
            out.push(name);
            if out.len() == count {
                return out;
            }
        }
    }
    panic!("could not find {count} employers in bucket {want}");
}

#[test]
fn v2_same_employer_kept_retains_same_employer_containment_and_rejects_cross_employer_boilerplate()
{
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let emps = employers_in_bucket(&loaded.salt, 2, 6);
    // 20-word boilerplate block (13 distinct 8-grams) present in 6 distinct employers (df >= 5).
    let boilerplate = words("eoe_legal_benefits", 20);
    // Cross-employer pair: train_cross (emp 0) vs late_cross (emp 1) share only the boilerplate,
    // which is > 50% of train_cross's 8-grams.
    let train_cross = posting(
        "train-cross",
        &emps[0],
        "2026-10-01",
        &format!("{boilerplate} {}", words("cross_a", 3)),
    );
    let late_cross = posting(
        "late-cross",
        &emps[1],
        "2026-11-05",
        &format!("{boilerplate} {}", words("cross_b", 25)),
    );
    // Same-employer pair: train_same ("  EMP 2  ") vs late_same (emp 2) share the same
    // boilerplate template (>= 50% exact 8-gram containment) with different case/whitespace.
    let train_same = posting(
        "train-same",
        &format!("  {}  ", emps[2].to_uppercase()),
        "2026-10-01",
        &format!("{boilerplate} {}", words("same_a", 3)),
    );
    let late_same = posting(
        "late-same",
        &emps[2],
        "2026-11-05",
        &format!("{boilerplate} {}", words("same_b", 25)),
    );
    // Background employers 3, 4, 5 carrying the same boilerplate so employer df = 6 >= 5.
    let bg3 = posting(
        "bg-3",
        &emps[3],
        "2026-10-01",
        &format!("{boilerplate} {}", words("bg3", 30)),
    );
    let bg4 = posting(
        "bg-4",
        &emps[4],
        "2026-10-01",
        &format!("{boilerplate} {}", words("bg4", 30)),
    );
    let bg5 = posting(
        "bg-5",
        &emps[5],
        "2026-10-01",
        &format!("{boilerplate} {}", words("bg5", 30)),
    );
    let rows = vec![
        train_cross,
        late_cross,
        train_same,
        late_same,
        bg3,
        bg4,
        bg5,
    ];
    let owners = HashSet::new();

    // V0 pulls both train-cross and train-same out of train via boilerplate containment.
    let v0 =
        assign_with_policy(&freeze, 20260919, &owners, &rows, &ClosurePolicy::default()).unwrap();
    assert_eq!(v0.placements[0].split, "test_time");
    assert_eq!(v0.placements[2].split, "test_time");

    // V2 drops boilerplate containment for both cross-employer and same-employer pairs.
    let v2_policy = ClosurePolicy {
        mode: ClosureMode::V2,
        boilerplate_employer_df: 5,
        min_non_boilerplate_grams: 1,
        ..ClosurePolicy::default()
    };
    let v2 = assign_with_policy(&freeze, 20260919, &owners, &rows, &v2_policy).unwrap();
    assert_eq!(v2.placements[0].split, "train");
    assert_eq!(v2.placements[2].split, "train");
    assert_eq!(v2.report.edges_cross_employer, 0);
    assert_eq!(v2.report.edges_same_employer, 0);

    // V2SameEmployerKept keeps train-cross in train, while pulling train-same to test_time!
    let hybrid_policy = ClosurePolicy {
        mode: ClosureMode::V2SameEmployerKept,
        boilerplate_employer_df: 5,
        min_non_boilerplate_grams: 1,
        ..ClosurePolicy::default()
    };
    let hybrid = assign_with_policy(&freeze, 20260919, &owners, &rows, &hybrid_policy).unwrap();
    assert_eq!(
        hybrid.placements[0].split, "train",
        "cross-employer boilerplate must not pull train-cross"
    );
    assert_eq!(
        hybrid.placements[2].split, "test_time",
        "same-employer exact V1 containment must be preserved"
    );
    assert_eq!(hybrid.report.edges_same_employer, 1);
    assert_eq!(hybrid.report.edges_cross_employer, 0);
    assert_eq!(hybrid.report.edges_containment_only, 1);
    assert_eq!(hybrid.report.moved_out_of_train, 1);
    assert_eq!(hybrid.report.moved_out_of_train_direct, 1);
    assert_eq!(hybrid.report.moved_out_of_train_chain_only, 0);

    let j = hybrid.report.to_json();
    assert_eq!(j["policy"]["mode"], "v2_same_employer_kept");
    assert_eq!(j["edges"]["same_employer"], 1);
    assert_eq!(j["edges"]["cross_employer"], 0);
    assert_eq!(j["moved_out_of_train_direct"], 1);
    assert_eq!(j["moved_out_of_train_chain_only"], 0);
}

#[test]
fn min_non_boilerplate_grams_blocks_short_cross_employer_bridges() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let emps = employers_in_bucket(&loaded.salt, 2, 2);
    // 10-word shared core => 3 distinct 8-grams (all non-boilerplate since df = 2 < 5).
    let shared_core = words("shortbridge", 10);
    let cross_train = posting("cross-train", &emps[0], "2026-10-01", &shared_core);
    let cross_late = posting(
        "cross-late",
        &emps[1],
        "2026-11-05",
        &format!("{shared_core} {}", words("extra", 20)),
    );
    let rows = vec![cross_train.clone(), cross_late.clone()];
    let owners = HashSet::new();

    // Floor 3 allows the cross-employer containment edge (3 >= 3).
    let allow_policy = ClosurePolicy {
        mode: ClosureMode::V2SameEmployerKept,
        boilerplate_employer_df: 5,
        min_non_boilerplate_grams: 3,
        ..ClosurePolicy::default()
    };
    let allowed = assign_with_policy(&freeze, 20260919, &owners, &rows, &allow_policy).unwrap();
    assert_eq!(allowed.placements[0].split, "test_time");
    assert_eq!(allowed.report.edges_cross_employer, 1);

    // Floor 4 blocks the cross-employer containment edge (3 < 4).
    let block_policy = ClosurePolicy {
        min_non_boilerplate_grams: 4,
        ..allow_policy.clone()
    };
    let blocked = assign_with_policy(&freeze, 20260919, &owners, &rows, &block_policy).unwrap();
    assert_eq!(blocked.placements[0].split, "train");
    assert_eq!(blocked.report.edges_cross_employer, 0);

    // Same-employer exact V1 containment is still kept even when min_non_boilerplate_grams = 4.
    let same_rows = vec![
        posting("same-train", &emps[0], "2026-10-01", &shared_core),
        posting(
            "same-late",
            &emps[0],
            "2026-11-05",
            &format!("{shared_core} {}", words("extra", 20)),
        ),
    ];
    let same = assign_with_policy(&freeze, 20260919, &owners, &same_rows, &block_policy).unwrap();
    assert_eq!(same.placements[0].split, "test_time");
    assert_eq!(same.report.edges_same_employer, 1);
}

#[test]
fn report_tracks_direct_vs_chain_only_promotions_and_employer_edge_tallies() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let emps = employers_in_bucket(&loaded.salt, 2, 2);
    let seg_a = words("chain_a", 12);
    let seg_b = words("chain_b", 12);
    // late (emp 0, test_time) <-> mid (emp 0, train, direct same-employer edge)
    // mid (emp 0, train) <-> far (emp 1, train, cross-employer chain-only edge)
    let late = posting("late", &emps[0], "2026-11-05", &seg_a);
    let mid = posting("mid", &emps[0], "2026-10-01", &format!("{seg_a} {seg_b}"));
    let far = posting("far", &emps[1], "2026-10-01", &seg_b);
    let rows = vec![late, mid, far];
    let owners = HashSet::new();
    let policy = ClosurePolicy {
        mode: ClosureMode::V2SameEmployerKept,
        ..ClosurePolicy::default()
    };
    let placed = assign_with_policy(&freeze, 20260919, &owners, &rows, &policy).unwrap();
    assert_eq!(splits(&placed), ["test_time", "test_time", "test_time"]);
    let r = &placed.report;
    assert_eq!(r.moved_out_of_train, 2);
    assert_eq!(r.moved_out_of_train_direct, 1);
    assert_eq!(r.moved_out_of_train_chain_only, 1);
    assert_eq!(r.edges_same_employer, 1);
    assert_eq!(r.edges_cross_employer, 1);
    let j = r.to_json();
    assert_eq!(j["edges"]["same_employer"], 1);
    assert_eq!(j["edges"]["cross_employer"], 1);
    assert_eq!(j["moved_out_of_train_direct"], 1);
    assert_eq!(j["moved_out_of_train_chain_only"], 1);
}

#[test]
fn label_free_split_retention_guardrails_trigger_stops_appropriately() {
    let mut base = ClosureReport {
        initially_train: 1000,
        moved_out_of_train: 50,
        largest_component: 64,
        ..ClosureReport::default()
    };
    base.before.insert("val".into(), 100);
    base.after.insert("val".into(), 50);

    // Default V0 policy has no new guardrails -> no stops.
    assert!(base.stops().is_empty(), "{:?}", base.stops());

    // Exact boundary values do not trigger stops.
    let at_boundary = ClosureReport {
        policy: ClosurePolicy {
            min_val_retention: Some(0.5),
            max_component_size: Some(64),
            min_val_postings: Some(50),
            ..ClosurePolicy::default()
        },
        ..base.clone()
    };
    assert!(at_boundary.stops().is_empty(), "{:?}", at_boundary.stops());

    // Violating each guardrail triggers its corresponding stop.
    let violated_retention = ClosureReport {
        policy: ClosurePolicy {
            min_val_retention: Some(0.6),
            ..ClosurePolicy::default()
        },
        ..base.clone()
    };
    assert_eq!(violated_retention.stops().len(), 1);
    assert!(violated_retention.stops()[0].contains("val retention"));

    let violated_component = ClosureReport {
        policy: ClosurePolicy {
            max_component_size: Some(63),
            ..ClosurePolicy::default()
        },
        ..base.clone()
    };
    assert_eq!(violated_component.stops().len(), 1);
    assert!(violated_component.stops()[0].contains("largest closure component"));

    let violated_floor = ClosureReport {
        policy: ClosurePolicy {
            min_val_postings: Some(51),
            ..ClosurePolicy::default()
        },
        ..base.clone()
    };
    assert_eq!(violated_floor.stops().len(), 1);
    assert!(violated_floor.stops()[0].contains("val posting count"));

    // All three violated simultaneously produce three distinct stops.
    let all_three = ClosureReport {
        policy: ClosurePolicy {
            min_val_retention: Some(0.6),
            max_component_size: Some(32),
            min_val_postings: Some(300),
            ..ClosurePolicy::default()
        },
        ..base
    };
    assert_eq!(all_three.stops().len(), 3, "{:?}", all_three.stops());
}

#[test]
fn version_door_enforces_hybrid_policy_and_never_drops_held_out_keys() {
    let dir = scratch("vdoor-hybrid");
    let path = write_door(&dir, &[("owner-1", HELD)]);
    let door = PostingDoor::load(&path).unwrap();
    let boilerplate = words("vdoor_boilerplate", 20);
    let placements = vec![
        place("t-cross-bp", "train"),
        place("t-same-bp", "train"),
        place("v-cross-bp", "val"),
        place("test-1", "test_time"),
        place("owner-1", "heldout_owner"),
        place("bg-3", "train"),
        place("bg-4", "train"),
        place("bg-5", "train"),
    ];
    let companies: HashMap<String, String> = [
        ("t-cross-bp", "emp-a"),
        ("t-same-bp", "EMP-B "),
        ("v-cross-bp", "emp-c"),
        ("test-1", "emp-b"),
        ("owner-1", "emp-owner"),
        ("bg-3", "emp-d"),
        ("bg-4", "emp-e"),
        ("bg-5", "emp-f"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();
    let versions = vec![
        version("t-cross-bp", &words("tcross_v1", 12)),
        version(
            "t-cross-bp",
            &format!("{boilerplate} {}", words("tcross_v2", 3)),
        ),
        version("t-same-bp", &words("tsame_v1", 12)),
        version(
            "t-same-bp",
            &format!("{boilerplate} {}", words("tsame_v2", 3)),
        ),
        version("v-cross-bp", &words("vcross_v1", 12)),
        version(
            "v-cross-bp",
            &format!("{boilerplate} {}", words("vcross_v2", 3)),
        ),
        version("test-1", &format!("{boilerplate} {}", words("test1", 25))),
        version("owner-1", HELD),
        version("bg-3", &format!("{boilerplate} {}", words("bg3", 30))),
        version("bg-4", &format!("{boilerplate} {}", words("bg4", 30))),
        version("bg-5", &format!("{boilerplate} {}", words("bg5", 30))),
    ];

    // Under V0, boilerplate containment stops t-cross-bp, t-same-bp, and v-cross-bp.
    let v0 = version_door_with_policy(
        &door,
        &placements,
        &versions,
        &companies,
        &ClosurePolicy::default(),
        2,
    )
    .unwrap();
    assert!(!v0.train.contains("t-cross-bp"));
    assert!(!v0.train.contains("t-same-bp"));
    assert!(!v0.val.contains("v-cross-bp"));

    // Under V2SameEmployerKept, cross-employer boilerplate passes while same-employer containment
    // is still blocked, deterministically across thread counts, and held-out keys are untouched.
    let hybrid = ClosurePolicy {
        mode: ClosureMode::V2SameEmployerKept,
        boilerplate_employer_df: 5,
        min_non_boilerplate_grams: 1,
        ..ClosurePolicy::default()
    };
    for threads in [1, 3, 8] {
        let got =
            version_door_with_policy(&door, &placements, &versions, &companies, &hybrid, threads)
                .unwrap();
        assert!(
            got.train.contains("t-cross-bp"),
            "{threads} threads: {:?}",
            got.counts
        );
        assert!(
            !got.train.contains("t-same-bp"),
            "{threads} threads: {:?}",
            got.counts
        );
        assert!(
            got.val.contains("v-cross-bp"),
            "{threads} threads: {:?}",
            got.counts
        );
        assert_eq!(
            got.counts.get("train:near_duplicate_outside_train"),
            Some(&1),
            "{:?}",
            got.counts
        );
        assert!(
            !got.counts
                .keys()
                .any(|k| k.starts_with("test") || k.starts_with("heldout"))
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn v2_and_hybrid_closure_are_deterministic_across_thread_counts() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let rows = mixed_pool(&loaded.salt, 300);
    let owners: HashSet<String> = ["k17".to_string()].into();
    for mode in [ClosureMode::V2, ClosureMode::V2SameEmployerKept] {
        let policy = ClosurePolicy {
            mode,
            boilerplate_employer_df: 3,
            min_non_boilerplate_grams: 2,
            ..ClosurePolicy::default()
        };
        let one =
            assign_with_policy_and_threads(&freeze, 20260919, &owners, &rows, &policy, 1).unwrap();
        for threads in [2, 3, 8] {
            let many =
                assign_with_policy_and_threads(&freeze, 20260919, &owners, &rows, &policy, threads)
                    .unwrap();
            assert_eq!(
                one.placements, many.placements,
                "{mode:?} {threads} threads"
            );
            assert_eq!(one.report, many.report, "{mode:?} {threads} threads");
            assert_eq!(one.cluster, many.cluster, "{mode:?} {threads} threads");
        }
    }
}
