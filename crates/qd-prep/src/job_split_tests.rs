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
        let got =
            assign_with_mode(&freeze, 20260919, &owners, &rows, DedupeMode::LegacyV0).unwrap();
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
    version_with_company(key, "", text)
}

fn version_with_company(key: &str, company: &str, text: &str) -> Version {
    Version {
        key: key.into(),
        company: company.into(),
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
        assert_eq!(val, ["v-clean"], "{:?}", got.counts);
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
        assert_eq!(c.get("val:door_unscannable"), Some(&1), "{c:?}");
        assert_eq!(c.get("val:passed"), Some(&1), "{c:?}");
        assert!(
            !c.keys()
                .any(|k| k.starts_with("test") || k.starts_with("heldout"))
        );
    }
    let orphan = vec![version("nobody", &words("z", 12))];
    assert!(version_door(&door, &placements, &orphan, 1).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The exact bytes Vani's exporter (`internal/eval/doorprint.go`, `ExportDoorFingerprints`)
/// writes in `TestExportDoorFingerprintFile` with `VANI_DOOR_EXPORT_OUT` set, at Vani
/// 6b6681da: one posting, key `held-1`, [`VANI_EXPORT_TEXT`], seed `DoorSeed` (20260919).
/// Vani's test pins the same file's digest (8e55d0f3...), its first signature value and its
/// 9 n-grams. Committed so the format contract is checked on every host, not only where the
/// sibling Vani checkout and Go are present ([`vani_export_loads_through_the_posting_door`]).
const VANI_EXPORT_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/vani-door-export-6b6681da.json"
);
/// The posting text of Vani's `TestExportDoorFingerprintFile`.
const VANI_EXPORT_TEXT: &str = "The senior platform engineer builds reliable systems for the team in the city office every week";

fn vani_checkout() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../apps/Vani")
}

#[test]
fn vani_export_fixture_loads_through_the_posting_door_and_is_the_door_rust_builds() {
    let dir = scratch("vani-fixture");
    let path = dir.join("heldout").join("signatures.json");
    let bytes = std::fs::read(VANI_EXPORT_FIXTURE).expect("the committed Vani export");
    std::fs::write(&path, &bytes).unwrap();
    let door = PostingDoor::load(&path).expect("the door loads Vani's file");
    assert_eq!(door.len(), 1);
    assert_eq!(door.seed(), 20260919);
    let doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        doc["digest"],
        "8e55d0f35df37ecc6c88a45abe67073d30bbeaa952233d987e67d8336efe711d"
    );
    assert_eq!(doc["entries"][0]["key"], "held-1");
    assert_eq!(doc["entries"][0]["n_ngrams"], 9);
    assert_eq!(doc["entries"][0]["signature"][0], "01c5dece6d155d9f");
    // Go and Rust sign the same text into the same document: every field, every value.
    let built = PostingDoor::build(
        20260919,
        &[("held-1".to_owned(), VANI_EXPORT_TEXT.to_owned())],
    )
    .unwrap();
    assert_eq!(built.to_json(), doc);
    assert_eq!(door.to_json(), built.to_json());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "needs the sibling Vani checkout (../../../../apps/Vani from this crate) and go; run with --ignored"]
fn vani_export_loads_through_the_posting_door() {
    let vani = vani_checkout();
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
    // The live export is still the committed fixture's bytes; if Vani's format moved on, the
    // fixture (and the always-run test over it) must move with it.
    assert_eq!(
        std::fs::read(&path).unwrap(),
        std::fs::read(VANI_EXPORT_FIXTURE).unwrap(),
        "Vani's export differs from {VANI_EXPORT_FIXTURE}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

fn employers_in_train_bucket(salt: &str, count: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(count);
    for i in 0..10_000 {
        let name = format!("boiler-employer-{i}");
        let b = employer_bucket(salt, &name);
        if b != 0 && b != 1 {
            out.push(name);
            if out.len() == count {
                return out;
            }
        }
    }
    panic!("could not find {count} train-bucket employers");
}

#[test]
fn shared_boilerplate_across_five_employers_does_not_merge_short_into_long_while_true_reposts_merge()
 {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let companies = employers_in_train_bucket(&loaded.salt, 7);
    let owners = HashSet::new();
    let boiler = words("equaloppbenefitslegal", 30);

    // Five distinct employers (with mixed casing and surrounding whitespace) carry the boilerplate
    // block, pushing its employer document frequency to T = 5.
    let mut rows = vec![
        posting(
            "short-boiler-train",
            &format!("  {}  ", companies[0].to_uppercase()),
            "2026-10-01",
            &format!("{} {boiler}", words("shortdistinct", 10)),
        ),
        posting(
            "long-boiler-test",
            &companies[1],
            "2026-11-05",
            &format!("{} {boiler}", words("longdistinct", 80)),
        ),
        posting("boiler-only-train", &companies[2], "2026-10-01", &boiler),
        posting(
            "filler-emp3",
            &companies[3],
            "2026-10-01",
            &format!("{} {boiler}", words("empthree", 25)),
        ),
        posting(
            "filler-emp4",
            &companies[4],
            "2026-10-01",
            &format!("{} {boiler}", words("empfour", 25)),
        ),
    ];

    // True Jaccard repost: train posting identical to a test_time posting.
    let repost_text = words("truerepostrole", 25);
    rows.push(posting(
        "repost-train",
        &companies[5],
        "2026-10-01",
        &repost_text,
    ));
    rows.push(posting(
        "repost-test",
        &companies[5],
        "2026-11-05",
        &repost_text,
    ));

    // True distinctive containment repost: short distinctive text inside a long test_time posting,
    // even with boilerplate also present.
    let distinctive = words("realcontainedrole", 15);
    rows.push(posting(
        "contained-train",
        &companies[6],
        "2026-10-01",
        &format!("{distinctive} {boiler}"),
    ));
    rows.push(posting(
        "contained-test",
        &companies[6],
        "2026-11-05",
        &format!("{distinctive} {boiler} {}", words("extrapadding", 70)),
    ));

    let v2 = assign(&freeze, 20260919, &owners, &rows).unwrap();
    let v2_splits: HashMap<&str, &str> = v2
        .placements
        .iter()
        .map(|p| (p.key.as_str(), p.split.as_str()))
        .collect();
    assert_eq!(
        v2_splits["short-boiler-train"], "train",
        "shared boilerplate across >= 5 employers must not pull short posting out of train"
    );
    assert_eq!(
        v2_splits["boiler-only-train"], "train",
        "zero-free-gram posting must not get a containment edge"
    );
    assert_eq!(v2_splits["long-boiler-test"], "test_time");
    assert_eq!(
        v2_splits["repost-train"], "test_time",
        "true Jaccard repost must still merge"
    );
    assert_eq!(
        v2_splits["contained-train"], "test_time",
        "true distinctive containment repost must still merge"
    );
    assert_eq!(v2.report.dedupe_mode, DedupeMode::ExactBoilerplateAware);
    assert!(v2.report.edges_exact_jaccard >= 1, "{:?}", v2.report);
    assert!(
        v2.report.edges_free_containment_only >= 1,
        "{:?}",
        v2.report
    );
    assert_eq!(v2.report.zero_free_gram_postings, 1, "{:?}", v2.report);
    let v2_json = v2.report.to_json();
    assert_eq!(v2_json["dedupe_mode"], "v2_t5");
    assert_eq!(v2_json["boilerplate_employer_threshold"], 5);
    assert_eq!(v2_json["zero_free_gram_postings"], 1);
    assert_eq!(
        v2_json["edges"]["exact_jaccard"],
        v2.report.edges_exact_jaccard
    );
    assert_eq!(
        v2_json["edges"]["boilerplate_free_containment_only"],
        v2.report.edges_free_containment_only
    );

    // Under legacy V0, the boilerplate-only containment edges DO pull short postings to test_time,
    // and the report JSON keeps the frozen schema without v2 fields.
    let v0 = assign_with_mode(&freeze, 20260919, &owners, &rows, DedupeMode::LegacyV0).unwrap();
    let v0_splits: HashMap<&str, &str> = v0
        .placements
        .iter()
        .map(|p| (p.key.as_str(), p.split.as_str()))
        .collect();
    assert_eq!(v0_splits["short-boiler-train"], "test_time");
    assert_eq!(v0_splits["boiler-only-train"], "test_time");
    let v0_json = v0.report.to_json();
    assert!(v0_json.get("dedupe_mode").is_none(), "{v0_json}");
    assert!(
        v0_json.get("zero_free_gram_postings").is_none(),
        "{v0_json}"
    );
    assert!(v0_json["edges"].get("exact_jaccard").is_none(), "{v0_json}");
}

#[test]
fn boilerplate_aware_cluster_assignments_are_identical_across_1_2_and_8_threads() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let mut rows = mixed_pool(&loaded.salt, 300);
    // Inject shared boilerplate across 6 employers into the pool as well.
    let boiler = words("sharedlegalfooter", 25);
    for (idx, row) in rows.iter_mut().take(6).enumerate() {
        row.text = format!("{} {boiler}", words(&format!("pref{idx}"), 12));
    }
    let owners: HashSet<String> = ["k17".to_string(), "k33".to_string()].into();
    let one = assign_with_threads_and_mode(
        &freeze,
        20260919,
        &owners,
        &rows,
        1,
        DedupeMode::ExactBoilerplateAware,
    )
    .unwrap();
    for threads in [2, 8] {
        let many = assign_with_threads_and_mode(
            &freeze,
            20260919,
            &owners,
            &rows,
            threads,
            DedupeMode::ExactBoilerplateAware,
        )
        .unwrap();
        assert_eq!(one.cluster, many.cluster, "{threads} threads");
        assert_eq!(one.placements, many.placements, "{threads} threads");
        assert_eq!(one.report, many.report, "{threads} threads");
    }
}

#[test]
fn version_door_ignores_boilerplate_only_containment_and_still_rejects_true_leaks() {
    let dir = scratch("vdoor-boiler");
    let path = write_door(&dir, &[("owner-1", HELD)]);
    let door = PostingDoor::load(&path).unwrap();
    let boiler = words("sharedbenefitsparagraph", 30);
    let test_repost = words("exactrepostversion", 20);
    let distinctive = words("distinctivejobcore", 15);

    let placements = vec![
        place("t-boiler-ok", "train"),
        place("t-real-jaccard", "train"),
        place("t-real-contained", "train"),
        place("t-same-sha", "train"),
        place("t-emp3", "train"),
        place("t-emp4", "train"),
        place("test-long-boiler", "test_time"),
        place("test-repost", "test_time"),
        place("test-contained", "test_time"),
        place("owner-1", "heldout_owner"),
    ];
    let versions = vec![
        version_with_company("t-boiler-ok", " Emp Zero ", &words("v1clean", 12)),
        // Later version shares only boilerplate with test-long-boiler.
        version_with_company(
            "t-boiler-ok",
            "emp zero",
            &format!("{} {boiler}", words("laterdistinct", 10)),
        ),
        version_with_company("t-real-jaccard", "emp-a", &words("jacv1", 12)),
        // Exact Jaccard >= 0.8 with test-repost, but distinct SHA256.
        version_with_company("t-real-jaccard", "emp-a", &format!("{test_repost} tail")),
        version_with_company("t-real-contained", "emp-b", &words("conv1", 12)),
        version_with_company(
            "t-real-contained",
            "emp-b",
            &format!("{distinctive} {boiler}"),
        ),
        version_with_company("t-same-sha", "emp-c", &words("shav1", 12)),
        version_with_company("t-same-sha", "emp-c", &test_repost),
        // Three more distinct employers carrying the boilerplate so employer df >= 5.
        version_with_company(
            "t-emp3",
            "emp-3",
            &format!("{} {boiler}", words("empthreev", 20)),
        ),
        version_with_company(
            "t-emp4",
            "emp-4",
            &format!("{} {boiler}", words("empfourv", 20)),
        ),
        version_with_company(
            "test-long-boiler",
            "emp-5",
            &format!("{} {boiler}", words("testlongdistinct", 80)),
        ),
        version_with_company("test-repost", "emp-6", &test_repost),
        version_with_company(
            "test-contained",
            "emp-7",
            &format!("{distinctive} {boiler} {}", words("testpadding", 70)),
        ),
        version_with_company("owner-1", "emp-8", HELD),
    ];

    // Under legacy V0, t-boiler-ok is falsely stopped by MinHash containment on boilerplate.
    let v0 =
        version_door_with_mode(&door, &placements, &versions, 1, DedupeMode::LegacyV0).unwrap();
    assert!(
        !v0.train.contains("t-boiler-ok"),
        "fixture must trigger legacy V0 containment"
    );

    // Under ExactBoilerplateAware (V2_T5), t-boiler-ok passes across 1, 2, and 8 threads,
    // while exact Jaccard, distinctive containment, and SHA matches are still rejected.
    for threads in [1, 2, 8] {
        let v2 = version_door(&door, &placements, &versions, threads).unwrap();
        assert!(
            v2.train.contains("t-boiler-ok"),
            "{threads} threads: {:?}",
            v2.counts
        );
        assert!(!v2.train.contains("t-real-jaccard"));
        assert!(!v2.train.contains("t-real-contained"));
        assert!(!v2.train.contains("t-same-sha"));
        assert_eq!(
            v2.counts.get("train:near_duplicate_outside_train"),
            Some(&2),
            "both t-real-jaccard and t-real-contained must be stopped by near_any: {:?}",
            v2.counts
        );
        assert_eq!(
            v2.counts.get("train:sha_match_outside_train"),
            Some(&1),
            "{:?}",
            v2.counts
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn val_postings_matching_posting_door_on_first_or_later_version_are_excluded_and_counted() {
    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let val_company = employer_with_bucket(&loaded.salt, 1);
    assert_eq!(employer_bucket(&loaded.salt, &val_company), 1);

    let dir = scratch("val-door");
    let signatures = write_door(&dir, &[("post-snap-owner", HELD)]);
    let owners = HashSet::new();

    // First-description door checks on val: clean val passes, held-out key and near-duplicate are
    // refused and recorded separately from train refusals.
    let v_clean = posting("v-clean", &val_company, "2026-10-01", FAR);
    let v_key = posting(
        "post-snap-owner",
        &val_company,
        "2026-10-01",
        &words("postsnapdistinct", 14),
    );
    let v_near = posting("v-near-held", &val_company, "2026-10-01", HELD);
    let v_short = posting("v-short-first", &val_company, "2026-10-01", "too short");
    let admitted = admit_train(
        &freeze,
        &signatures,
        &owners,
        &[v_clean, v_key, v_near, v_short],
    )
    .unwrap();
    assert!(admitted.train.is_empty());
    assert!(admitted.door_refused.is_empty());
    assert_eq!(admitted.val, vec!["v-clean".to_string()]);
    let val_refused: HashMap<&str, &str> = admitted
        .val_door_refused
        .iter()
        .map(|(k, kind)| (k.as_str(), *kind))
        .collect();
    assert_eq!(val_refused.get("post-snap-owner"), Some(&"held_out_key"));
    assert_eq!(
        val_refused.get("v-near-held"),
        Some(&"near_duplicate_of_held_out")
    );
    assert_eq!(val_refused.get("v-short-first"), Some(&"unscannable"));

    // Version-door checks on val: a later version matching the PostingDoor is excluded from val
    // and counted under val:door_* deterministically across thread counts.
    let door = PostingDoor::load(&signatures).unwrap();
    let placements = vec![
        place("v-ok", "val"),
        place("v-later-near", "val"),
        place("post-snap-owner", "val"),
        place("v-later-short", "val"),
    ];
    let versions = vec![
        version("v-ok", &words("valokone", 12)),
        version("v-ok", &words("valoktwo", 12)),
        version("v-later-near", &words("vallaterclean", 12)),
        version("v-later-near", HELD),
        version("post-snap-owner", &words("valownerkey", 12)),
        version("v-later-short", &words("vallatershort", 12)),
        version("v-later-short", "only four words here"),
    ];
    for threads in [1, 2, 8] {
        let got = version_door(&door, &placements, &versions, threads).unwrap();
        let mut val: Vec<&str> = got.val.iter().map(String::as_str).collect();
        val.sort();
        assert_eq!(val, ["v-ok"], "{threads} threads: {:?}", got.counts);
        assert_eq!(
            got.counts.get("val:door_near_duplicate"),
            Some(&1),
            "{:?}",
            got.counts
        );
        assert_eq!(
            got.counts.get("val:door_held_out_key"),
            Some(&1),
            "{:?}",
            got.counts
        );
        assert_eq!(
            got.counts.get("val:door_unscannable"),
            Some(&1),
            "{:?}",
            got.counts
        );
        assert_eq!(got.counts.get("val:passed"), Some(&1), "{:?}", got.counts);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn canonical_url_clusters_reposted_variants_in_exact_mode_and_preserves_legacy_v0() {
    assert_eq!(
        canonicalize_url(
            "  HTTPS://Boards.Greenhouse.IO/Acme/jobs/42/?utm_source=linkedin&b=2&a=1&gh_src=abc&lever-source=li&fbclid=1&gclid=2&ref=3&source=4#apply "
        ),
        "https://boards.greenhouse.io/Acme/jobs/42?a=1&b=2"
    );
    assert_eq!(
        canonicalize_url("https://EXAMPLE.COM/"),
        "https://example.com/"
    );
    assert_eq!(canonicalize_url("   "), "");

    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let company = employer_with_bucket(&loaded.salt, 2);
    let owners = HashSet::new();

    let mut early = posting("early-url", &company, "2026-10-01", &words("urlfirst", 14));
    early.url = "https://jobs.example.com/roles/123?dept=eng&loc=sf".into();
    let mut late = posting("late-url", &company, "2026-11-05", &words("urlsecond", 14));
    late.url =
        "HTTPS://JOBS.EXAMPLE.COM/roles/123/?loc=sf&utm_source=board&dept=eng#section".into();

    let v2 = assign(&freeze, 20260919, &owners, &[early.clone(), late.clone()]).unwrap();
    assert_eq!(v2.cluster[0], v2.cluster[1]);
    assert_eq!(v2.placements[0].split, "test_time");
    assert_eq!(v2.placements[1].split, "test_time");
    assert_eq!(v2.report.url_links, 1);

    // Under LegacyV0, raw URL comparison keeps them separate.
    let v0 = assign_with_mode(
        &freeze,
        20260919,
        &owners,
        &[early, late],
        DedupeMode::LegacyV0,
    )
    .unwrap();
    assert_ne!(v0.cluster[0], v0.cluster[1]);
    assert_eq!(v0.placements[0].split, "train");
    assert_eq!(v0.placements[1].split, "test_time");
    assert_eq!(v0.report.url_links, 0);
}

#[test]
fn canonical_url_strips_board_tracking_params_in_v2_and_preserves_legacy_v0() {
    assert_eq!(
        canonicalize_url(
            "https://www.linkedin.com/jobs/view/987654/?trk=public_jobs_topcard&refId=abc123&trackingId=xyz789&li_fat_id=fat1&src=feed&dept=ml"
        ),
        "https://www.linkedin.com/jobs/view/987654?dept=ml"
    );
    assert_eq!(
        canonicalize_url(
            "https://jobs.example.com/roles/55?TRK=1&REFID=2&TRACKINGID=3&LI_FAT_ID=4&SRC=5"
        ),
        "https://jobs.example.com/roles/55"
    );

    let freeze = freeze_path();
    let loaded = load_freeze(&freeze).unwrap();
    let company = employer_with_bucket(&loaded.salt, 2);
    let owners = HashSet::new();

    let mut early = posting(
        "early-board-url",
        &company,
        "2026-10-01",
        &words("boardfirst", 14),
    );
    early.url =
        "https://www.linkedin.com/jobs/view/987654?trk=feed_1&refId=r1&trackingId=t1&li_fat_id=f1&src=email"
            .into();
    let mut late = posting(
        "late-board-url",
        &company,
        "2026-11-05",
        &words("boardsecond", 14),
    );
    late.url =
        "https://www.linkedin.com/jobs/view/987654?trk=feed_2&refId=r2&trackingId=t2&li_fat_id=f2&src=alert"
            .into();

    let v2 = assign(&freeze, 20260919, &owners, &[early.clone(), late.clone()]).unwrap();
    assert_eq!(v2.cluster[0], v2.cluster[1]);
    assert_eq!(v2.placements[0].split, "test_time");
    assert_eq!(v2.placements[1].split, "test_time");
    assert_eq!(v2.report.url_links, 1);

    let v0 = assign_with_mode(
        &freeze,
        20260919,
        &owners,
        &[early, late],
        DedupeMode::LegacyV0,
    )
    .unwrap();
    assert_ne!(v0.cluster[0], v0.cluster[1]);
    assert_eq!(v0.placements[0].split, "train");
    assert_eq!(v0.placements[1].split, "test_time");
    assert_eq!(v0.report.url_links, 0);
}
