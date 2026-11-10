//! The frozen 2026-11-09 job split.
//!
//! The rules are read from `campaign/job-model-split-2026-11-09.json`. This module does not
//! rewrite that file and does not change the posting door's thresholds. A pool is admitted to
//! train only after [`PostingDoor::load`] succeeds. A missing, empty, or corrupt fingerprint
//! file is an error and admits no row. Reposts are closed with the door's near-duplicate rule
//! (either way), plus identical description sha256 and identical non-empty URL, so a pair
//! cannot straddle. A pool larger than [`MAX_PAIRWISE`] is refused rather than sampled.

use std::collections::HashSet;
use std::path::Path;

use serde_json::Value;

use crate::posting_door::{self, OwnedSigner, PostingDoor};
use crate::sha256::sha256_hex;

/// Pairwise closure above this many postings is refused. The snapshot is not sampled.
pub const MAX_PAIRWISE: usize = 1024;

/// The date the frozen `test_time` rule names. A file that does not name it is not this split.
const FROZEN_TIME_CUTOFF: &str = "2026-11-03";

/// One posting the split can see. `first_seen` is `YYYY-MM-DD`.
#[derive(Clone, Debug)]
pub struct JobPosting {
    pub key: String,
    pub company: String,
    pub first_seen: String,
    pub text: String,
    pub url: String,
    pub description_sha256: String,
}

/// Where one posting landed after repost closure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub key: String,
    pub split: String,
}

/// Salt and cutoff read from the freeze file.
#[derive(Clone, Debug)]
pub struct Freeze {
    pub salt: String,
    pub time_cutoff: String,
}

/// `int(sha256(salt + "|" + employer).hexdigest(), 16) mod 10`, walked digit by digit.
pub fn employer_bucket(salt: &str, employer: &str) -> u8 {
    let hex = sha256_hex(format!("{salt}|{}", employer.trim().to_lowercase()).as_bytes());
    let mut n: u32 = 0;
    for c in hex.chars() {
        let d = c.to_digit(16).expect("sha256 hex");
        n = (n * 16 + d) % 10;
    }
    n as u8
}

pub fn load_freeze(path: &Path) -> Result<Freeze, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if v["format"].as_str() != Some("lappi-job-split-freeze.v1") {
        return Err(format!("{} is not the frozen job split", path.display()));
    }
    let salt = v["splits"]["salt"]
        .as_str()
        .ok_or("the freeze has no splits.salt")?
        .to_owned();
    let rules = v["splits"]["rules_in_precedence_order"]
        .as_array()
        .ok_or("the freeze has no rules")?;
    let mut cutoff = None;
    for rule in rules {
        if rule["split"].as_str() == Some("test_time") {
            let text = rule["rule"].as_str().unwrap_or("");
            cutoff = first_date(text);
        }
    }
    let time_cutoff = cutoff.ok_or("the test_time rule has no date")?;
    if time_cutoff != FROZEN_TIME_CUTOFF {
        return Err(format!(
            "the test_time rule names {time_cutoff}, not {FROZEN_TIME_CUTOFF}"
        ));
    }
    Ok(Freeze { salt, time_cutoff })
}

fn first_date(text: &str) -> Option<String> {
    let b = text.as_bytes();
    if b.len() < 10 {
        return None;
    }
    for i in 0..=b.len() - 10 {
        let s = &text[i..i + 10];
        let ok = s.as_bytes()[4] == b'-'
            && s.as_bytes()[7] == b'-'
            && s.bytes()
                .enumerate()
                .all(|(j, c)| j == 4 || j == 7 || c.is_ascii_digit());
        if ok {
            return Some(s.to_owned());
        }
    }
    None
}

fn rank(split: &str) -> u8 {
    match split {
        "heldout_owner" => 4,
        "test_employer" => 3,
        "test_time" => 2,
        "val" => 1,
        _ => 0,
    }
}

fn initial(
    posting: &JobPosting,
    freeze: &Freeze,
    owners: &HashSet<String>,
    bucket: u8,
) -> &'static str {
    if owners.contains(&posting.key) {
        "heldout_owner"
    } else if bucket == 0 {
        "test_employer"
    } else if posting.first_seen.as_str() >= freeze.time_cutoff.as_str() {
        "test_time"
    } else if bucket == 1 {
        "val"
    } else {
        "train"
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let (a, b) = (find(parent, a), find(parent, b));
    if a != b {
        parent[b] = a;
    }
}

/// Assign every posting. `door_seed` is the fingerprint file's seed, so the MinHash family is
/// the door's. Does not read the fingerprint file; [`admit_train`] does that and fails closed.
pub fn assign(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
) -> Result<Vec<Placement>, String> {
    if postings.len() > MAX_PAIRWISE {
        return Err(format!(
            "{} postings: refusing an unbounded pool, no row is admitted",
            postings.len()
        ));
    }
    let freeze = load_freeze(freeze_path)?;
    let mut splits: Vec<&str> = Vec::with_capacity(postings.len());
    for posting in postings {
        if posting.first_seen.len() != 10 {
            return Err(format!(
                "{}: first_seen {:?} is not YYYY-MM-DD",
                posting.key, posting.first_seen
            ));
        }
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
    for i in 0..postings.len() {
        let root = find(&mut parent, i);
        if rank(splits[i]) > rank(best[root]) {
            best[root] = splits[i];
        }
    }
    let mut out = Vec::with_capacity(postings.len());
    for i in 0..postings.len() {
        let root = find(&mut parent, i);
        out.push(Placement {
            key: postings[i].key.clone(),
            split: best[root].to_owned(),
        });
    }
    Ok(out)
}

/// Train keys, in input order. The fingerprint file is loaded first: missing, empty, or
/// corrupt returns an error and admits nothing. A near-duplicate of a held-out signature is
/// not a train row even when the time and employer rules would have placed it there.
pub fn admit_train(
    freeze_path: &Path,
    signatures_path: &Path,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
) -> Result<Vec<String>, String> {
    let door = PostingDoor::load(signatures_path)?;
    let placed = assign(freeze_path, door.seed(), owner_keys, postings)?;
    let mut train = Vec::new();
    for (posting, place) in postings.iter().zip(&placed) {
        if place.split != "train" {
            continue;
        }
        if door.check(&posting.key, &posting.text).is_ok() {
            train.push(posting.key.clone());
        }
    }
    Ok(train)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posting_door::PostingDoor;
    use std::path::PathBuf;
    use std::process::Command;

    fn freeze_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../campaign/job-model-split-2026-11-09.json")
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
        assert!(admit_train(&freeze, &missing, &owners, &[row.clone()]).is_err());

        let empty = dir.join("heldout").join("empty.json");
        std::fs::write(&empty, b"").unwrap();
        assert!(admit_train(&freeze, &empty, &owners, &[row.clone()]).is_err());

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
        assert_eq!(admitted, vec!["clear".to_string()]);

        let near = posting("repost-of-held", &company, "2026-10-01", HELD);
        let admitted = admit_train(&freeze, &signatures, &owners, &[near]).unwrap();
        assert!(
            admitted.is_empty(),
            "a posting inside the door rule is not train: {admitted:?}"
        );

        let early = posting("early", &company, "2026-10-01", FAR);
        let late = posting("late", &company, "2026-11-04", FAR);
        let placed = assign(&freeze, 20260919, &owners, &[early.clone(), late.clone()]).unwrap();
        assert_eq!(placed[0].split, placed[1].split);
        assert_ne!(placed[0].split, "train", "{placed:?}");
        let admitted = admit_train(&freeze, &signatures, &owners, &[early, late]).unwrap();
        assert!(
            admitted.is_empty(),
            "a near-duplicate pair must not put either side on train: {admitted:?}"
        );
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
        assert!(door.len() >= 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
