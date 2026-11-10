//! `qd_train::ledger::git_commit` leaves out only the ledger file a row is about to be appended
//! to (GAP-V5-BUILD-ROW-DIRTY-FROM-UNTRACKED-LEDGER-2026-10-03). Before, a run's own earlier row
//! (a `started` row, or a previous run's row in a new ledger) made every later row `-dirty`.
//! Mirrored by Python `qd_train.ledger._git_commit` (python/tests/test_ledger_git_commit.py).

use std::path::{Path, PathBuf};
use std::process::Command;

use qd_train::ledger::git_commit;

struct Repo(PathBuf);

impl Drop for Repo {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn git(repo: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(repo)
        .env("GIT_AUTHOR_NAME", "t")
        .env("GIT_AUTHOR_EMAIL", "t@example.com")
        .env("GIT_COMMITTER_NAME", "t")
        .env("GIT_COMMITTER_EMAIL", "t@example.com")
        .output()
        .expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

/// A clean repository with one tracked file and an empty `ledger/` directory, under the
/// workspace's `target` (not the system temp dir, so no `/var` -> `/private/var` link is needed
/// for the test to mean anything; the symlinked case is its own test below).
fn repo(tag: &str) -> (Repo, String) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target")
        .join(format!(
            "git-commit-own-ledger-{tag}-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("ledger")).unwrap();
    git(&dir, &["init", "-q"]);
    std::fs::write(dir.join("code.txt"), "code\n").unwrap();
    git(&dir, &["add", "code.txt"]);
    git(&dir, &["commit", "-q", "-m", "c"]);
    let head = git(&dir, &["rev-parse", "HEAD"]);
    (Repo(dir), head)
}

#[test]
fn the_rows_own_untracked_ledger_does_not_make_it_dirty() {
    let (r, head) = repo("untracked");
    let ledger = r.0.join("ledger/mac-ojas-x.jsonl");
    std::fs::write(&ledger, "{\"status\":\"started\"}\n").unwrap();
    assert_eq!(git_commit(&r.0, Some(&ledger)), head);
    assert_eq!(
        git_commit(&r.0, None),
        format!("{head}-dirty"),
        "unchanged without `writing`"
    );
}

#[test]
fn the_rows_own_tracked_ledger_with_appended_rows_does_not_make_it_dirty() {
    let (r, head) = repo("tracked");
    let ledger = r.0.join("ledger/mac-ojas-x.jsonl");
    std::fs::write(&ledger, "{}\n").unwrap();
    git(&r.0, &["add", "ledger/mac-ojas-x.jsonl"]);
    git(&r.0, &["commit", "-q", "-m", "ledger"]);
    let head2 = git(&r.0, &["rev-parse", "HEAD"]);
    assert_ne!(head, head2);
    std::fs::write(&ledger, "{}\n{\"status\":\"started\"}\n").unwrap();
    assert_eq!(git_commit(&r.0, Some(&ledger)), head2);
}

#[test]
fn any_other_change_still_marks_the_row_dirty() {
    let (r, head) = repo("other");
    let ledger = r.0.join("ledger/mac-ojas-x.jsonl");
    std::fs::write(&ledger, "{}\n").unwrap();
    // Another ledger file is not the one being written.
    std::fs::write(r.0.join("ledger/mac-ojas-y.jsonl"), "{}\n").unwrap();
    assert_eq!(git_commit(&r.0, Some(&ledger)), format!("{head}-dirty"));
    std::fs::remove_file(r.0.join("ledger/mac-ojas-y.jsonl")).unwrap();
    assert_eq!(git_commit(&r.0, Some(&ledger)), head);
    // A tracked edit.
    std::fs::write(r.0.join("code.txt"), "changed\n").unwrap();
    assert_eq!(git_commit(&r.0, Some(&ledger)), format!("{head}-dirty"));
}

#[test]
fn a_ledger_outside_the_repository_excludes_nothing() {
    let (r, head) = repo("outside");
    let (other, _) = repo("outside-other");
    std::fs::write(r.0.join("ledger/mac-ojas-x.jsonl"), "{}\n").unwrap();
    let elsewhere = other.0.join("ledger/mac-ojas-x.jsonl");
    std::fs::write(&elsewhere, "{}\n").unwrap();
    assert_eq!(git_commit(&r.0, Some(&elsewhere)), format!("{head}-dirty"));
}

#[test]
fn the_ledger_is_matched_through_a_symlinked_path() {
    let (r, head) = repo("symlink");
    let link = r.0.with_extension("link");
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&r.0, &link).unwrap();
    std::fs::write(r.0.join("ledger/mac-ojas-x.jsonl"), "{}\n").unwrap();
    let via_link = link.join("ledger/mac-ojas-x.jsonl");
    assert_eq!(git_commit(&r.0, Some(&via_link)), head);
    std::fs::remove_file(&link).unwrap();
}
