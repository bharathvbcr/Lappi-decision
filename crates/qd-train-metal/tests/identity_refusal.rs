//! Lane QB (Lappi v2 R9, 2026-12-05): the trainer refuses a base file that is not its arm's.
//!
//! A twin base (`dequant(Q(W))`, dense bf16) has the source's config and dtype map; only the
//! base file's sha256 tells them apart. The trainer takes the arm from `--registration FILE --arm ID`
//! and checks the file it hashed against the arm's registered base before any device opens
//! (`qd_train::identity`). The tests drive `parse` and then `arm_base`, the one function `run` takes its
//! base from. They do not go through `run` itself: it refuses first without a passing preflight
//! attestation and the `qd-preflight` gate, which a synthetic fixture has no business forging
//! (`run_refuses_an_unattested_command_line_before_the_base_is_looked_at` holds that order).
//!
//! Fixtures, all synthetic: the SOURCE is tessl's tiny snapshot (`tests/run_v64`); each TWIN is a
//! copy with one data byte flipped (same header, same dtype map, a different sha256); the
//! registration names them. Every case stops before the GPU.

#![cfg(target_os = "macos")]

mod run_v64;

use std::path::{Path, PathBuf};

use ojas_qwen35::Snapshot;
use qd_export::safetensors::sha256_file;
use qd_train_metal::args::parse;
use qd_train_metal::provider::HashedBase;
use qd_train_metal::run::{RunError, arm_base, run};
use run_v64::{BATCH_TOKENS, fixture, head_init, head_pin, repo, scratch, snapshot};

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha_of(dir: &Path) -> String {
    hex(sha256_file(&dir.join("model.safetensors")).unwrap())
}

/// A copy of `src` whose weights differ from it in one data byte (`salt` picks which): the
/// header, the config and the dtype map are the source's.
fn twin(src: &Path, to: &Path, salt: u64) -> PathBuf {
    std::fs::create_dir_all(to).unwrap();
    std::fs::copy(src.join("config.json"), to.join("config.json")).unwrap();
    let mut bytes = std::fs::read(src.join("model.safetensors")).unwrap();
    let header = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let at = usize::try_from(8 + header + salt).unwrap();
    bytes[at] ^= 0x01;
    std::fs::write(to.join("model.safetensors"), bytes).unwrap();
    to.to_path_buf()
}

/// A synthetic registration in `lappi-arm-registration.v1`: one source arm and two twin arms.
fn registration(root: &Path, source: &str, q8: &str, q4: &str) -> PathBuf {
    let q = |bits: u8| serde_json::json!({"scheme": "affine", "bits": bits, "group_size": 64});
    let v = serde_json::json!({
        "format": "lappi-arm-registration.v1",
        "name": "qb-identity-synthetic",
        "status": "synthetic test fixture",
        "arms": {
            "2b.bf16": {"train_base": {"role": "source", "safetensors_sha256": source}, "quant": null},
            "2b.q8.affine-g64": {"train_base": {"role": "twin", "safetensors_sha256": q8}, "quant": q(8)},
            "2b.q4.affine-g64": {"train_base": {"role": "twin", "safetensors_sha256": q4}, "quant": q(4)},
        }
    });
    let p = root.join("registration.json");
    std::fs::write(&p, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    p
}

struct World {
    root: PathBuf,
    source: PathBuf,
    q8: PathBuf,
    q4: PathBuf,
    reg: PathBuf,
}

impl World {
    fn new(tag: &str) -> Self {
        let root = scratch(&format!("identity-{tag}"));
        let source = snapshot(&root);
        let q8 = twin(&source, &root.join("twin-q8"), 1);
        let q4 = twin(&source, &root.join("twin-q4"), 3);
        let (s, t8, t4) = (sha_of(&source), sha_of(&q8), sha_of(&q4));
        assert!(s != t8 && s != t4 && t8 != t4, "three distinct files");
        let reg = registration(&root, &s, &t8, &t4);
        Self {
            root,
            source,
            q8,
            q4,
            reg,
        }
    }
}

/// A full fine-tune command line over the v64 fixture, stopping before the GPU.
fn argv(root: &Path, snap: &Path, head_sha: &str, extra: &[&str]) -> Vec<String> {
    let fx = fixture();
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fx.join("oracle/meta.json")).unwrap())
            .unwrap();
    let mut v: Vec<String> = vec![
        "--snapshot".into(),
        snap.display().to_string(),
        "--data-root".into(),
        fx.display().to_string(),
        "--shards".into(),
        fx.join("shards/train").display().to_string(),
        "--manifest".into(),
        fx.join("data/pool/train.json").display().to_string(),
        "--qd-data".into(),
        fx.join("qd_data").display().to_string(),
        "--expect-rev".into(),
        meta["corpus_rev"].as_str().unwrap().to_owned(),
        "--head-init".into(),
        head_init().display().to_string(),
        "--head-init-sha256".into(),
        head_sha.to_owned(),
        "--head-init-content-digest".into(),
        head_pin().content_digest,
        "--out".into(),
        root.join("out").display().to_string(),
        "--ledger".into(),
        root.join("ledger")
            .join("mac-ojas-w32.jsonl")
            .display()
            .to_string(),
        "--repo".into(),
        repo().display().to_string(),
        "--seed".into(),
        "0".into(),
        "--lr".into(),
        "1e-3".into(),
        "--steps".into(),
        "1".into(),
        "--batch-tokens".into(),
        BATCH_TOKENS.to_string(),
        "--span-weight".into(),
        "1.0".into(),
        "--cap-s".into(),
        "3600".into(),
        "--operands".into(),
        "exact_f32".into(),
        "--checkpoint-every".into(),
        "1".into(),
        "--preflight-label".into(),
        "identity nominal".into(),
        "--preflight-resident-bytes".into(),
        "1048576".into(),
        "--preflight-points".into(),
        "8:2097152,64:4194304".into(),
        "--device-budget-bytes".into(),
        "1073741824".into(),
    ];
    v.extend(extra.iter().map(|s| (*s).to_owned()));
    v
}

/// `arm_base` from a command line naming `arm`, on the snapshot `run` would read.
fn base_of(w: &World, reg: &Path, snap: &Path, arm: &str) -> Result<HashedBase, RunError> {
    let reg = reg.display().to_string();
    let args = argv(
        &w.root,
        snap,
        &head_pin().sha256,
        &["--registration", &reg, "--arm", arm],
    );
    let parsed = match parse(&args) {
        Ok(a) => a,
        Err(e) => panic!("the command line with --registration/--arm does not parse: {e:?}"),
    };
    let snapshot = Snapshot::from_dir(&parsed.snapshot).expect("the snapshot reads");
    arm_base(&parsed, &snapshot)
}

/// The refusal's text, or a panic naming what came back.
fn refusal(w: &World, snap: &Path, arm: &str) -> String {
    refusal_under(w, &w.reg, snap, arm)
}

fn refusal_under(w: &World, reg: &Path, snap: &Path, arm: &str) -> String {
    match base_of(w, reg, snap, arm) {
        Err(RunError::Refused(m)) => m,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn mismatch(m: &str, arm: &str, expected: &str, got: &str) {
    assert!(
        m.contains("train base mismatch"),
        "not the identity refusal: {m}"
    );
    assert!(m.contains(arm), "the refusal names the arm {arm}: {m}");
    assert!(m.contains(expected) && m.contains(got), "both shas: {m}");
}

/// T1: a TWIN snapshot under the bf16 arm, which expects the SOURCE.
#[test]
fn t1_a_twin_snapshot_under_the_bf16_arm_is_refused_naming_both_shas() {
    let w = World::new("t1");
    let m = refusal(&w, &w.q8, "2b.bf16");
    mismatch(&m, "2b.bf16", &sha_of(&w.source), &sha_of(&w.q8));
}

/// T2: the SOURCE snapshot under the q8 arm, which expects the q8 TWIN.
#[test]
fn t2_the_source_snapshot_under_the_q8_arm_is_refused_naming_both_shas() {
    let w = World::new("t2");
    let m = refusal(&w, &w.source, "2b.q8.affine-g64");
    mismatch(&m, "2b.q8.affine-g64", &sha_of(&w.q8), &sha_of(&w.source));
}

/// T3: the q8 TWIN under the q4 arm: twins of different widths differ by sha.
#[test]
fn t3_the_q8_twin_under_the_q4_arm_is_refused_naming_both_shas() {
    let w = World::new("t3");
    let m = refusal(&w, &w.q8, "2b.q4.affine-g64");
    mismatch(&m, "2b.q4.affine-g64", &sha_of(&w.q4), &sha_of(&w.q8));
}

/// T3b: the right twin for its arm passes the identity check and is then refused by the pin: the
/// Metal trainer opens its base with no quantizer record, so it cannot write the FakeQuantBf16
/// record a twin run carries.
#[test]
fn t3b_the_matching_twin_passes_identity_and_is_refused_at_this_pin() {
    let w = World::new("t3b");
    let m = refusal(&w, &w.q4, "2b.q4.affine-g64");
    assert!(
        !m.contains("train base mismatch"),
        "the file is the arm's: {m}"
    );
    assert!(m.contains("not available at this ojas pin"), "{m}");
}

/// T4: the matching SOURCE under the bf16 arm passes the identity check, and what comes back is
/// the file that was hashed.
#[test]
fn t4_the_matching_source_passes_identity() {
    let w = World::new("t4");
    let base = base_of(&w, &w.reg, &w.source, "2b.bf16").expect("the arm's own base");
    assert_eq!(base.sha256(), sha_of(&w.source));
    assert_eq!(base.path(), w.source.join("model.safetensors"));
}

/// An unknown arm, and a draft registration, are refused before the snapshot is hashed.
#[test]
fn an_unknown_arm_and_a_draft_registration_are_refused() {
    let w = World::new("draft");
    let m = refusal(&w, &w.source, "2b.q2");
    assert!(m.contains("not in the registration"), "{m}");
    let draft = w.root.join("registration.DRAFT.json");
    std::fs::copy(&w.reg, &draft).unwrap();
    let m = refusal_under(&w, &draft, &w.source, "2b.bf16");
    assert!(m.contains("is a draft"), "{m}");
}

/// `run` asks for the preflight attestation before it looks at the base: a command line whose base
/// is also the wrong one for its arm is refused for the missing attestation, and writes nothing.
#[test]
fn run_refuses_an_unattested_command_line_before_the_base_is_looked_at() {
    let w = World::new("unattested");
    let reg = w.reg.display().to_string();
    let missing = w.root.join("no-attestation.json").display().to_string();
    let args = argv(
        &w.root,
        &w.q8,
        &head_pin().sha256,
        &[
            "--registration",
            &reg,
            "--arm",
            "2b.bf16",
            "--preflight-attestation",
            &missing,
        ],
    );
    let parsed = parse(&args).expect("parses");
    match run(&parsed) {
        Err(RunError::Refused(m)) => assert!(
            m.contains("preflight attestation") && !m.contains("train base mismatch"),
            "{m}"
        ),
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert!(!parsed.ledger.exists(), "a refused run writes no row");
}

/// T5: a bf16 run's recipe is byte-identical with the new inputs. The digest is of
/// `checkpoint_recipe()` then `recipe_extra(5)` (compact JSON, one per line). [`T5_GOLDEN`] was
/// printed by this test's RED form at 899c1b51 (c2fac840 code) for the same command line WITHOUT
/// `--registration`/`--arm` (the qb-red hold log, AUDIT/lappi-v2-2026-12-04/qb/red-qb.txt); the
/// recipe holds no path, so the digest does not depend on the scratch directory.
#[test]
fn t5_the_bf16_recipe_is_byte_identical_with_the_new_inputs() {
    let w = World::new("t5");
    let reg = w.reg.display().to_string();
    let a = parse(&argv(
        &w.root,
        &w.source,
        &head_pin().sha256,
        &["--registration", &reg, "--arm", "2b.bf16"],
    ))
    .expect("the command line with --registration/--arm parses");
    assert_eq!(recipe_sha(&w.root, &a), T5_GOLDEN);
}

/// The bf16 recipe digest at c2fac840 (see T5).
const T5_GOLDEN: &str = "b2cd38f7e610b821aa4f0c48bf6d1b49bf3ff5458abaf42a208cf2cc7ec9dd2c";

fn recipe_sha(root: &Path, a: &qd_train_metal::args::TrainArgs) -> String {
    let mut text = serde_json::to_vec(&a.checkpoint_recipe()).unwrap();
    text.push(b'\n');
    text.extend(serde_json::to_vec(&a.recipe_extra(5)).unwrap());
    text.push(b'\n');
    let p = root.join("recipe.bytes");
    std::fs::write(&p, &text).unwrap();
    hex(sha256_file(&p).unwrap())
}
