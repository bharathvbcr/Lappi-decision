//! v2 plan section 6, gates 4 and 5, driven through the two binaries a person runs.
//!
//! * `qd-release-check check` has an `adapter_visibility` line: a public release trained on a
//!   BY-SA, research-only or `vani-agreed` row does not pass, and a manifest that never said
//!   `private` is public. BY-SA stays admissible for a private adapter (v1's pools read it).
//! * `qd-train-data` has a `mac_only` tier (owner ruling 12): `vani-agreed` rows in a pool whose
//!   run is cloud, or does not say it is on the Mac, are a hit.
//! * The one bound exception, `--run-target cloud-train-rows:EXC-2026-11-19-J5-COLAB-TRAIN-ROWS`
//!   (Fable's ruling of 2026-11-19, item 4): exact `vani-agreed` train rows of the four career.jd
//!   families pass the tier only with an export manifest that states split train, redacted true,
//!   the format and the pool pin; every other shape is a hit. These cases carry their literals
//!   (the id, the pool pin) on purpose, so they say what the door is bound to rather than echo
//!   the constants it is compiled with.
//!
//! Every release case asserts on the `adapter_visibility` line itself, so the other checks' verdicts
//! (the results file holds only a header) cannot hide or fake it.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use sha2::Digest;

const RELEASE_BIN: &str = env!("CARGO_BIN_EXE_qd-release-check");
const TRAIN_DATA_BIN: &str = env!("CARGO_BIN_EXE_qd-train-data");

static N: AtomicU64 = AtomicU64::new(0);

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "qd-pp-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn entry(id: &str, source: &str, licence: &str) -> Value {
    json!({"row_id": id, "source_id": source, "licence_id": licence})
}

/// A release whose train manifest is `train` (as bytes), recorded with `recorded_sha` when given
/// (the file's own sha256 otherwise) and `release_visibility` in the release manifest when given.
fn release(
    dir: &Path,
    train: Option<&str>,
    recorded_sha: Option<&str>,
    release_visibility: Option<&str>,
) -> PathBuf {
    let rel = dir.join("rel");
    std::fs::create_dir_all(&rel).unwrap();
    let train_path = rel.join("train-manifest.json");
    let mut tm =
        json!({"ledger_binding": {"verified": true, "train_manifest_sha256": "ab".repeat(32)}});
    if let Some(bytes) = train {
        std::fs::write(&train_path, bytes).unwrap();
        tm["path"] = json!(train_path.display().to_string());
        tm["sha256"] = json!(recorded_sha.map_or_else(
            || {
                sha2::Sha256::digest(bytes.as_bytes())
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            },
            str::to_owned,
        ));
    } else {
        tm["path"] = json!(rel.join("absent.json").display().to_string());
        tm["sha256"] = json!("00".repeat(32));
    }
    let mut m = json!({
        "format": "qd-release.v2",
        "trained_families": ["fam.b"],
        "excluded_families": [],
        "trained_slot_shapes": {"fam.b": [["choice:4"]]},
        "expected_identity": {"weight_hash": "w", "calibration_hash": "c"},
        "train_manifest": tm,
    });
    if let Some(v) = release_visibility {
        m["adapter_visibility"] = json!(v);
    }
    std::fs::write(rel.join("release_manifest.json"), m.to_string()).unwrap();
    rel
}

/// The `adapter_visibility` line of `qd-release-check check`, and the exit code.
fn visibility_line(rel: &Path, dir: &Path) -> (Option<i32>, String) {
    let results = dir.join("results.jsonl");
    std::fs::write(
        &results,
        json!({"kind": "header", "format": "qd-replay.v1", "weight_hash": "w", "calibration_hash": "c"}).to_string() + "\n",
    )
    .unwrap();
    let out = Command::new(RELEASE_BIN)
        .args(["check", "--release"])
        .arg(rel)
        .arg("--results")
        .arg(&results)
        .args(["--min-answered", "1", "--repo"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let line = stdout
        .lines()
        .find(|l| l.contains("adapter_visibility"))
        .unwrap_or("")
        .to_owned();
    (out.status.code(), line)
}

fn manifest(visibility: Option<&str>, entries: Vec<Value>) -> String {
    let mut m = json!({"entries": entries});
    if let Some(v) = visibility {
        m["adapter_visibility"] = json!(v);
    }
    m.to_string()
}

fn line_for(train: &str, release_visibility: Option<&str>) -> String {
    let d = tmp();
    let rel = release(&d, Some(train), None, release_visibility);
    visibility_line(&rel, &d).1
}

#[test]
fn a_public_release_trained_on_a_by_sa_row_is_refused() {
    let train = manifest(
        Some("public"),
        vec![
            entry("r0", "vitaminc", "cc-by-sa-3.0"),
            entry("r1", "s", "mit"),
        ],
    );
    let line = line_for(&train, None);
    assert!(line.starts_with("Fail adapter_visibility"), "{line:?}");
    assert!(line.contains("r0"), "the refusal names the row: {line:?}");
}

#[test]
fn a_manifest_that_never_says_private_is_public_and_is_refused() {
    let train = manifest(None, vec![entry("r0", "squad", "cc-by-sa-4.0")]);
    let line = line_for(&train, None);
    assert!(line.starts_with("Fail adapter_visibility"), "{line:?}");
    assert!(line.contains("absent"), "the refusal says why: {line:?}");
}

#[test]
fn a_private_release_may_carry_by_sa_research_only_and_vani_agreed_rows() {
    let train = manifest(
        Some("private"),
        vec![
            entry("r0", "vitaminc", "cc-by-sa-3.0"),
            entry("r1", "mind2web", "cc-by-4.0-research-only"),
            entry("r2", "vani-agreed", "synthetic-by-rule"),
        ],
    );
    let line = line_for(&train, Some("private"));
    assert!(line.starts_with("Pass adapter_visibility"), "{line:?}");
}

#[test]
fn a_research_only_row_and_a_vani_agreed_row_each_refuse_a_public_release() {
    for (source, licence) in [
        ("mind2web", "CC BY 4.0 research only"),
        ("vani-agreed", "mit"),
        ("Vani-Agreed/seniority", "mit"),
    ] {
        let train = manifest(Some("public"), vec![entry("r0", source, licence)]);
        let line = line_for(&train, None);
        assert!(
            line.starts_with("Fail adapter_visibility"),
            "{source} {licence}: {line:?}"
        );
    }
}

#[test]
fn a_public_release_with_no_restricted_row_passes() {
    let train = manifest(
        Some("public"),
        vec![entry("r0", "s", "mit"), entry("r1", "t", "cc-by-4.0")],
    );
    let line = line_for(&train, None);
    assert!(line.starts_with("Pass adapter_visibility"), "{line:?}");
}

#[test]
fn a_release_manifest_that_says_public_overrides_a_private_train_manifest() {
    let train = manifest(
        Some("private"),
        vec![entry("r0", "vitaminc", "cc-by-sa-3.0")],
    );
    let line = line_for(&train, Some("public"));
    assert!(line.starts_with("Fail adapter_visibility"), "{line:?}");
}

#[test]
fn an_unrecognised_visibility_is_refused_not_guessed() {
    for bad in ["Private", "internal", ""] {
        let train = manifest(Some(bad), vec![entry("r0", "s", "mit")]);
        let line = line_for(&train, None);
        assert!(
            line.starts_with("Fail adapter_visibility"),
            "{bad:?}: {line:?}"
        );
    }
}

#[test]
fn a_by_sa_licence_only_the_histogram_counts_still_refuses_a_public_release() {
    let mut m: Value =
        serde_json::from_str(&manifest(Some("public"), vec![entry("r0", "s", "mit")])).unwrap();
    m["licence_histogram"] = json!({"mit": 1, "cc-by-sa-4.0": 3});
    let line = line_for(&m.to_string(), None);
    assert!(line.starts_with("Fail adapter_visibility"), "{line:?}");
}

#[test]
fn a_train_manifest_that_is_not_the_one_the_release_records_is_refused() {
    let d = tmp();
    let train = manifest(Some("private"), vec![entry("r0", "s", "mit")]);
    let rel = release(&d, Some(&train), Some(&"11".repeat(32)), None);
    let line = visibility_line(&rel, &d).1;
    assert!(line.starts_with("Fail adapter_visibility"), "{line:?}");
    assert!(
        line.contains("not the manifest these weights came from"),
        "{line:?}"
    );
}

#[test]
fn an_unreadable_train_manifest_is_not_run_never_a_pass() {
    let d = tmp();
    let rel = release(&d, None, None, None);
    let (_, line) = visibility_line(&rel, &d);
    assert!(line.starts_with("NotRun adapter_visibility"), "{line:?}");
}

#[test]
fn a_manifest_with_no_entries_or_an_unreadable_entry_is_refused() {
    for train in [
        json!({"adapter_visibility": "private", "entries": []}).to_string(),
        json!({"adapter_visibility": "private"}).to_string(),
        json!({"adapter_visibility": "private", "entries": [{"row_id": "r0"}]}).to_string(),
    ] {
        let line = line_for(&train, None);
        assert!(
            line.starts_with("Fail adapter_visibility"),
            "{train}: {line:?}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// qd-train-data: the mac_only tier

/// An examples.jsonl of one `vani-agreed` row and one synthetic row, and a target no row holds.
fn train_set(dir: &Path, source: &str) -> (PathBuf, PathBuf) {
    let rows = [
        json!({"id": "v0", "source_id": source, "family_id": "career.jd_seniority",
               "context": "a posting about a senior platform role", "options": ["senior", "mid"]}),
        json!({"id": "s0", "source_id": "lappi/synth-career", "family_id": "career.jd_seniority",
               "context": "a synthetic posting about an intern role", "options": ["senior", "mid"]}),
    ];
    let examples = dir.join("examples.jsonl");
    std::fs::write(
        &examples,
        rows.iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();
    let targets = dir.join("targets.jsonl");
    std::fs::write(
        &targets,
        json!({"id": "t0", "text": "lighthouse keepers counting migrating cranes over a frozen northern estuary at dawn"}).to_string() + "\n",
    )
    .unwrap();
    (examples, targets)
}

fn mac_only_line(extra: &[&str]) -> String {
    mac_only_line_for("vani-agreed", extra)
}

fn mac_only_line_for(source: &str, extra: &[&str]) -> String {
    let d = tmp();
    let (examples, targets) = train_set(&d, source);
    let out = Command::new(TRAIN_DATA_BIN)
        .arg("--train")
        .arg(&examples)
        .arg("--target")
        .arg(format!("t={}", targets.display()))
        .args(extra)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    stdout
        .lines()
        .find(|l| l.starts_with("tier mac_only"))
        .unwrap_or_else(|| panic!("no mac_only tier in: {stdout}"))
        .to_owned()
}

#[test]
fn vani_agreed_rows_in_a_cloud_run_are_a_hit() {
    let line = mac_only_line(&["--run-target", "cloud"]);
    assert!(line.starts_with("tier mac_only: FAILED hits=1"), "{line:?}");
    assert!(line.contains("v0"), "names the row: {line:?}");
}

#[test]
fn vani_agreed_rows_in_a_run_that_does_not_say_where_it_trains_are_a_hit() {
    let line = mac_only_line(&[]);
    assert!(line.starts_with("tier mac_only: FAILED hits=1"), "{line:?}");
}

#[test]
fn vani_agreed_rows_in_a_run_stated_to_be_on_the_mac_pass_this_tier() {
    let line = mac_only_line(&["--run-target", "mac"]);
    assert!(line.starts_with("tier mac_only: PASS hits=0"), "{line:?}");
}

#[test]
fn an_unknown_run_target_is_a_usage_error() {
    let d = tmp();
    let (examples, targets) = train_set(&d, "vani-agreed");
    let out = Command::new(TRAIN_DATA_BIN)
        .arg("--train")
        .arg(&examples)
        .arg("--target")
        .arg(format!("t={}", targets.display()))
        .args(["--run-target", "laptop"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn the_job_pools_single_reader_sources_are_fenced_to_the_mac_like_agreed_rows() {
    // qd-prep job-pool's arm c' and c'' rows each carry one real reading: Mac only (ruling 12).
    for source in [
        qd_prep::job_pool::SONNET_SINGLE_SOURCE,
        qd_prep::job_pool::D1_SINGLE_SOURCE,
    ] {
        let cloud = mac_only_line_for(source, &["--run-target", "cloud"]);
        assert!(
            cloud.starts_with("tier mac_only: FAILED hits=1"),
            "{source}: {cloud:?}"
        );
        let unstated = mac_only_line_for(source, &[]);
        assert!(
            unstated.starts_with("tier mac_only: FAILED hits=1"),
            "{source}: {unstated:?}"
        );
        let mac = mac_only_line_for(source, &["--run-target", "mac"]);
        assert!(
            mac.starts_with("tier mac_only: PASS hits=0"),
            "{source}: {mac:?}"
        );
        let train = manifest(Some("public"), vec![entry("r0", source, "mit")]);
        let line = line_for(&train, None);
        assert!(
            line.starts_with("Fail adapter_visibility"),
            "{source}: {line:?}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// qd-train-data: the cloud-train-rows exception

const EXC: &str = "EXC-2026-11-19-J5-COLAB-TRAIN-ROWS";
const POOL_PIN: &str = "4168c44e386ac3c4cd5c218d37193ecd9dc1c9866770a48868b0d525e31b0148";

fn export_manifest() -> Value {
    json!({
        "format": "qd-j5-colab-rows.v1",
        "exception": EXC,
        "registration": "campaign/job-model-j5-lora-quick-preregistered.json",
        "registration_sha256": "ab".repeat(32),
        "rows_scope": "train",
        "split": "train",
        "redacted": true,
        "run_target": format!("cloud-train-rows:{EXC}"),
        "pins": {"agreed_rows_sha256": POOL_PIN},
    })
}

const QUICK2: &str = "EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS";
const QUICK2_REL: &str = "campaign/job-model-lora-quick2-preregistered.json";

/// A quick2 train export's manifest: the J5 shape under the successor's exception and registration.
fn quick2_manifest() -> Value {
    let mut m = export_manifest();
    m["exception"] = json!(QUICK2);
    m["registration"] = json!(QUICK2_REL);
    m["run_target"] = json!(format!("cloud-train-rows:{QUICK2}"));
    m
}

fn quick2_target() -> String {
    format!("cloud-train-rows:{QUICK2}")
}

#[test]
fn the_quick2_exception_admits_exact_agreed_train_rows_under_its_own_registration() {
    // Owner ruling 2026-11-19 ("Yes, quick2 only"): the second bound exception.
    let d = door(
        &agreed_rows(),
        Some(&quick2_manifest()),
        Some(&quick2_target()),
        None,
    );
    assert!(
        d.tier.starts_with("tier mac_only: PASS hits=0"),
        "{:?}",
        (d.code, &d.tier)
    );
    assert!(d.tier.contains(QUICK2), "names the exception: {:?}", d.tier);
}

#[test]
fn the_door_refuses_a_cross_bound_registration_a_non_train_scope_and_an_unpinned_registration() {
    let mut cross = quick2_manifest();
    cross["registration"] = json!("campaign/job-model-j5-lora-quick-preregistered.json");
    let d = door(&agreed_rows(), Some(&cross), Some(&quick2_target()), None);
    refused(&d, "quick2 id with J5's registration");
    assert!(d.tier.contains("registration"), "{:?}", d.tier);
    let mut j5_cross = export_manifest();
    j5_cross["registration"] = json!(QUICK2_REL);
    let d = door(
        &agreed_rows(),
        Some(&j5_cross),
        Some(&exception_target()),
        None,
    );
    refused(&d, "J5 id with quick2's registration");
    assert!(
        !d.tier.contains("stopped"),
        "the binding refusal comes before the stop: {:?}",
        d.tier
    );
    let mut synth = quick2_manifest();
    synth["rows_scope"] = json!("synthetic-only");
    refused(
        &door(&agreed_rows(), Some(&synth), Some(&quick2_target()), None),
        "synthetic scope",
    );
    for bad in [json!("short"), Value::Null] {
        let mut m = quick2_manifest();
        m["registration_sha256"] = bad;
        refused(
            &door(&agreed_rows(), Some(&m), Some(&quick2_target()), None),
            "registration_sha256",
        );
    }
    let mut fam = agreed_rows();
    fam.push(pool_row("k0", "vani-agreed", "career.kb_match"));
    refused(
        &door(&fam, Some(&quick2_manifest()), Some(&quick2_target()), None),
        "kb_match under quick2",
    );
}

const FORGE: &str = "EXC-2026-12-04-LAPPI-D-R1-FORGE-TRAIN-ROWS";
const FORGE_REL: &str = "campaign/lappi-d-r1-preregistered.draft.json";
const J5_REL: &str = "campaign/job-model-j5-lora-quick-preregistered.json";

/// A train-scope manifest under the Lappi-D r1 forge exception that would pass every other check
/// of the door: format, registration, sha, scope, split, run_target, redacted and the pool pin.
fn forge_manifest() -> Value {
    let mut m = export_manifest();
    m["exception"] = json!(FORGE);
    m["registration"] = json!(FORGE_REL);
    m["run_target"] = json!(format!("cloud-train-rows:{FORGE}"));
    m
}

fn forge_target() -> String {
    format!("cloud-train-rows:{FORGE}")
}

/// The refusal names the reason (named, not in force), the registration and what puts it in force.
fn not_in_force(d: &Door, why: &str) {
    refused(d, why);
    assert!(
        d.tier.contains("named, not in force"),
        "{why}: {:?}",
        d.tier
    );
    assert!(
        d.tier.contains(FORGE),
        "{why}: names the exception: {:?}",
        d.tier
    );
}

#[test]
fn the_forge_exception_is_named_not_in_force_and_refuses_a_well_formed_train_manifest() {
    // Fable's ruling of 2026-12-04, D5: redacted train rows on forge need the owner's explicit
    // line; until then the door entry is written "named, not in force".
    let d = door(
        &agreed_rows(),
        Some(&forge_manifest()),
        Some(&forge_target()),
        None,
    );
    not_in_force(&d, "forge, well-formed manifest");
    assert!(
        d.tier.contains(FORGE_REL),
        "names the registration: {:?}",
        d.tier
    );
    assert!(
        d.tier.contains("owner's explicit line"),
        "names what puts it in force: {:?}",
        d.tier
    );
}

#[test]
fn the_forge_entry_is_compiled_apart_from_the_bound_table() {
    use qd_preflight::pool_policy::{BOUND_EXCEPTIONS, NAMED_NOT_IN_FORCE};
    let named: Vec<(&str, &str)> = NAMED_NOT_IN_FORCE
        .iter()
        .map(|(id, rel, _)| (*id, *rel))
        .collect();
    assert_eq!(named, [(FORGE, FORGE_REL)]);
    assert!(
        !BOUND_EXCEPTIONS.iter().any(|(id, _)| *id == FORGE),
        "a named, not-in-force exception is never a bound one"
    );
}

#[test]
fn the_forge_exception_refuses_cross_bindings_both_ways() {
    // The forge id with another arm's registration: still named, not in force.
    for rel in [J5_REL, QUICK2_REL] {
        let mut m = forge_manifest();
        m["registration"] = json!(rel);
        not_in_force(
            &door(&agreed_rows(), Some(&m), Some(&forge_target()), None),
            rel,
        );
    }
    // Another arm's id with the forge registration: refused on the registration binding.
    let mut m = quick2_manifest();
    m["registration"] = json!(FORGE_REL);
    let d = door(&agreed_rows(), Some(&m), Some(&quick2_target()), None);
    refused(&d, "a bound id with the forge registration");
    assert!(d.tier.contains("registration"), "{:?}", d.tier);
    // The forge id on the flag with a bound arm's manifest, and the reverse: two stated targets.
    refused(
        &door(
            &agreed_rows(),
            Some(&quick2_manifest()),
            Some(&forge_target()),
            None,
        ),
        "flag forge, manifest quick2",
    );
    refused(
        &door(
            &agreed_rows(),
            Some(&forge_manifest()),
            Some(&quick2_target()),
            None,
        ),
        "flag quick2, manifest forge",
    );
}

#[test]
fn check_cloud_train_rows_refuses_the_forge_id_whatever_the_stopped_list() {
    use qd_preflight::pool_policy::check_cloud_train_rows;
    let rows = [
        vani("v0", "career.jd_seniority"),
        vani("v1", "career.jd_role_fit"),
    ];
    let m = forge_manifest();
    for stopped in [&[][..], qd_preflight::pool_policy::STOPPED_EXCEPTIONS] {
        let e = check_cloud_train_rows(FORGE, &rows, Some(&m), POOL_PIN, stopped)
            .expect_err("a named, not-in-force exception admits nothing");
        assert!(e.contains("named, not in force"), "{e:?}");
        assert!(e.contains("never leave the Mac"), "{e:?}");
    }
}

#[test]
fn forge_is_not_a_run_target_of_its_own() {
    // No forge variant exists: a bare "forge" target is a usage error, never a door.
    for target in [
        "forge",
        "forge-train-rows:EXC-2026-12-04-LAPPI-D-R1-FORGE-TRAIN-ROWS",
    ] {
        let d = door(&agreed_rows(), Some(&forge_manifest()), Some(target), None);
        assert_eq!(d.code, Some(2), "{target:?}: {:?}", d.tier);
    }
}

#[test]
fn the_draft_registration_names_the_forge_exception_as_not_in_force() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(FORGE_REL);
    let reg: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(reg["format"], "lappi-job-preregistration.v1");
    assert_eq!(reg["exception"], FORGE);
    let status = reg["exception_status"].as_str().unwrap();
    assert!(status.starts_with("named, not in force"), "{status:?}");
    assert!(
        reg["status"].as_str().unwrap().starts_with("DRAFT"),
        "{:?}",
        reg["status"]
    );
    let keys: Vec<&String> = reg.as_object().unwrap().keys().collect();
    assert!(
        !keys
            .iter()
            .any(|k| k.starts_with("amendment_") && k.contains("in_force")),
        "no in-force amendment in a draft: {keys:?}"
    );
}

fn pool_row(id: &str, source: &str, family: &str) -> Value {
    json!({"id": id, "source_id": source, "family_id": family,
           "context": "a posting about a senior platform role", "options": ["senior", "mid"]})
}

/// What one exception run printed.
struct Door {
    code: Option<i32>,
    tier: String,
}

/// `qd-train-data` over `rows` (examples.jsonl, under `subdir` when given) with `--run-target
/// target` and, when given, `manifest` as `--manifest`.
fn door(
    rows: &[Value],
    manifest: Option<&Value>,
    target: Option<&str>,
    subdir: Option<&str>,
) -> Door {
    let mut d = tmp();
    if let Some(s) = subdir {
        d = d.join(s);
        std::fs::create_dir_all(&d).unwrap();
    }
    let examples = d.join("examples.jsonl");
    std::fs::write(
        &examples,
        rows.iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();
    let targets = d.join("targets.jsonl");
    std::fs::write(
        &targets,
        json!({"id": "t0", "text": "lighthouse keepers counting migrating cranes over a frozen northern estuary at dawn"}).to_string() + "\n",
    )
    .unwrap();
    let mut cmd = Command::new(TRAIN_DATA_BIN);
    cmd.arg("--train")
        .arg(&examples)
        .arg("--target")
        .arg(format!("t={}", targets.display()));
    if let Some(m) = manifest {
        let path = d.join("manifest.json");
        std::fs::write(&path, m.to_string()).unwrap();
        cmd.arg("--manifest").arg(path);
    }
    if let Some(t) = target {
        cmd.args(["--run-target", t]);
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let tier = stdout
        .lines()
        .find(|l| l.starts_with("tier mac_only"))
        .unwrap_or("")
        .to_owned();
    Door {
        code: out.status.code(),
        tier,
    }
}

fn exception_target() -> String {
    format!("cloud-train-rows:{EXC}")
}

fn agreed_rows() -> Vec<Value> {
    vec![
        pool_row("v0", "vani-agreed", "career.jd_seniority"),
        pool_row("v1", "vani-agreed", "career.jd_role_fit"),
        pool_row("s0", "lappi/synth-career", "career.jd_seniority"),
    ]
}

fn refused(d: &Door, why: &str) {
    assert!(
        d.tier.starts_with("tier mac_only: FAILED hits="),
        "{why}: {d:?}",
        d = (d.code, &d.tier)
    );
    assert_ne!(d.code, Some(0), "{why}: exit code");
}

#[test]
fn the_stopped_j5_exception_refuses_even_exact_agreed_train_rows() {
    // The J5 arm stopped at its smoke step 2; the owner ruled the door refuses its exception
    // (AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-after-attribution.md, "Refuse it").
    let m = export_manifest();
    let d = door(&agreed_rows(), Some(&m), Some(&exception_target()), None);
    refused(&d, "stopped exception");
    assert!(d.tier.contains("stopped"), "names the stop: {:?}", d.tier);
}

fn vani(id: &str, family: &str) -> qd_preflight::pool_policy::VaniRow {
    qd_preflight::pool_policy::VaniRow {
        id: id.into(),
        exact_source: true,
        family_id: family.into(),
    }
}

#[test]
fn the_door_admits_exact_agreed_train_rows_only_when_the_exception_is_not_stopped() {
    use qd_preflight::pool_policy::{STOPPED_EXCEPTIONS, check_cloud_train_rows};
    let rows = [
        vani("v0", "career.jd_seniority"),
        vani("v1", "career.jd_role_fit"),
    ];
    let m = export_manifest();
    let ok = check_cloud_train_rows(EXC, &rows, Some(&m), POOL_PIN, &[]).expect("admitted");
    assert!(ok.contains(EXC), "names the exception: {ok:?}");
    let e = check_cloud_train_rows(EXC, &rows, Some(&m), POOL_PIN, STOPPED_EXCEPTIONS)
        .expect_err("a stopped exception admits nothing");
    assert!(e.contains("stopped"), "{e:?}");
    assert!(
        STOPPED_EXCEPTIONS.iter().any(|(id, _)| *id == EXC),
        "the J5 exception is compiled as stopped"
    );
    // Another reason to refuse is still named first: the stop is checked last.
    let mut bad = export_manifest();
    bad["redacted"] = json!(false);
    let e =
        check_cloud_train_rows(EXC, &rows, Some(&bad), POOL_PIN, STOPPED_EXCEPTIONS).unwrap_err();
    assert!(e.contains("redacted"), "{e:?}");
}

#[test]
fn an_exception_id_that_is_not_the_bound_one_is_refused() {
    // The flag and the manifest agree with each other, and both are wrong.
    let other = "EXC-2026-11-19-SOMETHING-ELSE";
    let mut m = export_manifest();
    m["exception"] = json!(other);
    m["run_target"] = json!(format!("cloud-train-rows:{other}"));
    let d = door(
        &agreed_rows(),
        Some(&m),
        Some(&format!("cloud-train-rows:{other}")),
        None,
    );
    refused(&d, "wrong id everywhere");
    // The flag is right and the manifest names another exception.
    let mut m = export_manifest();
    m["exception"] = json!(other);
    refused(
        &door(&agreed_rows(), Some(&m), Some(&exception_target()), None),
        "manifest exception",
    );
    // The flag is wrong and the manifest is right.
    let d = door(
        &agreed_rows(),
        Some(&export_manifest()),
        Some(&format!("cloud-train-rows:{other}")),
        None,
    );
    refused(&d, "flag id differs from the manifest's run_target");
}

#[test]
fn an_exception_with_no_id_is_a_usage_error() {
    for target in [
        "cloud-train-rows:",
        "cloud-train-rows",
        "cloud-train-rows: ",
    ] {
        let d = door(&agreed_rows(), Some(&export_manifest()), Some(target), None);
        assert_eq!(d.code, Some(2), "{target:?}");
    }
}

#[test]
fn single_reader_sub_sources_are_refused_under_the_exception() {
    for source in [
        "vani-agreed/sonnet-single",
        "vani-agreed/d1-single",
        "Vani-Agreed",
        "vani-agreed ",
    ] {
        let mut rows = agreed_rows();
        rows.push(pool_row("x0", source, "career.jd_seniority"));
        let d = door(
            &rows,
            Some(&export_manifest()),
            Some(&exception_target()),
            None,
        );
        refused(&d, source);
        assert!(d.tier.contains("x0"), "names the row: {:?}", d.tier);
    }
}

#[test]
fn a_manifest_that_is_not_train_redacted_in_format_and_pinned_is_refused() {
    type ManifestMutation = (&'static str, fn(&mut Value));
    let cases: [ManifestMutation; 8] = [
        ("val split", |m| m["split"] = json!("val")),
        ("no split", |m| {
            m.as_object_mut().unwrap().remove("split");
        }),
        ("redacted missing", |m| {
            m.as_object_mut().unwrap().remove("redacted");
        }),
        ("redacted false", |m| m["redacted"] = json!(false)),
        ("redacted a string", |m| m["redacted"] = json!("true")),
        ("another format", |m| {
            m["format"] = json!("qd-j5-colab-rows.v2")
        }),
        ("another pool pin", |m| {
            m["pins"]["agreed_rows_sha256"] = json!("00".repeat(32))
        }),
        ("no pool pin", |m| {
            m["pins"]
                .as_object_mut()
                .unwrap()
                .remove("agreed_rows_sha256");
        }),
    ];
    for (name, mutate) in cases {
        let mut m = export_manifest();
        mutate(&mut m);
        refused(
            &door(&agreed_rows(), Some(&m), Some(&exception_target()), None),
            name,
        );
    }
}

#[test]
fn a_manifest_that_does_not_state_the_exception_target_is_refused() {
    let mut m = export_manifest();
    m.as_object_mut().unwrap().remove("run_target");
    refused(
        &door(&agreed_rows(), Some(&m), Some(&exception_target()), None),
        "no run_target",
    );
    let mut m = export_manifest();
    m["run_target"] = json!("mac");
    refused(
        &door(&agreed_rows(), Some(&m), Some(&exception_target()), None),
        "run_target mac",
    );
}

#[test]
fn a_missing_manifest_is_refused_under_the_exception() {
    refused(
        &door(&agreed_rows(), None, Some(&exception_target()), None),
        "no --manifest",
    );
}

#[test]
fn plain_cloud_and_an_unstated_target_still_refuse_with_the_manifest_in_hand() {
    let m = export_manifest();
    refused(
        &door(&agreed_rows(), Some(&m), Some("cloud"), None),
        "plain cloud",
    );
    refused(&door(&agreed_rows(), Some(&m), None, None), "unstated");
    // A cloud manifest under the exception flag is still a cloud run.
    let mut c = export_manifest();
    c["run_target"] = json!("cloud");
    refused(
        &door(&agreed_rows(), Some(&c), Some(&exception_target()), None),
        "manifest says cloud",
    );
}

#[test]
fn a_family_outside_the_four_is_refused_under_the_exception() {
    for family in [
        "career.kb_match",
        "career.jd_triage",
        "knowledge.multiple_choice",
    ] {
        let mut rows = agreed_rows();
        rows.push(pool_row("k0", "vani-agreed", family));
        let d = door(
            &rows,
            Some(&export_manifest()),
            Some(&exception_target()),
            None,
        );
        refused(&d, family);
    }
}

#[test]
fn an_input_path_with_a_heldout_segment_is_refused_under_the_exception() {
    let m = export_manifest();
    let d = door(
        &agreed_rows(),
        Some(&m),
        Some(&exception_target()),
        Some("heldout"),
    );
    refused(&d, "heldout directory");
    assert!(
        !d.tier.contains("stopped"),
        "the held-out refusal is its own, not the stop: {:?}",
        d.tier
    );
    // The same rows and manifest, in a directory that is not held-out, reach the door, which
    // refuses them only because the J5 exception is stopped (owner ruling 2026-11-19, "Refuse it").
    let ok = door(
        &agreed_rows(),
        Some(&m),
        Some(&exception_target()),
        Some("train"),
    );
    refused(&ok, "stopped exception");
    assert!(ok.tier.contains("stopped"), "{:?}", (ok.code, &ok.tier));
}

#[test]
fn v2_five_slot_contract_admits_domain_fit_and_refuses_a_sixth_family() {
    use qd_preflight::pool_policy::check_vani_families_for_contract;
    use qd_runtime::slot_contract::contract_by_id;

    let v2 = contract_by_id("v2-5slot").expect("v2-5slot contract");
    let v1 = contract_by_id("v1-4slot").expect("v1-4slot contract");

    let five_slot_rows = vec![
        vani("r0", "career.jd_role_fit"),
        vani("r1", "career.jd_sponsorship"),
        vani("r2", "career.jd_work_mode"),
        vani("r3", "career.jd_seniority"),
        vani("r4", "career.jd_domain_fit"),
    ];
    check_vani_families_for_contract(v2, &five_slot_rows)
        .expect("v2-5slot admits career.jd_domain_fit");

    let err_v1 = check_vani_families_for_contract(v1, &five_slot_rows).unwrap_err();
    assert!(
        err_v1.contains("r4") && err_v1.contains("v1-4slot"),
        "v1-4slot must refuse career.jd_domain_fit: {err_v1}"
    );

    let mut six_slot_rows = five_slot_rows;
    six_slot_rows.push(vani("r5", "career.jd_extra_sixth"));
    let err_sixth = check_vani_families_for_contract(v2, &six_slot_rows).unwrap_err();
    assert!(
        err_sixth.contains("r5") && err_sixth.contains("v2-5slot"),
        "v2-5slot must refuse an unknown 6th family: {err_sixth}"
    );
}

#[test]
fn v1_bound_exceptions_refuse_domain_fit_and_v2_slot_contract_manifests() {
    use qd_preflight::pool_policy::check_cloud_train_rows;

    let base_rows = vec![
        vani("v0", "career.jd_role_fit"),
        vani("v1", "career.jd_seniority"),
    ];

    // A v1 exception refuses career.jd_domain_fit rows even when the exception is not stopped.
    let mut rows = base_rows.clone();
    rows.push(vani("r4", "career.jd_domain_fit"));
    let err_row =
        check_cloud_train_rows(EXC, &rows, Some(&export_manifest()), POOL_PIN, &[]).unwrap_err();
    assert!(
        err_row.contains("r4") && err_row.contains("v1-4slot"),
        "v1 exception must refuse domain_fit row: {err_row}"
    );

    // A v1 exception refuses a manifest declaring slot_contract: "v2-5slot".
    let mut v2_manifest = export_manifest();
    v2_manifest["slot_contract"] = json!("v2-5slot");
    let err_manifest =
        check_cloud_train_rows(EXC, &base_rows, Some(&v2_manifest), POOL_PIN, &[]).unwrap_err();
    assert!(
        err_manifest.contains("v2-5slot") && err_manifest.contains("v1-4slot"),
        "v1 exception must refuse v2-5slot manifest: {err_manifest}"
    );
}
