//! Integration tests for the centralized JSON training policy contract
//! (`docs/training-policy.json`), `qd-policy-check`, `qd-train-data --profile`,
//! and `qd-release-check check --profile`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use qd_preflight::pool_policy::{DEFAULT_POLICY_REL_PATH, POLICY_SCHEMA_VERSION, PolicyContract};
use serde_json::{Value, json};
use sha2::Digest;

const POLICY_BIN: &str = env!("CARGO_BIN_EXE_qd-policy-check");
const TRAIN_DATA_BIN: &str = env!("CARGO_BIN_EXE_qd-train-data");
const RELEASE_BIN: &str = env!("CARGO_BIN_EXE_qd-release-check");

static N: AtomicU64 = AtomicU64::new(0);

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn default_policy_path() -> PathBuf {
    repo_root().join(DEFAULT_POLICY_REL_PATH)
}

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "qd-policy-test-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn sha256_hex(bytes: &[u8]) -> String {
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn entry(id: &str, source: &str, licence: &str) -> Value {
    json!({"row_id": id, "source_id": source, "licence_id": licence})
}

fn make_manifest(
    visibility: Option<&str>,
    profile: Option<&str>,
    policy_sha: Option<&str>,
    entries: Vec<Value>,
) -> String {
    let mut m = json!({"entries": entries});
    if let Some(v) = visibility {
        m["adapter_visibility"] = json!(v);
    }
    if let Some(p) = profile {
        m["training_profile"] = json!(p);
    }
    if let Some(s) = policy_sha {
        m["training_policy_sha256"] = json!(s);
    }
    m.to_string()
}

fn write_release_fixture(
    dir: &Path,
    train_bytes: &str,
    release_visibility: Option<&str>,
) -> PathBuf {
    let rel = dir.join("rel");
    std::fs::create_dir_all(&rel).unwrap();
    let train_path = rel.join("train-manifest.json");
    std::fs::write(&train_path, train_bytes).unwrap();
    let train_sha = sha256_hex(train_bytes.as_bytes());
    let mut m = json!({
        "format": "qd-release.v2",
        "trained_families": ["fam.b"],
        "excluded_families": [],
        "trained_slot_shapes": {"fam.b": [["choice:4"]]},
        "expected_identity": {"weight_hash": "w", "calibration_hash": "c"},
        "train_manifest": {
            "path": train_path.display().to_string(),
            "sha256": train_sha,
            "ledger_binding": {"verified": true, "train_manifest_sha256": "ab".repeat(32)}
        },
    });
    if let Some(v) = release_visibility {
        m["adapter_visibility"] = json!(v);
    }
    std::fs::write(rel.join("release_manifest.json"), m.to_string()).unwrap();
    rel
}

fn release_profile_line(
    rel: &Path,
    dir: &Path,
    profile: Option<&str>,
    policy: Option<&Path>,
) -> (Option<i32>, String) {
    let results = dir.join("results.jsonl");
    std::fs::write(
        &results,
        json!({"kind": "header", "format": "qd-replay.v1", "weight_hash": "w", "calibration_hash": "c"})
            .to_string()
            + "\n",
    )
    .unwrap();
    let mut cmd = Command::new(RELEASE_BIN);
    cmd.args(["check", "--release"])
        .arg(rel)
        .arg("--results")
        .arg(&results)
        .args(["--min-answered", "1", "--repo"])
        .arg(repo_root());
    if let Some(p) = profile {
        cmd.args(["--profile", p]);
    }
    if let Some(pol) = policy {
        cmd.arg("--policy").arg(pol);
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let line = stdout
        .lines()
        .find(|l| l.contains("training_profile"))
        .unwrap_or("")
        .to_owned();
    (out.status.code(), line)
}

fn run_train_data_with_manifest(
    dir: &Path,
    manifest_bytes: &str,
    profile: Option<&str>,
    policy: Option<&Path>,
) -> (Option<i32>, String) {
    let manifest_path = dir.join("train-manifest.json");
    std::fs::write(&manifest_path, manifest_bytes).unwrap();
    let examples_path = dir.join("examples.jsonl");
    std::fs::write(
        &examples_path,
        "{\"id\":\"r1\",\"source_id\":\"bigcode/commitpackft\",\"family_id\":\"code.language_id\",\"context\":\"hello world distinct training prompt\",\"options\":[\"yes\",\"no\"]}\n",
    )
    .unwrap();
    let target_path = dir.join("target.jsonl");
    std::fs::write(
        &target_path,
        "{\"id\":\"t1\",\"text\":\"completely unrelated benchmark text with plenty of distinct words here\"}\n",
    )
    .unwrap();

    let mut cmd = Command::new(TRAIN_DATA_BIN);
    cmd.arg("--train")
        .arg(&examples_path)
        .arg("--target")
        .arg(format!("bench={}", target_path.display()))
        .arg("--manifest")
        .arg(&manifest_path)
        .args(["--run-target", "mac"]);
    if let Some(p) = profile {
        cmd.args(["--profile", p]);
    }
    if let Some(pol) = policy {
        cmd.arg("--policy").arg(pol);
    }
    let out = cmd.output().unwrap();
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), combined)
}

fn run_policy_check_stdin(
    policy: &Path,
    profile: &str,
    manifest_bytes: &str,
    visibility: Option<&str>,
) -> (Option<i32>, Value) {
    let mut cmd = Command::new(POLICY_BIN);
    cmd.arg("--policy")
        .arg(policy)
        .args(["--profile", profile, "--manifest", "-"]);
    if let Some(vis) = visibility {
        cmd.args(["--visibility", vis]);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    if let Some(mut stdin) = child.stdin.take() {
        // `qd-policy-check` validates `--visibility` and loads `--policy` before
        // reading stdin, so it may exit (closing the pipe) before `write_all`
        // runs on early-exit paths such as a malformed policy file.
        match stdin.write_all(manifest_bytes.as_bytes()) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
            Err(e) => panic!("failed to write manifest to qd-policy-check stdin: {e}"),
        }
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!(
            "qd-policy-check did not emit valid JSON: {e}\nstdout={stdout}\nstderr={}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    (out.status.code(), parsed)
}

#[test]
fn checked_in_policy_loads_and_validates_schema() {
    let contract = PolicyContract::load(&default_policy_path()).expect("policy contract loads");
    assert_eq!(contract.schema_version, POLICY_SCHEMA_VERSION);
    assert_eq!(contract.sha256.len(), 64);
    assert!(contract.profiles.contains_key("pr-audit-public"));
    assert!(contract.profiles.contains_key("private-code-synth"));
    assert!(contract.profiles.contains_key("general-private"));
    assert!(contract.sources.contains_key("bigcode/commitpackft"));
    assert!(contract.sources.contains_key("nvidia/HelpSteer2"));
    assert!(contract.sources.contains_key("cais/mmlu"));
    assert!(contract.sources.contains_key("lappi/synth-career"));
    assert!(contract.sources.contains_key("lappi/synth-tools"));
    assert!(contract.sources.contains_key("Team-ACE/ToolACE"));
    assert!(contract.sources.contains_key("vani-agreed"));
}

#[test]
fn malformed_and_invalid_schema_policies_fail_closed() {
    // Malformed JSON
    assert!(PolicyContract::from_bytes(b"{not json").is_err());

    // Wrong schema_version
    let bad_version = json!({
        "schema_version": 99,
        "sources": {"bigcode/commitpackft": {"domain": "code_audit", "provenance": "human"}},
        "profiles": {
            "p": {
                "visibility": "public",
                "allowed_domains": ["code_audit"],
                "allowed_provenances": ["human"],
                "visibility_restricted_licences": []
            }
        }
    });
    assert!(PolicyContract::from_bytes(bad_version.to_string().as_bytes()).is_err());

    // Unknown top-level field rejected (deny_unknown_fields)
    let unknown_field = json!({
        "schema_version": 1,
        "extra_field": true,
        "sources": {"bigcode/commitpackft": {"domain": "code_audit", "provenance": "human"}},
        "profiles": {
            "p": {
                "visibility": "public",
                "allowed_domains": ["code_audit"],
                "allowed_provenances": ["human"],
                "visibility_restricted_licences": []
            }
        }
    });
    assert!(PolicyContract::from_bytes(unknown_field.to_string().as_bytes()).is_err());

    // Unknown domain rejected
    let bad_domain = json!({
        "schema_version": 1,
        "sources": {"bigcode/commitpackft": {"domain": "mystery_domain", "provenance": "human"}},
        "profiles": {
            "p": {
                "visibility": "public",
                "allowed_domains": ["code_audit"],
                "allowed_provenances": ["human"],
                "visibility_restricted_licences": []
            }
        }
    });
    assert!(PolicyContract::from_bytes(bad_domain.to_string().as_bytes()).is_err());

    // Unknown provenance rejected
    let bad_prov = json!({
        "schema_version": 1,
        "sources": {"bigcode/commitpackft": {"domain": "code_audit", "provenance": "alien"}},
        "profiles": {
            "p": {
                "visibility": "public",
                "allowed_domains": ["code_audit"],
                "allowed_provenances": ["human"],
                "visibility_restricted_licences": []
            }
        }
    });
    assert!(PolicyContract::from_bytes(bad_prov.to_string().as_bytes()).is_err());
}

#[test]
fn pr_audit_public_accepts_clean_code_audit_manifest() {
    let dir = tmp();
    let policy = default_policy_path();
    let contract = PolicyContract::load(&policy).unwrap();
    let m = make_manifest(
        Some("public"),
        Some("pr-audit-public"),
        Some(&contract.sha256),
        vec![
            entry("r1", "bigcode/commitpackft", "mit"),
            entry("r2", "qd-mutate/commitpackft", "apache-2.0"),
        ],
    );

    // 1. qd-policy-check via stdin
    let (code, body) = run_policy_check_stdin(&policy, "pr-audit-public", &m, Some("public"));
    assert_eq!(code, Some(0), "qd-policy-check should pass: {body}");
    assert_eq!(body["passed"], json!(true));
    assert_eq!(body["policy_sha256"], json!(contract.sha256));

    // 2. qd-train-data --profile pr-audit-public
    let (td_code, td_out) =
        run_train_data_with_manifest(&dir, &m, Some("pr-audit-public"), Some(&policy));
    assert_eq!(td_code, Some(0), "qd-train-data should pass:\n{td_out}");
    assert!(
        td_out.contains("training_profile"),
        "expected training_profile tier in output:\n{td_out}"
    );

    // 3. qd-release-check check --profile pr-audit-public
    let rel = write_release_fixture(&dir, &m, Some("public"));
    let (_rc_code, line) = release_profile_line(&rel, &dir, Some("pr-audit-public"), Some(&policy));
    assert!(
        line.starts_with("Pass "),
        "expected training_profile Pass in release-check, got: {line:?}"
    );
}

#[test]
fn pr_audit_public_rejects_disallowed_sources_and_licences() {
    let policy = default_policy_path();
    let contract = PolicyContract::load(&policy).unwrap();

    let bad_cases = [
        ("helpsteer2", entry("r1", "nvidia/HelpSteer2", "cc-by-4.0")),
        ("mmlu", entry("r1", "cais/mmlu", "mit")),
        (
            "lappi_synth",
            entry("r1", "lappi/synth-career", "synthetic-by-rule"),
        ),
        ("toolace", entry("r1", "Team-ACE/ToolACE", "apache-2.0")),
        ("cc_by_4", entry("r1", "bigcode/commitpackft", "cc-by-4.0")),
        (
            "cc_by_sa_3",
            entry("r1", "bigcode/commitpackft", "cc-by-sa-3.0"),
        ),
        (
            "cc_by_sa_4",
            entry("r1", "bigcode/commitpackft", "cc-by-sa-4.0"),
        ),
        (
            "synthetic_by_rule",
            entry("r1", "qd-mutate/commitpackft", "synthetic-by-rule"),
        ),
        (
            "unregistered_source",
            entry("r1", "unregistered/mystery-corpus", "mit"),
        ),
    ];

    for (label, row) in bad_cases {
        let dir = tmp();
        let m = make_manifest(
            Some("public"),
            Some("pr-audit-public"),
            Some(&contract.sha256),
            vec![row],
        );

        let (p_code, p_body) =
            run_policy_check_stdin(&policy, "pr-audit-public", &m, Some("public"));
        assert_eq!(
            p_code,
            Some(1),
            "{label}: qd-policy-check must reject: {p_body}"
        );
        assert_eq!(p_body["passed"], json!(false), "{label}: {p_body}");

        let (td_code, td_out) =
            run_train_data_with_manifest(&dir, &m, Some("pr-audit-public"), Some(&policy));
        assert_ne!(
            td_code,
            Some(0),
            "{label}: qd-train-data must reject:\n{td_out}"
        );

        let rel = write_release_fixture(&dir, &m, Some("public"));
        let (rc_code, line) =
            release_profile_line(&rel, &dir, Some("pr-audit-public"), Some(&policy));
        assert_ne!(rc_code, Some(0), "{label}: qd-release-check must fail");
        assert!(
            line.starts_with("Fail "),
            "{label}: expected training_profile Fail, got: {line:?}"
        );
    }
}

#[test]
fn missing_empty_unknown_and_conflicting_profiles_fail_closed() {
    let dir = tmp();
    let policy = default_policy_path();
    let contract = PolicyContract::load(&policy).unwrap();
    let clean_entries = vec![entry("r1", "bigcode/commitpackft", "mit")];

    // Unknown profile on CLI
    let m_clean = make_manifest(Some("public"), None, None, clean_entries.clone());
    let (code, body) = run_policy_check_stdin(&policy, "no-such-profile", &m_clean, Some("public"));
    assert_eq!(code, Some(1), "unknown profile must fail: {body}");

    let (td_code, _) =
        run_train_data_with_manifest(&dir, &m_clean, Some("no-such-profile"), Some(&policy));
    assert_ne!(
        td_code,
        Some(0),
        "qd-train-data must reject unknown profile"
    );

    // Empty profile string in manifest
    let m_empty = make_manifest(Some("public"), Some("   "), None, clean_entries.clone());
    let rel_empty = write_release_fixture(&dir.join("empty"), &m_empty, Some("public"));
    let (_, line_empty) = release_profile_line(&rel_empty, &dir.join("empty"), None, Some(&policy));
    assert!(
        line_empty.starts_with("Fail "),
        "empty manifest profile must fail closed, got: {line_empty:?}"
    );

    // Conflicting CLI vs manifest profile
    let m_conflict = make_manifest(
        Some("public"),
        Some("general-private"),
        Some(&contract.sha256),
        clean_entries,
    );
    let rel_conflict = write_release_fixture(&dir.join("conflict"), &m_conflict, Some("public"));
    let (_, line_conflict) = release_profile_line(
        &rel_conflict,
        &dir.join("conflict"),
        Some("pr-audit-public"),
        Some(&policy),
    );
    assert!(
        line_conflict.starts_with("Fail "),
        "conflicting CLI vs manifest profile must fail closed, got: {line_conflict:?}"
    );
}

#[test]
fn policy_sha256_mismatch_fails_closed_in_train_data_and_release_check() {
    let dir = tmp();
    let policy = default_policy_path();
    let bogus_sha = "0".repeat(64);
    let m = make_manifest(
        Some("public"),
        Some("pr-audit-public"),
        Some(&bogus_sha),
        vec![entry("r1", "bigcode/commitpackft", "mit")],
    );

    let (td_code, td_out) =
        run_train_data_with_manifest(&dir, &m, Some("pr-audit-public"), Some(&policy));
    assert_ne!(
        td_code,
        Some(0),
        "qd-train-data must reject policy sha mismatch:\n{td_out}"
    );

    let rel = write_release_fixture(&dir, &m, Some("public"));
    let (_, line) = release_profile_line(&rel, &dir, Some("pr-audit-public"), Some(&policy));
    assert!(
        line.starts_with("Fail "),
        "qd-release-check must reject policy sha mismatch, got: {line:?}"
    );
}

#[test]
fn qd_policy_check_returns_not_run_on_malformed_policy_file() {
    let dir = tmp();
    let bad_policy = dir.join("bad-policy.json");
    std::fs::write(&bad_policy, "{not valid json").unwrap();
    let m = make_manifest(
        Some("public"),
        Some("pr-audit-public"),
        None,
        vec![entry("r1", "bigcode/commitpackft", "mit")],
    );
    let (code, body) = run_policy_check_stdin(&bad_policy, "pr-audit-public", &m, Some("public"));
    assert_eq!(
        code,
        Some(3),
        "malformed policy must exit 3 (not_run): {body}"
    );
    assert_eq!(body["status"], json!("not_run"));
}

#[test]
fn security_domain_remaps_prompt_injection_sources_and_security_triage_profile_enforces_domain() {
    let contract = PolicyContract::load(&default_policy_path()).unwrap();
    for source in [
        "microsoft/llmail-inject-challenge",
        "deepset/prompt-injections",
        "Lakera/gandalf_ignore_instructions",
    ] {
        let cls = contract
            .sources
            .get(source)
            .unwrap_or_else(|| panic!("missing source {source}"));
        assert_eq!(
            cls.domain, "security",
            "{source} must be classified in the security domain, not intent_routing"
        );
    }

    assert!(
        contract.profiles.contains_key("security-triage"),
        "docs/training-policy.json must define the security-triage profile"
    );

    let ok_manifest: Value = serde_json::from_str(&make_manifest(
        Some("private"),
        Some("security-triage"),
        Some(&contract.sha256),
        vec![
            entry("r1", "deepset/prompt-injections", "apache-2.0"),
            entry("r2", "microsoft/llmail-inject-challenge", "mit"),
            entry("r3", "Lakera/gandalf_ignore_instructions", "mit"),
            entry("r4", "bigcode/commitpackft", "mit"),
        ],
    ))
    .unwrap();
    let ok_findings = qd_preflight::pool_policy::evaluate_manifest_profile(
        &contract,
        "security-triage",
        &ok_manifest,
        None,
    )
    .unwrap();
    assert!(ok_findings.is_clean(), "{}", ok_findings.describe());

    let bad_manifest: Value = serde_json::from_str(&make_manifest(
        Some("private"),
        Some("security-triage"),
        Some(&contract.sha256),
        vec![entry("r1", "lappi/synth-career", "synthetic-by-rule")],
    ))
    .unwrap();
    let bad_findings = qd_preflight::pool_policy::evaluate_manifest_profile(
        &contract,
        "security-triage",
        &bad_manifest,
        None,
    )
    .unwrap();
    assert!(!bad_findings.is_clean());
    assert_eq!(bad_findings.disallowed_domains.count, 1);

    let pr_manifest: Value = serde_json::from_str(&make_manifest(
        Some("public"),
        Some("pr-audit-public"),
        Some(&contract.sha256),
        vec![entry("r1", "deepset/prompt-injections", "apache-2.0")],
    ))
    .unwrap();
    let pr_findings = qd_preflight::pool_policy::evaluate_manifest_profile(
        &contract,
        "pr-audit-public",
        &pr_manifest,
        None,
    )
    .unwrap();
    assert!(
        pr_findings.is_clean(),
        "pr-audit-public admits permissive security corpora: {}",
        pr_findings.describe()
    );
}

#[test]
fn security_domain_and_pr_audit_attribution_profile_rules() {
    let policy = default_policy_path();
    let contract = PolicyContract::load(&policy).expect("policy loads");

    // All three prompt-injection corpora must be classified under the security domain.
    for sid in [
        "microsoft/llmail-inject-challenge",
        "deepset/prompt-injections",
        "Lakera/gandalf_ignore_instructions",
    ] {
        let cls = contract
            .sources
            .get(sid)
            .unwrap_or_else(|| panic!("missing source {sid}"));
        assert_eq!(cls.domain, "security", "{sid} domain mismatch");
    }

    // pr-audit-attribution must exist and admit cc-by-4.0 code_audit + permissive security corpora.
    assert!(contract.profiles.contains_key("pr-audit-attribution"));
    let m_ok = make_manifest(
        Some("public"),
        Some("pr-audit-attribution"),
        Some(&contract.sha256),
        vec![
            entry("cr1", "zenodo/CodeReviewer", "cc-by-4.0"),
            entry("swe1", "nebius/SWE-rebench", "cc-by-4.0"),
            entry("cp1", "bigcode/commitpackft", "mit"),
            entry("sec1", "microsoft/llmail-inject-challenge", "mit"),
            entry("sec2", "deepset/prompt-injections", "apache-2.0"),
            entry("sec3", "Lakera/gandalf_ignore_instructions", "mit"),
        ],
    );
    let (code, body) =
        run_policy_check_stdin(&policy, "pr-audit-attribution", &m_ok, Some("public"));
    assert_eq!(code, Some(0), "pr-audit-attribution should pass: {body}");
    assert_eq!(body["passed"], json!(true));

    // pr-audit-public must still reject cc-by-4.0 corpora.
    let m_pub_ccby = make_manifest(
        Some("public"),
        Some("pr-audit-public"),
        Some(&contract.sha256),
        vec![entry("cr1", "zenodo/CodeReviewer", "cc-by-4.0")],
    );
    let (pub_code, pub_body) =
        run_policy_check_stdin(&policy, "pr-audit-public", &m_pub_ccby, Some("public"));
    assert_eq!(
        pub_code,
        Some(1),
        "pr-audit-public must still reject cc-by-4.0: {pub_body}"
    );
    assert_eq!(pub_body["passed"], json!(false));

    // pr-audit-attribution must still reject share-alike, synthetic-by-rule, and non-audit domains.
    for (label, bad_entry) in [
        (
            "cc_by_sa",
            entry("r1", "bigcode/commitpackft", "cc-by-sa-4.0"),
        ),
        (
            "synth",
            entry("r1", "lappi/synth-career", "synthetic-by-rule"),
        ),
        ("helpsteer2", entry("r1", "nvidia/HelpSteer2", "cc-by-4.0")),
        ("mmlu", entry("r1", "cais/mmlu", "mit")),
        ("toolace", entry("r1", "Team-ACE/ToolACE", "apache-2.0")),
    ] {
        let m_bad = make_manifest(
            Some("public"),
            Some("pr-audit-attribution"),
            Some(&contract.sha256),
            vec![bad_entry],
        );
        let (c, b) =
            run_policy_check_stdin(&policy, "pr-audit-attribution", &m_bad, Some("public"));
        assert_eq!(c, Some(1), "pr-audit-attribution must reject {label}: {b}");
        assert_eq!(b["passed"], json!(false), "{label}: {b}");
    }
}
