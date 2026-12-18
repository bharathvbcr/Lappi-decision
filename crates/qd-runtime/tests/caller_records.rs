//! `caller_record::validate_line` against `fixtures/caller/valid-records.jsonl`, and against every
//! way a calling app could get a record wrong.
//!
//! Each adversarial case mutates one field of a known-valid record, so a case that passes for the
//! wrong reason (the record was invalid somewhere else) cannot hide: the unmutated record is
//! asserted valid first.

use std::path::Path;

use qd_runtime::caller_record::{
    MAX_RECORD_BYTES, READINGS, RecordError, RecordKind, STORE_RELATIVE_TO_HOME, check_store_path,
    default_store_root, validate_line,
};
use serde_json::{Value, json};

fn fixture_lines() -> Vec<String> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/caller/valid-records.jsonl");
    let text = std::fs::read_to_string(&path).expect("the caller fixture exists");
    let lines: Vec<String> = text.lines().map(str::to_owned).collect();
    assert!(
        lines.len() >= 5,
        "the fixture carries at least five records, got {}",
        lines.len()
    );
    lines
}

fn decision() -> Value {
    serde_json::from_str(&fixture_lines()[0]).expect("fixture line 0 parses")
}

fn check(v: &Value) -> Result<qd_runtime::caller_record::RecordSummary, RecordError> {
    validate_line(serde_json::to_string(v).expect("serializes").as_bytes())
}

fn refused(v: &Value) -> RecordError {
    match check(v) {
        Ok(s) => panic!("expected a refusal, the record validated as {s:?}: {v}"),
        Err(e) => e,
    }
}

#[test]
fn every_fixture_record_is_valid_and_outcomes_pair_with_decisions() {
    let lines = fixture_lines();
    let summaries: Vec<_> = lines
        .iter()
        .map(|l| validate_line(l.as_bytes()).unwrap_or_else(|e| panic!("{e}: {l}")))
        .collect();
    let outcome = summaries
        .iter()
        .find(|s| s.kind == RecordKind::Outcome)
        .expect("an outcome");
    assert!(
        summaries
            .iter()
            .any(|s| s.kind == RecordKind::Decision && s.record_id == outcome.record_id),
        "the fixture's outcome pairs with its decision"
    );
    // Every reading but one that needs no fixture is exercised by a real line.
    for reading in [
        "request_refused",
        "not_asked",
        "model_answered",
        "unavailable",
    ] {
        assert!(
            summaries
                .iter()
                .any(|s| s.reading.as_deref() == Some(reading)),
            "{reading}"
        );
    }
}

#[test]
fn admission_has_exactly_one_legal_value() {
    for got in ["admitted", "train", "eval", "", "NOT_ADMITTED"] {
        let mut v = decision();
        v["admission"] = json!(got);
        assert!(
            matches!(refused(&v), RecordError::Inconsistent { ref path, .. } if path == "$.admission"),
            "{got:?}"
        );
    }
}

#[test]
fn unknown_and_missing_keys_are_refused_at_every_level() {
    let mut v = decision();
    v["consent"] = json!("yes");
    assert!(matches!(refused(&v), RecordError::UnknownKey { .. }));

    let mut v = decision();
    v["lappi"]["confidence"] = json!(0.9);
    assert!(matches!(refused(&v), RecordError::UnknownKey { ref path, .. } if path == "$.lappi"));

    let mut v = decision();
    v["redaction"]["extra"] = json!(1);
    assert!(
        matches!(refused(&v), RecordError::UnknownKey { ref path, .. } if path == "$.redaction")
    );

    for key in [
        "record_id",
        "facts",
        "app_choice",
        "lappi",
        "redaction",
        "created_at",
    ] {
        let mut v = decision();
        v.as_object_mut().unwrap().remove(key);
        assert!(
            matches!(refused(&v), RecordError::MissingKey { .. }),
            "{key}"
        );
    }
}

#[test]
fn an_outcome_cannot_carry_decision_fields_or_skip_observed() {
    let lines = fixture_lines();
    let outcome: Value = serde_json::from_str(&lines[1]).unwrap();
    check(&outcome).expect("fixture outcome is valid");
    let mut v = outcome.clone();
    v["lappi"] = decision()["lappi"].clone();
    assert!(matches!(refused(&v), RecordError::UnknownKey { .. }));
    let mut v = outcome;
    v.as_object_mut().unwrap().remove("observed");
    assert!(matches!(refused(&v), RecordError::MissingKey { .. }));
}

#[test]
fn identifiers_and_timestamps_are_closed_shapes() {
    let bad_ids = [
        "0F3C9A7E5B2D4C18A9E6F1B0C7D2E4A5",
        "0f3c9a7e5b2d4c18a9e6f1b0c7d2e4a",
        "0f3c9a7e5b2d4c18a9e6f1b0c7d2e4a5z",
        "g0000000000000000000000000000000",
        "",
    ];
    for id in bad_ids {
        let mut v = decision();
        v["record_id"] = json!(id);
        assert!(matches!(refused(&v), RecordError::Invalid { .. }), "{id:?}");
    }
    for app in ["GitPulse", "1app", "", "a b", "x".repeat(33).as_str()] {
        let mut v = decision();
        v["app"] = json!(app);
        assert!(
            matches!(refused(&v), RecordError::Invalid { .. }),
            "{app:?}"
        );
    }
    for point in ["Gitpulse.type", "gitpulse..type", ".x", "x.", "a.1b"] {
        let mut v = decision();
        v["decision_point"] = json!(point);
        assert!(
            matches!(refused(&v), RecordError::Invalid { .. }),
            "{point:?}"
        );
    }
    let bad_times = [
        "2026-10-06 15:04:05Z",
        "2026-10-06T15:04:05+00:00",
        "2026-13-06T15:04:05Z",
        "2026-10-06T24:04:05Z",
        "2026-10-06T15:04:05.Z",
        "2026-10-06T15:04:05",
        "",
    ];
    for t in bad_times {
        let mut v = decision();
        v["created_at"] = json!(t);
        assert!(matches!(refused(&v), RecordError::Invalid { .. }), "{t:?}");
    }
    let mut v = decision();
    v["record_version"] = json!(2);
    assert!(matches!(refused(&v), RecordError::Invalid { .. }));
    v["record_version"] = json!("1");
    assert!(matches!(refused(&v), RecordError::Invalid { .. }));
}

#[test]
fn the_lappi_block_must_be_internally_consistent() {
    // asked=false but a reading that implies a request.
    let mut v = decision();
    v["lappi"]["asked"] = json!(false);
    assert!(matches!(refused(&v), RecordError::Inconsistent { .. }));

    // A refusal with no kind.
    let mut v = decision();
    v["lappi"]["kind"] = Value::Null;
    assert!(matches!(refused(&v), RecordError::Inconsistent { .. }));

    // A refusal that also carries slots.
    let mut v = decision();
    v["lappi"]["slots"] = json!({});
    assert!(matches!(refused(&v), RecordError::Inconsistent { .. }));

    // An answer with no backend.
    let mut v = decision();
    v["lappi"]["reading"] = json!("model_answered");
    v["lappi"]["kind"] = Value::Null;
    v["lappi"]["slots"] = json!({"commit_type": {}});
    assert!(matches!(refused(&v), RecordError::Inconsistent { .. }));
    v["lappi"]["backend"] = json!("reference-deterministic-v1");
    check(&v).expect("an answer with slots and a backend is consistent");

    // A sent request that does not name its task.
    let mut v = decision();
    v["lappi"]["task"] = Value::Null;
    assert!(matches!(refused(&v), RecordError::Inconsistent { .. }));

    // Not asked, but carrying a reply field.
    let mut v = decision();
    v["lappi"] = json!({"asked": false, "task": null, "reading": "not_asked", "kind": "x",
                        "backend": null, "slots": null, "latency_ms": null});
    assert!(matches!(refused(&v), RecordError::Inconsistent { .. }));

    // A reading outside the closed set.
    let mut v = decision();
    v["lappi"]["reading"] = json!("timeout");
    assert!(matches!(refused(&v), RecordError::Invalid { .. }));
    assert_eq!(READINGS.len(), 6);

    let mut v = decision();
    v["lappi"]["latency_ms"] = json!(-1);
    assert!(matches!(refused(&v), RecordError::Invalid { .. }));
}

#[test]
fn a_secret_shaped_string_anywhere_refuses_the_line() {
    let secrets = [
        "ghp_0123456789abcdefABCDEF0123456789abcd",
        "token=sk-ant-api03-abcdefghijklmnop",
        // Fake credentials are split so push protection does not read them as live keys.
        concat!("AKIA", "IOSFODNN7EXAMPLE"),
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "xoxb-123456789012-abcdefghijkl",
    ];
    for secret in secrets {
        let mut v = decision();
        v["facts"]["note"] = json!(secret);
        assert!(
            matches!(refused(&v), RecordError::SecretLike { .. }),
            "{secret}"
        );

        // In an array element, and as an object key.
        let mut v = decision();
        v["app_choice"]["list"] = json!(["ok", secret]);
        assert!(
            matches!(refused(&v), RecordError::SecretLike { .. }),
            "{secret} in array"
        );
        let mut v = decision();
        v["facts"][secret] = json!(1);
        assert!(
            matches!(refused(&v), RecordError::SecretLike { .. }),
            "{secret} as key"
        );
    }
    // Not credentials: a prefix inside a word, or one with no body.
    for benign in ["MASKAKIA0123456789ABCD", "ghp_", "the sk- prefix", "AKIA"] {
        let mut v = decision();
        v["facts"]["note"] = json!(benign);
        check(&v).unwrap_or_else(|e| panic!("{benign:?} is not a credential: {e}"));
    }
}

#[test]
fn bytes_that_are_not_one_json_object_are_refused() {
    assert!(matches!(
        validate_line(b"\xff\xfe"),
        Err(RecordError::NotUtf8)
    ));
    assert!(matches!(
        validate_line(b"[1,2]"),
        Err(RecordError::NotJsonObject(_))
    ));
    assert!(matches!(
        validate_line(b""),
        Err(RecordError::NotJsonObject(_))
    ));
    assert!(matches!(
        validate_line(b"{\"a\":1} {\"b\":2}"),
        Err(RecordError::NotJsonObject(_))
    ));
    let mut v = decision();
    v["facts"]["pad"] = json!("x".repeat(MAX_RECORD_BYTES));
    assert!(matches!(refused(&v), RecordError::TooLarge { .. }));
}

#[test]
fn the_store_is_under_a_held_out_segment_and_nothing_else_is() {
    assert!(STORE_RELATIVE_TO_HOME.split('/').any(|s| s == "heldout"));
    check_store_path(Path::new("/Users/x/Library/Application Support/Lappi/heldout/caller-records/gitpulse/2026-10-06.jsonl"))
        .expect("the documented store is held out");
    check_store_path(Path::new("/tmp/HeldOut/a.jsonl")).expect("markers are case-folded");
    for bad in [
        "/Users/x/Code/research/Lappi-decision/data/pool/a.jsonl",
        "/tmp/withheld_outputs/a.jsonl",
        "relative/a.jsonl",
    ] {
        assert!(
            matches!(
                check_store_path(Path::new(bad)),
                Err(RecordError::NotHeldOutPath { .. })
            ),
            "{bad}"
        );
    }
    if let Some(root) = default_store_root() {
        assert!(root.ends_with(STORE_RELATIVE_TO_HOME));
        check_store_path(&root.join("devtype/2026-10-06.jsonl"))
            .expect("the default root is held out");
    }
}

/// The one secret screen, used by `qd-prep commit-type` on commit diffs as well: a Firebase web
/// key is caught, a prefix inside a word is not, and a benign first occurrence does not hide a
/// real later one.
#[test]
fn the_secret_screen_is_shared_and_considers_every_occurrence() {
    use qd_runtime::caller_record::secret_like_prefix;
    assert_eq!(
        secret_like_prefix(concat!(
            "apiKey: \"AIzaSyA7",
            "abcdefghijklmnopqrstuvwxyz012345\""
        )),
        Some("AIza")
    );
    assert_eq!(
        secret_like_prefix("TASKAKIA0123456789012345 is an id"),
        None
    );
    assert_eq!(
        secret_like_prefix(concat!("AKIA short, then AKIA", "ABCDEFGHIJKLMNOP")),
        Some("AKIA")
    );
    assert_eq!(secret_like_prefix("a plain sentence"), None);
}

#[test]
fn secret_screen_catches_expanded_provider_prefixes() {
    use qd_runtime::caller_record::secret_like_prefix;

    // Split fake credentials with `concat!` so push protection does not flag test literals.
    let cases = [
        (concat!("ASIA", "IOSFODNN7EXAMPLE"), "ASIA"),
        (concat!("ghu_", "0123456789abcdef0123"), "ghu_"),
        (concat!("ghr_", "0123456789abcdef0123"), "ghr_"),
        (concat!("sk_live_", "0123456789abcdef0123"), "sk_live_"),
        (concat!("rk_live_", "0123456789abcdef0123"), "rk_live_"),
        (concat!("whsec_", "0123456789abcdef0123"), "whsec_"),
        (concat!("hf_", "AbCdEfGhIjKlMnOpQrSt"), "hf_"),
        (concat!("npm_", "0123456789abcdef0123"), "npm_"),
        (concat!("pypi-", "AgEIcHlwaS5vcmcCJD1234"), "pypi-"),
        (concat!("SG.", "abc12345.def678901234"), "SG."),
        (concat!("xapp-", "1-A0123456789-abcdef01"), "xapp-"),
        (
            concat!("sk-svcacct-", "0123456789abcdef0123"),
            "sk-svcacct-",
        ),
    ];
    for (sample, expected) in cases {
        assert_eq!(
            secret_like_prefix(&format!("cred={sample}")),
            Some(expected),
            "{sample}"
        );
    }

    // Word-internal prefixes and short bodies must not match.
    for benign in [
        concat!("MYASIA", "IOSFODNN7EXAMPLE"),
        concat!("myhf_", "AbCdEfGhIjKlMnOpQrSt"),
        concat!("prefixnpm_", "0123456789abcdef0123"),
        concat!("SG.", "short.12"),
        concat!("hf_", "short12345"),
    ] {
        assert_eq!(secret_like_prefix(benign), None, "{benign}");
    }
}

#[test]
fn secret_screen_catches_structured_patterns_and_skips_placeholders() {
    use qd_runtime::caller_record::secret_like_prefix;

    // JWT: three base64url segments starting with `eyJ`.
    let jwt = concat!(
        "eyJ",
        "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.",
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0.",
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    );
    assert_eq!(secret_like_prefix(jwt), Some("jwt"));
    assert_eq!(
        secret_like_prefix(&format!("Authorization: Bearer {jwt}")),
        Some("jwt")
    );
    // Benign first `eyJ` must not hide a real JWT later in the string.
    assert_eq!(
        secret_like_prefix(&format!("eyJshort.a.b then {jwt}")),
        Some("jwt")
    );
    // Word-internal or incomplete JWTs do not match.
    assert_eq!(secret_like_prefix(&format!("prefix{jwt}")), None);
    assert_eq!(
        secret_like_prefix("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."),
        None
    );

    // Case-insensitive Authorization: Bearer headers.
    assert_eq!(
        secret_like_prefix("Authorization: Bearer a1b2c3d4e5f6g7h8i9j0"),
        Some("bearer")
    );
    assert_eq!(
        secret_like_prefix("authorization: bearer a1b2c3d4e5f6g7h8i9j0"),
        Some("bearer")
    );
    assert_eq!(
        secret_like_prefix(r#"{"Authorization": "Bearer a1b2c3d4e5f6g7h8i9j0"}"#),
        Some("bearer")
    );
    assert_eq!(
        secret_like_prefix(
            "Authorization: Bearer <token>, Authorization: Bearer a1b2c3d4e5f6g7h8i9j0"
        ),
        Some("bearer")
    );

    // Database URLs with embedded passwords.
    for url in [
        "postgres://admin:s3cr3tP4ss!@db.prod.internal:5432/app",
        "POSTGRESQL://app:my_prod_pass_99@db.example.com/main",
        "mysql://root:r00tP4ssw0rd!@10.0.0.5:3306/orders",
        "mongodb+srv://svc:m0ng0S3cr3t@cluster0.example.net/db",
        "redis://:r3d1sAuthPass!@redis.internal:6379/0",
        "postgres://user:pass@localhost/db then postgres://app:realPass9876@db.prod/app",
    ] {
        assert_eq!(secret_like_prefix(url), Some("db-url-cred"), "{url}");
    }

    // Sensitive key-value assignments.
    for kv in [
        "API_KEY=a1b2c3d4e5f6g7h8i9j0",
        r#"{"clientSecret": "s3cr3t_cl13nt_v4lu3_99"}"#,
        r#"db_password := "p4ssw0rd_v4lu3_123456""#,
        "auth_token: t0k3n_v4lu3_abcdefgh1234",
        "PRIVATE_KEY=priv_key_material_123456",
        "API_KEY=${API_KEY}\nAPI_KEY=real_api_key_value_123456",
    ] {
        assert_eq!(secret_like_prefix(kv), Some("kv-secret"), "{kv}");
    }

    // Placeholders, passwordless URLs, short values, non-sensitive keys, and normal prose.
    for benign in [
        "postgres://localhost:5432/mydb",
        "postgres://user@localhost:5432/mydb",
        "postgres://user:@localhost:5432/mydb",
        "postgres://user:pass@localhost/db",
        "postgres://user:password@localhost/db",
        "postgres://user:<password>@localhost/db",
        "postgres://user:${DB_PASSWORD}@localhost/db",
        "postgres://user:$DB_PASSWORD@localhost/db",
        "postgres://user:REDACTED@localhost/db",
        "postgres://user:changeme@localhost/db",
        "redis://127.0.0.1:6379/0",
        "Bearer <token>",
        "Authorization: Bearer <your-bearer-token-here>",
        "Authorization: Bearer REDACTED_BEARER_TOKEN",
        "Authorization: Bearer changeme_bearer_token",
        "Authorization: Bearer ${AUTH_TOKEN_VALUE}",
        "Authorization: Bearer $AUTH_TOKEN_VALUE",
        "Authorization: Bearer short1234567890",
        "API_KEY=${API_KEY}",
        "API_KEY=$MY_SECRET_API_KEY",
        "API_KEY=<your-api-key-here>",
        "API_KEY=REDACTED_SECRET_VALUE",
        "API_KEY=changeme_api_key_value",
        "API_KEY=short_key_12345",
        "API_KEY=os.getenv(\"API_KEY_LONG_NAME\")",
        "api_key = process.env.MY_LONG_API_KEY",
        r#"password: "must be at least sixteen characters long""#,
        "group_key = \"repo@0123456789abcdef0123456789\"",
        "public_key = \"0123456789abcdef0123456789abcdef\"",
        "The standard bearer for distributed systems engineering.",
    ] {
        assert_eq!(secret_like_prefix(benign), None, "{benign}");
    }

    // End-to-end caller record validation refuses structured secrets with their static label.
    let mut v = decision();
    v["facts"]["note"] = json!("postgres://admin:s3cr3tP4ss!@db.prod.internal:5432/app");
    assert_eq!(
        refused(&v),
        RecordError::SecretLike {
            path: "$.facts.note".into(),
            prefix: "db-url-cred".into(),
        }
    );
}
