//! Adversarial attacks on lane wC's `adapter_visibility` writer/reader in qd-export.

mod common;

use qd_export::{AdapterVisibility, RefusalKind, export};
use serde_json::{Value, json};

fn write_raw_visibility(fx: &common::Fixture, raw_fragment: &str) {
    // Insert a raw JSON fragment (possibly a duplicate key) as the first member.
    let text = std::fs::read_to_string(&fx.train_manifest).unwrap();
    let brace = text.find('{').unwrap();
    let edited = format!(
        "{}{{{}, {}",
        &text[..brace],
        raw_fragment,
        &text[brace + 1..]
    );
    std::fs::write(&fx.train_manifest, edited).unwrap();
}

fn release_vis(fx: &common::Fixture) -> Value {
    let v: Value =
        serde_json::from_slice(&std::fs::read(fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    v["adapter_visibility"].clone()
}

#[test]
fn lookalike_spellings_are_refused_in_a_train_manifest() {
    for bad in [
        "\u{0440}rivate",
        "privat\u{0435}",
        "private\n",
        " private",
        "PRIVATE",
        "private\u{200b}",
    ] {
        let fx = common::standard();
        write_raw_visibility(&fx, &format!("\"adapter_visibility\": {}", json!(bad)));
        let mut req = fx.request();
        req.adapter_visibility = AdapterVisibility::Public;
        let err = export(&req).unwrap_err();
        assert_eq!(err.kind, RefusalKind::TrainManifest, "{bad:?}: {err}");
    }
}

#[test]
fn list_object_false_in_a_train_manifest_are_refused() {
    for bad in ["[\"private\"]", "{\"v\":\"private\"}", "false", "0"] {
        let fx = common::standard();
        write_raw_visibility(&fx, &format!("\"adapter_visibility\": {bad}"));
        let req = fx.request();
        let err = export(&req).unwrap_err();
        assert_eq!(err.kind, RefusalKind::TrainManifest, "{bad}: {err}");
    }
}

#[test]
fn null_reads_public_so_private_is_refused_over_it() {
    let fx = common::standard();
    write_raw_visibility(&fx, "\"adapter_visibility\": null");
    let mut req = fx.request();
    req.adapter_visibility = AdapterVisibility::Private;
    assert_eq!(export(&req).unwrap_err().kind, RefusalKind::TrainManifest);
}

#[test]
fn duplicate_key_last_wins_like_python() {
    // private then public (last = public): private release must be refused.
    let fx = common::standard();
    write_raw_visibility(
        &fx,
        "\"adapter_visibility\": \"private\", \"adapter_visibility\": \"public\"",
    );
    let mut req = fx.request();
    req.adapter_visibility = AdapterVisibility::Private;
    assert_eq!(export(&req).unwrap_err().kind, RefusalKind::TrainManifest);
    // public then private (last = private): private release succeeds.
    let fx = common::standard();
    write_raw_visibility(
        &fx,
        "\"adapter_visibility\": \"public\", \"adapter_visibility\": \"private\"",
    );
    let mut req = fx.request();
    req.adapter_visibility = AdapterVisibility::Private;
    export(&req).unwrap();
    assert_eq!(release_vis(&fx), json!("private"));
}

#[test]
fn private_release_manifest_binds_train_manifest_sha() {
    // the recorded sha is of the exact bytes, including the visibility spelling.
    let fx = common::standard();
    write_raw_visibility(&fx, "\"adapter_visibility\": \"private\"");
    let mut req = fx.request();
    req.adapter_visibility = AdapterVisibility::Private;
    export(&req).unwrap();
    let rel: Value =
        serde_json::from_slice(&std::fs::read(fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    let recorded = rel["train_manifest"]["sha256"]
        .as_str()
        .unwrap()
        .to_string();
    let bytes = std::fs::read(&fx.train_manifest).unwrap();
    let doc = String::from_utf8(bytes)
        .unwrap()
        .replace("\"private\"", "\"public\"");
    std::fs::write(&fx.train_manifest, &doc).unwrap();
    use sha2::{Digest, Sha256};
    let now: String = Sha256::digest(doc.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_ne!(recorded, now, "flipping the field must move the file sha");
}
