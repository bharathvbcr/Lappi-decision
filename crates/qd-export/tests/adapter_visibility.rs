//! `adapter_visibility`: what the release manifest says about who may receive the weights.
//!
//! `qd-release-check` (gate 4, `crates/qd-preflight/src/release_check.rs`) treats a release as
//! public unless BOTH its train manifest and its release manifest say `private`, and a release
//! whose rows include a BY-SA, research-only or vani-agreed licence must be private. This writer
//! records the release manifest's half of that:
//!
//! * the value comes only from the caller's explicit statement ([`AdapterVisibility`]); a request
//!   that says nothing records `"public"`, never `"private"`;
//! * a release stated private over a train manifest that does not say private is refused: the
//!   reader would read it as public, so the record would claim a protection it does not have;
//! * a train manifest whose own `adapter_visibility` is neither `"public"`, `"private"` nor
//!   absent is refused, as the reader refuses it.

mod common;

use qd_export::{AdapterVisibility, RefusalKind, export};
use serde_json::{Value, json};

fn release_manifest(out: &std::path::Path) -> Value {
    serde_json::from_slice(&std::fs::read(out.join("release_manifest.json")).unwrap()).unwrap()
}

/// The fixture's train manifest with `adapter_visibility` set to `value` (absent when `None`).
/// The digest binds only the entries' shapes, so rewriting this key leaves it valid.
fn set_train_visibility(fx: &common::Fixture, value: Option<Value>) {
    let mut doc: Value =
        serde_json::from_slice(&std::fs::read(&fx.train_manifest).unwrap()).unwrap();
    match value {
        Some(v) => doc["adapter_visibility"] = v,
        None => {
            doc.as_object_mut().unwrap().remove("adapter_visibility");
        }
    }
    std::fs::write(
        &fx.train_manifest,
        serde_json::to_string_pretty(&doc).unwrap(),
    )
    .unwrap();
}

#[test]
fn a_release_states_public_when_the_caller_states_public() {
    let fx = common::standard();
    let mut req = fx.request();
    req.adapter_visibility = AdapterVisibility::Public;
    export(&req).unwrap();
    assert_eq!(
        release_manifest(&fx.out)["adapter_visibility"],
        json!("public")
    );
}

#[test]
fn a_private_release_over_a_private_train_manifest_records_private() {
    let fx = common::standard();
    set_train_visibility(&fx, Some(json!("private")));
    let mut req = fx.request();
    req.adapter_visibility = AdapterVisibility::Private;
    export(&req).unwrap();
    assert_eq!(
        release_manifest(&fx.out)["adapter_visibility"],
        json!("private")
    );
}

#[test]
fn a_private_release_over_a_train_manifest_that_does_not_say_private_is_refused() {
    for train in [None, Some(json!("public"))] {
        let fx = common::standard();
        set_train_visibility(&fx, train.clone());
        let mut req = fx.request();
        req.adapter_visibility = AdapterVisibility::Private;
        let err = export(&req).unwrap_err();
        assert_eq!(err.kind, RefusalKind::TrainManifest, "{train:?}: {err}");
        assert!(
            err.detail.contains("adapter_visibility"),
            "{train:?}: {}",
            err.detail
        );
        assert!(!fx.out.exists(), "a refused export leaves no release");
    }
}

#[test]
fn a_train_manifest_with_an_unknown_visibility_is_refused_even_for_a_public_release() {
    for bad in [
        json!("Private"),
        json!("secret"),
        json!(true),
        json!(1),
        json!(""),
    ] {
        let fx = common::standard();
        set_train_visibility(&fx, Some(bad.clone()));
        let mut req = fx.request();
        req.adapter_visibility = AdapterVisibility::Public;
        let err = export(&req).unwrap_err();
        assert_eq!(err.kind, RefusalKind::TrainManifest, "{bad}: {err}");
        assert!(
            err.detail.contains("adapter_visibility"),
            "{bad}: {}",
            err.detail
        );
    }
}

#[test]
fn only_the_two_spellings_parse() {
    assert_eq!(
        AdapterVisibility::parse("public").unwrap(),
        AdapterVisibility::Public
    );
    assert_eq!(
        AdapterVisibility::parse("private").unwrap(),
        AdapterVisibility::Private
    );
    for bad in ["Public", "PRIVATE", " private", "private ", "", "internal"] {
        assert!(
            AdapterVisibility::parse(bad).is_err(),
            "{bad:?} must not parse"
        );
    }
}
