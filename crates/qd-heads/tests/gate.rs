//! Every registered refusal against a temp build root, ledger and pre-registration that differ
//! from an admitted fixture in exactly one field, plus the admitted positive control.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use qd_heads::gate::{Arm, Inputs, Refusal, Role, admit};
use qd_prep::sha256::sha256_hex;
use serde_json::{Value, json};

const BIN1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const BIN2: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const CAP: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
const POOL: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const PAIRS: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const FLOOR: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
const FLOOR_ROWS: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
const IN_A: &str = "0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a";
const IN_S: &str = "0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b";
const IN_D: &str = "0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c";

/// The admitted state, as values a test mutates before writing.
struct Fx {
    root: PathBuf,
    prereg: Value,
    layouts: Vec<(&'static str, Value)>,
    /// Extra ledger rows (or replacements) keyed by a test-chosen name.
    rows: Vec<(String, Value)>,
    j2: Value,
    /// Extra rows whose report_path points at a copy of a cache.
    extra_copies: Vec<(&'static str, &'static str)>,
}

fn counts(longest: u64) -> Value {
    json!({"distinct_token_cut": 0, "distinct_byte_cut": 0, "longest_full_tokens": longest})
}

impl Fx {
    fn new(name: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("qd-heads-gate-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let layouts = vec![
            (
                "train",
                json!({"kind": "posting", "n_postings": 5, "j4": {"split": "train", "source": "real",
                "report_sha256": POOL, "inputs": {"agreed/rows.jsonl": IN_A,
                "sonnet_single/rows.jsonl": IN_S, "d1_single/rows.jsonl": IN_D}, "counts": counts(90)}}),
            ),
            (
                "val",
                json!({"kind": "posting", "n_postings": 3, "j4": {"split": "val", "source": "real",
                "report_sha256": PAIRS, "inputs": {}, "counts": counts(80)}}),
            ),
            (
                "floor",
                json!({"kind": "posting", "n_postings": 7, "j4": {"split": "train", "source": "synthetic",
                "report_sha256": FLOOR, "inputs": {"rows.jsonl": FLOOR_ROWS}, "counts": counts(20)}}),
            ),
        ];
        let rows = vec![
            (
                "redaction".into(),
                json!({"kind": "job-model-j4-heldout-redaction",
                "report_sha256": "c43f92aa77e23763c6cd0e3e17cc0c33f98a4e0a0b8a9bb971474cf9cc784e8a"}),
            ),
            (
                "floor_row".into(),
                json!({"kind": "job-model-j4-synthetic-floor", "report_sha256": FLOOR,
                "rows_jsonl_sha256": FLOOR_ROWS, "rows": 7, "build": {"qd_span_extract_sha256": BIN2},
                "decontamination_note": "floor not scanned against val/test", "header_share_per_slot": {}}),
            ),
            (
                "bridge".into(),
                json!({"kind": "job-model-j4-binary-bridge-0.8b", "verdict": "equal",
                "compared_files": 11, "equal_files": 11, "binaries": {"b2": BIN2, "cb35302e": BIN1}}),
            ),
            (
                "supplement".into(),
                json!({"kind": "job-model-j4-ready-supplement-0.8b",
                "verdict": {"verdict": "pass"}, "build": {"binary_sha256": BIN1},
                "ours": {"supplement_draw": {"longest_selected": 100, "at_4096_selected": 0}}}),
            ),
        ];
        Self {
            root,
            prereg: json!({
                "amendment_2026_11_14_j4_cap_parity": {"rows": {"pins": {"report_json_sha256": CAP}}},
                "amendment_2026_11_13_j4_answers_and_pins": {"pins": {"pool_report_sha256": POOL,
                    "agreed_rows_sha256": IN_A, "sonnet_single_rows_sha256": IN_S, "d1_single_rows_sha256": IN_D}}
            }),
            layouts,
            rows,
            j2: json!({"kind": "job-model-j2-pairs", "report_sha256": PAIRS}),
            extra_copies: Vec::new(),
        }
    }

    fn layout(&mut self, role: &str) -> &mut Value {
        &mut self.layouts.iter_mut().find(|(r, _)| *r == role).unwrap().1
    }

    fn row(&mut self, name: &str) -> &mut Value {
        &mut self.rows.iter_mut().find(|(n, _)| n == name).unwrap().1
    }

    fn drop_row(&mut self, name: &str) {
        self.rows.retain(|(n, _)| n != name);
    }

    fn build_root(&self) -> PathBuf {
        self.root.join("repo/build/b")
    }

    /// Write everything; returns (build_root, ledger, prereg).
    fn write(&self) -> (PathBuf, PathBuf, PathBuf) {
        let repo = self.root.join("repo");
        let build = self.build_root();
        let feats = build.join("features/0.8b");
        let mut ledger = Vec::new();
        for (role, layout) in &self.layouts {
            let dir = feats.join(role);
            std::fs::create_dir_all(&dir).unwrap();
            let lb = format!("{layout}\n");
            let rb = format!("{{\"format\":\"qd-j4-posting-features.v1\",\"split\":\"{role}\"}}\n");
            std::fs::write(dir.join("layout.json"), &lb).unwrap();
            std::fs::write(dir.join("report.json"), &rb).unwrap();
            let (kind, binary) = match *role {
                "floor" => ("job-model-j4-features-floor-0.8b", BIN2),
                _ => ("job-model-j4-features-0.8b", BIN1),
            };
            let row = json!({"kind": kind, "split": layout["j4"]["split"],
                "identity": {"source": layout["j4"]["source"]},
                "report_path": format!("build/b/features/0.8b/{role}/report.json"),
                "report_sha256": sha256_hex(rb.as_bytes()), "layout_sha256": sha256_hex(lb.as_bytes()),
                "build": {"binary_sha256": binary}});
            ledger.push((format!("features_{role}"), row));
        }
        for (src, dst) in &self.extra_copies {
            let from = feats.join(src);
            let to = build.join(dst);
            std::fs::create_dir_all(&to).unwrap();
            for f in ["layout.json", "report.json"] {
                std::fs::copy(from.join(f), to.join(f)).unwrap();
            }
            let mut row = ledger
                .iter()
                .find(|(n, _)| n == &format!("features_{src}"))
                .unwrap()
                .1
                .clone();
            row["report_path"] = json!(format!("build/b/{dst}/report.json"));
            ledger.push((format!("copy_{dst}"), row));
        }
        for (name, row) in &self.rows {
            if let Some(slot) = ledger.iter_mut().find(|(n, _)| n == name) {
                slot.1 = row.clone();
            } else {
                ledger.push((name.clone(), row.clone()));
            }
        }
        std::fs::create_dir_all(repo.join("ledger")).unwrap();
        std::fs::create_dir_all(repo.join("campaign")).unwrap();
        let text: String = ledger.iter().map(|(_, r)| format!("{r}\n")).collect();
        let l = repo.join("ledger/job-model-j4-2026-11-13.jsonl");
        std::fs::write(&l, text).unwrap();
        std::fs::write(
            repo.join("ledger/job-model-j2-2026-11-11.jsonl"),
            format!("{}\n", self.j2),
        )
        .unwrap();
        let p = repo.join("campaign/prereg.json");
        std::fs::write(&p, format!("{}\n", self.prereg)).unwrap();
        (build, l, p)
    }

    fn admit(&self, arm: Arm) -> Result<qd_heads::gate::Admitted, Refusal> {
        let (b, l, p) = self.write();
        admit(&Inputs {
            build_root: &b,
            ledger: &l,
            prereg: &p,
            base: "0.8b",
            arm,
        })
    }
}

impl Drop for Fx {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn path_of(a: &qd_heads::gate::Admitted, role: Role) -> &Path {
    &a.cache(role).unwrap().dir
}

#[test]
fn the_fixture_admits_every_arm() {
    let fx = Fx::new("ok");
    let a = fx.admit(Arm::C).unwrap();
    assert_eq!(a.binaries.len(), 2);
    assert!(path_of(&a, Role::Train).ends_with("features/0.8b/train"));
    let s = fx.admit(Arm::CSynth).unwrap();
    assert!(
        s.cache(Role::Train).is_none(),
        "c_synth reads no pool cache"
    );
}

#[test]
fn a_redaction_row_without_the_registered_prefix_refuses() {
    let mut fx = Fx::new("redaction");
    fx.row("redaction")["report_sha256"] = json!("00".repeat(32));
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::RedactionRow { found: 0 }
    );
}

#[test]
fn the_cap_rows_fixture_refuses() {
    let mut fx = Fx::new("cap-rows");
    fx.layout("train")["j4"]["report_sha256"] = json!(CAP);
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::CapRowsFixture { role: Role::Train }
    );
}

#[test]
fn a_synthetic_cache_in_the_val_role_and_a_real_floor_refuse() {
    let mut fx = Fx::new("roles");
    fx.layout("val")["j4"]["split"] = json!("train");
    fx.layout("val")["j4"]["source"] = json!("synthetic");
    assert!(matches!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::RoleIdentity {
            role: Role::Val,
            ..
        }
    ));
    let mut fx = Fx::new("roles2");
    fx.layout("floor")["j4"]["source"] = json!("real");
    assert!(matches!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::RoleIdentity {
            role: Role::Floor,
            ..
        }
    ));
}

#[test]
fn a_split_other_than_train_or_val_refuses() {
    let mut fx = Fx::new("split");
    fx.layout("val")["j4"]["split"] = json!("test_time");
    assert!(matches!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::LayoutSplit {
            role: Role::Val,
            ..
        }
    ));
    let mut fx = Fx::new("nok4");
    fx.layout("val").as_object_mut().unwrap().remove("j4");
    assert!(matches!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::LayoutSplit { .. }
    ));
}

#[test]
fn a_cache_needs_exactly_one_matching_row_and_a_byte_identical_copy_is_excluded_by_path() {
    let mut fx = Fx::new("rows");
    fx.extra_copies.push(("val", "features/0.8b/bridge-b2/val"));
    fx.admit(Arm::C)
        .expect("the copy's row names another path and does not match");
    let mut fx = Fx::new("rows0");
    fx.rows.push((
        "features_train".into(),
        json!({"kind": "job-model-j4-features-0.8b"}),
    ));
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::CacheRow {
            role: Role::Train,
            matches: 0
        }
    );
}

#[test]
fn a_row_without_a_binary_refuses() {
    let mut fx = Fx::new("nobin");
    let (b, l, p) = fx.write();
    let text = std::fs::read_to_string(&l)
        .unwrap()
        .replace(BIN1, "not-a-sha");
    std::fs::write(&l, text).unwrap();
    let r = admit(&Inputs {
        build_root: &b,
        ledger: &l,
        prereg: &p,
        base: "0.8b",
        arm: Arm::C,
    });
    assert_eq!(r.unwrap_err(), Refusal::NoBinary { role: Role::Train });
    fx.rows.clear();
}

#[test]
fn a_floor_that_is_not_the_ledgered_floor_refuses() {
    let mut fx = Fx::new("floor-sha");
    fx.row("floor_row")["rows_jsonl_sha256"] = json!(IN_A);
    assert_eq!(fx.admit(Arm::C).unwrap_err(), Refusal::FloorReport);
    let mut fx = Fx::new("floor-n");
    fx.layout("floor")["n_postings"] = json!(6);
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::FloorCount {
            n_postings: 6,
            ledgered: 7
        }
    );
}

#[test]
fn two_binaries_need_an_equal_bridge_naming_exactly_them() {
    let mut fx = Fx::new("nobridge");
    fx.drop_row("bridge");
    // Without a bridge row the floor's B2 binary is still checked against the floor row.
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::Binaries { found: 2 }
    );
    let mut fx = Fx::new("unequal");
    fx.row("bridge")["verdict"] = json!("different");
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::Binaries { found: 2 }
    );
    let mut fx = Fx::new("ten");
    fx.row("bridge")["equal_files"] = json!(10);
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::Binaries { found: 2 }
    );
}

#[test]
fn a_floor_from_any_binary_but_b2_refuses() {
    let mut fx = Fx::new("floorbin");
    fx.row("floor_row")["build"]["qd_span_extract_sha256"] = json!(BIN1);
    assert_eq!(fx.admit(Arm::C).unwrap_err(), Refusal::FloorBinary);
}

#[test]
fn caches_off_their_pins_refuse() {
    let mut fx = Fx::new("pins");
    fx.prereg["amendment_2026_11_13_j4_answers_and_pins"]["pins"]["agreed_rows_sha256"] =
        json!(IN_S);
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::Pins { role: Role::Train }
    );
    let mut fx = Fx::new("pins-val");
    fx.j2["report_sha256"] = json!(POOL);
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::Pins { role: Role::Val }
    );
}

#[test]
fn a_cut_or_overlong_cache_needs_a_passing_cap_parity_row() {
    let mut fx = Fx::new("gate-a");
    fx.layout("train")["j4"]["counts"]["distinct_token_cut"] = json!(1);
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::CapParity { role: Role::Train }
    );
    fx.rows.push((
        "cap".into(),
        json!({"kind": "job-model-j4-cap-parity-0.8b", "cap_parity": "fail"}),
    ));
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::CapParity { role: Role::Train }
    );
    fx.row("cap")["cap_parity"] = json!("pass");
    fx.admit(Arm::C)
        .expect("cap parity pass admits the cut cache");
    let mut fx = Fx::new("gate-a-long");
    fx.layout("val")["j4"]["counts"]["longest_full_tokens"] = json!(101);
    assert_eq!(
        fx.admit(Arm::C).unwrap_err(),
        Refusal::CapParity { role: Role::Val }
    );
}

#[test]
fn a_supplement_that_is_not_pass_or_from_another_binary_refuses() {
    let mut fx = Fx::new("supp");
    fx.row("supplement")["verdict"]["verdict"] = json!("fail");
    assert_eq!(fx.admit(Arm::C).unwrap_err(), Refusal::Supplement);
    let mut fx = Fx::new("supp-bin");
    fx.row("supplement")["build"]["binary_sha256"] = json!(CAP);
    assert_eq!(fx.admit(Arm::C).unwrap_err(), Refusal::Supplement);
}

#[test]
fn a_held_out_build_root_refuses() {
    let fx = Fx::new("heldout");
    let (b, l, p) = fx.write();
    let held = fx.root.join("repo/data/heldout/b");
    std::fs::create_dir_all(held.parent().unwrap()).unwrap();
    std::fs::rename(&b, &held).unwrap();
    let r = admit(&Inputs {
        build_root: &held,
        ledger: &l,
        prereg: &p,
        base: "0.8b",
        arm: Arm::C,
    });
    assert!(matches!(r.unwrap_err(), Refusal::HeldOut(_)));
}
