//! Tests for [`super`]: the Sonnet reference is counted per cell as `job-pairs` defines it, each
//! headline class is declared against 100 positives, and a count that disagrees with the
//! held-out report, an unpinned report, an edited file or an output outside a held-out path is
//! refused with nothing written.

use super::*;
use std::path::PathBuf;

fn line(
    task: &str,
    split: &str,
    sonnet: Option<(&str, &str)>,
    flags: (bool, bool),
    extra: Value,
) -> Value {
    let mut readers = vec![json!({"model": "claude-haiku-5-5", "tier": "haiku",
                                  "source": "teacher_store", "slots": {"role_fit": "partial_fit"}})];
    if let Some((slot, v)) = sonnet {
        readers.push(json!({"model": "claude-sonnet-5-5", "tier": "sonnet",
                            "source": "teacher_store", "slots": {slot: v}}));
    }
    let mut l = json!({"task": task, "split": split, "uniform_sample": flags.0, "in_b1": flags.1,
                       "readers": readers, "stratum": ""});
    for (k, v) in extra.as_object().unwrap() {
        l[k] = v.clone();
    }
    l
}

struct Held {
    root: PathBuf,
    pin: String,
}

impl Held {
    fn new(name: &str, files: &[(&str, Vec<Value>)], tamper_counts: bool) -> Held {
        let root = std::env::temp_dir().join(format!("qd-job-dec-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("heldout").join("pairs");
        std::fs::create_dir_all(dir.join("kb_match")).unwrap();
        let mut manifest = serde_json::Map::new();
        let mut reference: BTreeMap<String, u64> = BTreeMap::new();
        for (rel, lines) in files {
            let body: String = lines.iter().map(|l| l.to_string() + "\n").collect();
            std::fs::write(dir.join(rel), &body).unwrap();
            manifest.insert(
                (*rel).to_owned(),
                json!({"sha256": sha256_hex(body.as_bytes())}),
            );
            for l in lines {
                let task = l["task"].as_str().unwrap();
                let key = if task == JD_TASK {
                    "uniform_sample"
                } else {
                    "in_b1"
                };
                if l[key] != true {
                    continue;
                }
                if let Some(slots) = sonnet_slots(l) {
                    for (slot, v) in slots {
                        *reference
                            .entry(format!(
                                "{task}:{}:{slot}:{}",
                                l["split"].as_str().unwrap(),
                                v.as_str().unwrap()
                            ))
                            .or_default() += 1;
                    }
                }
            }
        }
        if tamper_counts {
            *reference.values_mut().next().unwrap() += 1;
        }
        let report = json!({"format": "qd-job-pairs.v2", "files": manifest,
                            "sonnet_reference_class_counts": reference})
        .to_string();
        std::fs::write(dir.join("report.json"), &report).unwrap();
        Held {
            root,
            pin: sha256_hex(report.as_bytes()),
        }
    }

    fn run(&self, out: &str, pin: &str) -> (Result<String, String>, PathBuf) {
        let out_dir = self.root.join(out);
        let got = run(&Inputs {
            heldout_pairs_dir: &self.root.join("heldout").join("pairs"),
            heldout_report_sha256: pin,
            out_dir: &out_dir,
        });
        (got, out_dir)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let p = self.root.join("heldout").join("dec").join("report.json");
        let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// 100 uniform test_time role_fit `strong_fit` readings (60 known, 40 new employer; 30 in B1),
/// 5 more that are not uniform, a test_employer reading, and kb_match lines by eligibility.
fn standard() -> Vec<(&'static str, Vec<Value>)> {
    let mut tt = Vec::new();
    for i in 0..100 {
        let stratum = if i < 60 {
            "known_employer"
        } else {
            "new_employer"
        };
        tt.push(line(
            JD_TASK,
            "test_time",
            Some(("role_fit", "strong_fit")),
            (true, i < 30),
            json!({"stratum": stratum}),
        ));
    }
    for _ in 0..5 {
        tt.push(line(
            JD_TASK,
            "test_time",
            Some(("role_fit", "strong_fit")),
            (false, false),
            json!({"stratum": "new_employer"}),
        ));
    }
    tt.push(line(
        JD_TASK,
        "test_time",
        None,
        (true, false),
        json!({"stratum": "new_employer"}),
    ));
    let te = vec![line(
        JD_TASK,
        "test_employer",
        Some(("sponsorship", "no_sponsorship")),
        (true, false),
        json!({}),
    )];
    let kb_tt = vec![
        line(
            KB_TASK,
            "test_time",
            Some((KB_SLOT, "core")),
            (false, true),
            json!({"production_eligible": true}),
        ),
        line(
            KB_TASK,
            "test_time",
            Some((KB_SLOT, "unrelated")),
            (false, true),
            json!({"production_eligible": false}),
        ),
        line(
            KB_TASK,
            "test_time",
            Some((KB_SLOT, "core")),
            (false, false),
            json!({"production_eligible": null}),
        ),
    ];
    let kb_te = vec![line(
        KB_TASK,
        "test_employer",
        Some((KB_SLOT, "core")),
        (false, true),
        json!({"production_eligible": null}),
    )];
    vec![
        ("test_time.jsonl", tt),
        ("test_employer.jsonl", te),
        ("kb_match/test_time.jsonl", kb_tt),
        ("kb_match/test_employer.jsonl", kb_te),
    ]
}

#[test]
fn the_reference_is_counted_per_cell_and_each_headline_class_declared_against_100() {
    let h = Held::new("count", &standard(), false);
    let (got, out) = h.run("heldout/dec", &h.pin);
    let summary = got.unwrap();
    assert!(summary.contains("1 decidable headline cells"), "{summary}");
    let rep: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("report.json")).unwrap()).unwrap();
    let jd = &rep["counts"][JD_TASK];
    assert_eq!(
        jd["test_time"]["role_fit"]["strong_fit"], 100,
        "non-uniform lines are not counted"
    );
    assert_eq!(jd["test_time/known_employer"]["role_fit"]["strong_fit"], 60);
    assert_eq!(jd["test_time/new_employer"]["role_fit"]["strong_fit"], 40);
    assert_eq!(jd["b1/test_time"]["role_fit"]["strong_fit"], 30);
    assert_eq!(jd["test_employer"]["sponsorship"]["no_sponsorship"], 1);
    let dec = &rep["declarations"][JD_TASK];
    assert_eq!(
        dec["test_time"]["role_fit:strong_fit"],
        json!({"n": 100, "decidable": true})
    );
    assert_eq!(
        dec["test_time/known_employer"]["role_fit:strong_fit"],
        json!({"n": 60, "decidable": false})
    );
    assert_eq!(
        dec["test_time"]["sponsorship:no_sponsorship"],
        json!({"n": 0, "decidable": false})
    );
    let kb = &rep["counts"][KB_TASK];
    assert_eq!(
        kb["test_time"][KB_SLOT]["core"], 1,
        "a kb line off B1 is not counted"
    );
    assert_eq!(kb["test_time/eligible"][KB_SLOT]["core"], 1);
    assert_eq!(kb["test_time/not_eligible"][KB_SLOT]["unrelated"], 1);
    assert_eq!(kb["test_employer/eligibility_unknown"][KB_SLOT]["core"], 1);
    assert_eq!(
        rep["declarations"][KB_TASK]["test_time"]["kb_match:core"]["decidable"],
        false
    );
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(out.join("report.json"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o444);
}

#[test]
fn a_count_that_disagrees_with_the_report_or_an_unpinned_input_is_refused() {
    let h = Held::new("tamper", &standard(), true);
    let err = h.run("heldout/dec", &h.pin).0.unwrap_err();
    assert!(err.contains("differ from the held-out report"), "{err}");
    let h = Held::new("pins", &standard(), false);
    let err = h.run("heldout/dec", &"0".repeat(64)).0.unwrap_err();
    assert!(err.contains("not the pinned"), "{err}");
    let err = h.run("plain-out", &h.pin).0.unwrap_err();
    assert!(err.contains("--out-dir"), "{err}");
    let te = h
        .root
        .join("heldout")
        .join("pairs")
        .join("test_employer.jsonl");
    std::fs::write(&te, "{}\n").unwrap();
    let err = h.run("heldout/dec", &h.pin).0.unwrap_err();
    assert!(err.contains("not the report's"), "{err}");
    assert!(!h.root.join("heldout").join("dec").exists());
    assert!(!h.root.join("plain-out").exists());
}

#[test]
fn kb_match_promotion_gate_blocks_until_local_synthetic_augmentation_reaches_min_positives() {
    // Reproduce the ledger/job-model-j3-2026-11-12.jsonl undecidable counts:
    // test_employer: core=2, unrelated=43; test_time: core=14, unrelated=411.
    let mut kb_te = Vec::new();
    for _ in 0..2 {
        kb_te.push(line(
            KB_TASK,
            "test_employer",
            Some((KB_SLOT, "core")),
            (false, true),
            json!({"production_eligible": true}),
        ));
    }
    for _ in 0..43 {
        kb_te.push(line(
            KB_TASK,
            "test_employer",
            Some((KB_SLOT, "unrelated")),
            (false, true),
            json!({"production_eligible": false}),
        ));
    }
    let mut kb_tt = Vec::new();
    for _ in 0..14 {
        kb_tt.push(line(
            KB_TASK,
            "test_time",
            Some((KB_SLOT, "core")),
            (false, true),
            json!({"production_eligible": true}),
        ));
    }
    for _ in 0..411 {
        kb_tt.push(line(
            KB_TASK,
            "test_time",
            Some((KB_SLOT, "unrelated")),
            (false, true),
            json!({"production_eligible": false}),
        ));
    }

    let before_files = vec![
        ("test_time.jsonl", vec![]),
        ("test_employer.jsonl", vec![]),
        ("kb_match/test_time.jsonl", kb_tt.clone()),
        ("kb_match/test_employer.jsonl", kb_te.clone()),
    ];
    let h_before = Held::new("kb-gate-before", &before_files, false);
    let (res_before, out_before) = h_before.run("heldout/dec", &h_before.pin);
    res_before.unwrap();
    let rep_before: Value =
        serde_json::from_str(&std::fs::read_to_string(out_before.join("report.json")).unwrap())
            .unwrap();
    assert_eq!(rep_before["kb_match_promotion"]["promotable"], false);
    let err = check_kb_match_promotion_gate(&rep_before["declarations"]).unwrap_err();
    assert!(err.contains("test_employer kb_match:core: n=2"), "{err}");
    assert!(
        err.contains("test_employer kb_match:unrelated: n=43"),
        "{err}"
    );
    assert!(err.contains("test_time kb_match:core: n=14"), "{err}");

    // Apply deterministic local/synthetic augmentation (zero paid cloud API calls).
    let added_te = augment_kb_match_strata(&mut kb_te, "test_employer", MIN_POSITIVES).unwrap();
    let added_tt = augment_kb_match_strata(&mut kb_tt, "test_time", MIN_POSITIVES).unwrap();
    assert_eq!(added_te.len(), (100 - 2) + (100 - 43));
    assert_eq!(added_tt.len(), 100 - 14);
    assert!(added_te.iter().all(|r| {
        r["synthetic_augmentation"] == true
            && r["augmentation_cost_usd"] == 0.0
            && r["employer_key"]
                .as_str()
                .unwrap()
                .starts_with("synth-heldout-employer-")
    }));
    assert!(added_tt.iter().all(|r| {
        r["synthetic_augmentation"] == true
            && r["augmentation_cost_usd"] == 0.0
            && r["observed_at"].as_str().unwrap().starts_with("2027-01-")
    }));

    let after_files = vec![
        ("test_time.jsonl", vec![]),
        ("test_employer.jsonl", vec![]),
        ("kb_match/test_time.jsonl", kb_tt),
        ("kb_match/test_employer.jsonl", kb_te),
    ];
    let h_after = Held::new("kb-gate-after", &after_files, false);
    let (res_after, out_after) = h_after.run("heldout/dec", &h_after.pin);
    res_after.unwrap();
    let rep_after: Value =
        serde_json::from_str(&std::fs::read_to_string(out_after.join("report.json")).unwrap())
            .unwrap();
    assert_eq!(rep_after["kb_match_promotion"]["promotable"], true);
    assert_eq!(
        rep_after["declarations"][KB_TASK]["test_employer"]["kb_match:core"],
        json!({"n": 100, "decidable": true})
    );
    assert_eq!(
        rep_after["declarations"][KB_TASK]["test_employer"]["kb_match:unrelated"],
        json!({"n": 100, "decidable": true})
    );
    assert_eq!(
        rep_after["declarations"][KB_TASK]["test_time"]["kb_match:core"],
        json!({"n": 100, "decidable": true})
    );
    assert_eq!(
        rep_after["declarations"][KB_TASK]["test_time"]["kb_match:unrelated"],
        json!({"n": 411, "decidable": true})
    );
    let gate = check_kb_match_promotion_gate(&rep_after["declarations"]).unwrap();
    assert!(gate.promotable);
    assert!(gate.blocking_reasons.is_empty());
}
