//! [qd_metal::quant_gate]: the D3 quantisation gate (Fable ruling 2026-12-04, D3) over arms the
//! letter-logits harness writes. CPU only, synthetic rows only; no snapshot, no GPU, no held-out row.
#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qd_metal::letter_rows::{self, Arm, GoldRow, LetterRow, read_arm, read_gold, write_arm};
use qd_metal::quant_gate::{
    Bound, GateSpec, Measured, POOLED, SeedArms, Verdict, arm_ece, evaluate, parse_spec,
};
use serde_json::{Value, json};

const ROLE: &str = "career.jd_role_fit";
const WORK: &str = "career.jd_work_mode";
/// The window the fixture arms are scored at and the fixture registrations register (eval and
/// serve), ruling R8's 4,096.
const WINDOW: u64 = 4096;

/// A registration fixing the eval and serve windows (`window.<path>.tokens`), as
/// [`qd_runtime::window::Window::from_registration`] reads them.
fn window_reg(eval: u64, serve: u64) -> Value {
    json!({"window": {"train": {"tokens": 2048}, "eval": {"tokens": eval},
                      "serve": {"tokens": serve}}})
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("qd-metal-quant-gate-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn sha_hex(bytes: &[u8]) -> String {
    qd_runtime::hex(&qd_runtime::sha256(bytes))
}

/// A gate rows file (the eval row keys plus `source` and `label`), written and pinned.
fn gold_file(dir: &Path, slots: &[&str], labels: &[usize], k: usize) -> (PathBuf, String) {
    let mut body = String::new();
    for (i, (slot, label)) in slots.iter().zip(labels).enumerate() {
        let letters: Vec<u32> = (0..k as u32).map(|x| 30 + x).collect();
        body.push_str(
            &json!({"i": i, "slot": slot, "ids": [1, 2, 3], "k": k, "letters": letters,
                    "source": "synthetic", "label": label})
            .to_string(),
        );
        body.push('\n');
    }
    let path = dir.join("gate-rows.jsonl");
    std::fs::write(&path, &body).unwrap();
    (path, sha_hex(body.as_bytes()))
}

fn letter_rows_of(gold: &[GoldRow]) -> Vec<LetterRow> {
    gold.iter()
        .map(|g| LetterRow {
            i: g.i,
            slot: g.slot.clone(),
            ids: vec![1, 2, 3],
            k: g.k,
            letters: (0..g.k as u32).map(|x| 30 + x).collect(),
        })
        .collect()
}

/// Write one arm as the harness would (the index carries the rows pin, the readout and the
/// model pin) and read it back through `read_arm` with its logits pin.
fn arm(
    dir: &Path,
    name: &str,
    gold: &[GoldRow],
    rows_sha: &str,
    model: &str,
    readout: &str,
    logits: &[Vec<f32>],
) -> Arm {
    let extra = json!({"rows_sha256": rows_sha, "readout_id": readout, "model_sha256": model,
                       "window": WINDOW});
    let sha = write_arm(dir, name, "val", &letter_rows_of(gold), logits, &extra).unwrap();
    read_arm(
        &dir.join(format!("{name}.index.json")),
        &dir.join(format!("{name}.logits.f32")),
        Some(&sha),
    )
    .unwrap()
}

fn spec(flip: Bound, ece: Bound) -> GateSpec {
    GateSpec {
        readout: "letters".into(),
        window: WINDOW,
        precisions: vec!["q8".into(), "q4".into()],
        flip_rate: flip,
        ece_difference: ece,
    }
}

fn measured() -> Option<Measured> {
    Some(Measured {
        peak_footprint_bytes: 3_000_000_000,
        latency: json!({"n": 40, "p50_ms": 200.0, "p90_ms": 300.0, "p99_ms": 400.0}),
    })
}

/// 40 rows, 20 role_fit then 20 work_mode, k 2, every label 0. Every bf16 seed prefers option 0
/// except on its own seeded rows; a quantised arm is its seed's bf16 arm with `flips` rows swapped.
struct Fixture {
    dir: PathBuf,
    gold: Vec<GoldRow>,
    rows_sha: String,
}

fn fixture(name: &str) -> Fixture {
    let dir = scratch(name);
    let slots: Vec<&str> = (0..40).map(|i| if i < 20 { ROLE } else { WORK }).collect();
    let (path, rows_sha) = gold_file(&dir, &slots, &[0; 40], 2);
    let gold = read_gold(&path, &rows_sha).unwrap();
    Fixture {
        dir,
        gold,
        rows_sha,
    }
}

fn base_logits(swapped: &[usize]) -> Vec<Vec<f32>> {
    (0..40)
        .map(|i| {
            if swapped.contains(&i) {
                vec![0.0, 2.0]
            } else {
                vec![2.0, 0.0]
            }
        })
        .collect()
}

fn swap_rows(l: &[Vec<f32>], rows: &[usize]) -> Vec<Vec<f32>> {
    l.iter()
        .enumerate()
        .map(|(i, r)| {
            if rows.contains(&i) {
                vec![r[1], r[0]]
            } else {
                r.clone()
            }
        })
        .collect()
}

/// Seeds 6, 7, 8: seed 7 differs from 6 on row 0 (role_fit), seed 8 on rows 20 and 21
/// (work_mode). Floor flip rates: role_fit 1/20, work_mode 2/20, pooled 3/40 (the 7-8 pair).
fn seeds(f: &Fixture, quant_flips: &[(&str, Vec<usize>)], with_measured: bool) -> Vec<SeedArms> {
    let own: [(u64, Vec<usize>); 3] = [(6, vec![]), (7, vec![0]), (8, vec![20, 21])];
    own.iter()
        .map(|(seed, swapped)| {
            let bl = base_logits(swapped);
            let bf16 = arm(
                &f.dir,
                &format!("bf16-s{seed}"),
                &f.gold,
                &f.rows_sha,
                &format!("{seed:0>64}"),
                "letters",
                &bl,
            );
            let mut quant = BTreeMap::new();
            let mut meas = BTreeMap::new();
            for (p, rows) in quant_flips {
                let ql = swap_rows(&bl, rows);
                let model = format!("{}{seed:0>63}", if *p == "q8" { '8' } else { '4' });
                quant.insert(
                    (*p).to_string(),
                    arm(
                        &f.dir,
                        &format!("{p}-s{seed}"),
                        &f.gold,
                        &f.rows_sha,
                        &model,
                        "letters",
                        &ql,
                    ),
                );
                meas.insert(
                    (*p).to_string(),
                    if with_measured { measured() } else { None },
                );
            }
            SeedArms {
                seed: *seed,
                bf16,
                quant,
                temperature: None,
                measured: meas,
            }
        })
        .collect()
}

fn scope<'a>(v: &'a Value, precision: &str, scope: &str) -> &'a Value {
    &v["precisions"][precision]["scopes"][scope]
}

#[test]
fn a_seeded_flip_fixture_reports_its_flip_counts_exactly_and_fails() {
    let f = fixture("seeded");
    // q8: one work_mode flip per seed (inside the floor); q4: three role_fit and one work_mode.
    let s = seeds(&f, &[("q8", vec![22]), ("q4", vec![2, 3, 4, 23])], true);
    let loose_ece = Bound {
        floor_multiple: 1.0,
        plus: 1.0,
    };
    let r = evaluate(
        &spec(
            Bound {
                floor_multiple: 1.0,
                plus: 0.0,
            },
            loose_ece,
        ),
        &f.rows_sha,
        &f.gold,
        &s,
    )
    .unwrap();
    assert_eq!(r.verdict, Verdict::OutsideBound);
    let v = r.to_json();
    assert_eq!(scope(&v, "q4", ROLE)["flips"], json!([3, 3, 3]));
    assert_eq!(scope(&v, "q4", WORK)["flips"], json!([1, 1, 1]));
    assert_eq!(scope(&v, "q4", POOLED)["flips"], json!([4, 4, 4]));
    assert_eq!(scope(&v, "q4", POOLED)["n"], json!(40));
    assert_eq!(scope(&v, "q4", ROLE)["flip_rate_max"], json!(0.15));
    assert_eq!(scope(&v, "q4", ROLE)["flip_within"], json!(false));
    assert_eq!(scope(&v, "q4", POOLED)["flip_within"], json!(false));
    assert_eq!(scope(&v, "q4", WORK)["flip_within"], json!(true));
    assert_eq!(scope(&v, "q8", WORK)["flips"], json!([1, 1, 1]));
    assert_eq!(scope(&v, "q8", ROLE)["flips"], json!([0, 0, 0]));
    for sc in [ROLE, WORK, POOLED] {
        assert_eq!(scope(&v, "q8", sc)["flip_within"], json!(true), "{sc}");
    }
    assert_eq!(v["noise_floor"]["flip_rate"][ROLE], json!(0.05));
    assert_eq!(v["noise_floor"]["flip_rate"][WORK], json!(0.1));
    assert_eq!(v["noise_floor"]["flip_rate"][POOLED], json!(0.075));
}

#[test]
fn flips_inside_the_floor_are_within_the_bound() {
    let f = fixture("within");
    let s = seeds(&f, &[("q8", vec![22]), ("q4", vec![5])], true);
    let r = evaluate(
        &spec(
            Bound {
                floor_multiple: 1.0,
                plus: 0.0,
            },
            Bound {
                floor_multiple: 1.0,
                plus: 1.0,
            },
        ),
        &f.rows_sha,
        &f.gold,
        &s,
    )
    .unwrap();
    assert_eq!(r.verdict, Verdict::WithinBound, "{}", r.to_json());
    assert!(r.reasons.is_empty());
}

#[test]
fn a_tight_ece_bound_fails_on_ece_alone() {
    let f = fixture("ece-tight");
    // q4 flips one role_fit row: inside the flip floor, but it moves that slot's ECE.
    let s = seeds(&f, &[("q8", vec![]), ("q4", vec![5])], true);
    let r = evaluate(
        &spec(
            Bound {
                floor_multiple: 1.0,
                plus: 0.0,
            },
            Bound {
                floor_multiple: 0.0,
                plus: 0.0,
            },
        ),
        &f.rows_sha,
        &f.gold,
        &s,
    )
    .unwrap();
    assert_eq!(r.verdict, Verdict::OutsideBound);
    let v = r.to_json();
    assert_eq!(scope(&v, "q4", ROLE)["flip_within"], json!(true));
    assert_eq!(scope(&v, "q4", ROLE)["ece_within"], json!(false));
    assert_eq!(scope(&v, "q8", ROLE)["ece_within"], json!(true));
}

#[test]
fn without_measured_peak_and_latency_rows_there_is_no_admission_verdict() {
    let f = fixture("unmeasured");
    let s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], false);
    let r = evaluate(
        &spec(
            Bound {
                floor_multiple: 1.0,
                plus: 0.0,
            },
            Bound {
                floor_multiple: 1.0,
                plus: 1.0,
            },
        ),
        &f.rows_sha,
        &f.gold,
        &s,
    )
    .unwrap();
    assert_eq!(r.verdict, Verdict::NotRun);
    assert!(
        r.reasons.iter().any(|x| x.contains("peak")),
        "{:?}",
        r.reasons
    );
}

fn ok_spec() -> GateSpec {
    spec(
        Bound {
            floor_multiple: 1.0,
            plus: 0.0,
        },
        Bound {
            floor_multiple: 1.0,
            plus: 0.0,
        },
    )
}

#[test]
fn fewer_than_three_seeds_is_refused_for_want_of_a_noise_floor() {
    let f = fixture("two-seeds");
    let mut s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    s.pop();
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("noise floor"), "{err}");
    assert!(evaluate(&ok_spec(), &f.rows_sha, &f.gold, &[]).is_err());
}

#[test]
fn a_repeated_bf16_arm_is_refused_since_it_would_make_a_zero_floor() {
    let f = fixture("dup-seed");
    let mut s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    s[2].bf16 = s[1].bf16.clone();
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("distinct"), "{err}");
    let g = fixture("dup-seed-id");
    let mut s = seeds(&g, &[("q8", vec![]), ("q4", vec![])], true);
    s[2].seed = 7;
    assert!(
        evaluate(&ok_spec(), &g.rows_sha, &g.gold, &s)
            .unwrap_err()
            .contains("seed")
    );
}

#[test]
fn an_arm_scored_on_other_rows_is_refused() {
    let f = fixture("other-rows");
    let mut s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    let other = "e".repeat(64);
    let bl = base_logits(&[]);
    s[0].quant.insert(
        "q4".into(),
        arm(
            &f.dir,
            "q4-other",
            &f.gold,
            &other,
            &"9".repeat(64),
            "letters",
            &bl,
        ),
    );
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("rows"), "{err}");
}

#[test]
fn an_arm_with_another_row_count_is_refused() {
    let f = fixture("other-n");
    let mut s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    let short = &f.gold[..39];
    let bl = base_logits(&[]);
    s[1].quant.insert(
        "q8".into(),
        arm(
            &f.dir,
            "q8-short",
            short,
            &f.rows_sha,
            &"9".repeat(64),
            "letters",
            &bl[..39],
        ),
    );
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("39") && err.contains("40"), "{err}");
}

#[test]
fn an_arm_under_another_readout_is_refused() {
    let f = fixture("readout");
    let mut s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    let bl = base_logits(&[]);
    s[0].quant.insert(
        "q8".into(),
        arm(
            &f.dir,
            "q8-d17",
            &f.gold,
            &f.rows_sha,
            &"9".repeat(64),
            "d17",
            &bl,
        ),
    );
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("readout"), "{err}");
}

#[test]
fn a_quantised_arm_carrying_its_seeds_bf16_model_pin_is_refused() {
    let f = fixture("dense-standin");
    let mut s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    let bl = base_logits(&[]);
    let pin = format!("{:0>64}", 6);
    s[0].quant.insert(
        "q4".into(),
        arm(
            &f.dir,
            "q4-dense",
            &f.gold,
            &f.rows_sha,
            &pin,
            "letters",
            &bl,
        ),
    );
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("model"), "{err}");
}

#[test]
fn a_missing_or_extra_precision_is_refused() {
    let f = fixture("precisions");
    let s = seeds(&f, &[("q8", vec![])], true);
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("q4"), "{err}");
}

/// Hand-worked: one slot, three rows, k 2. Softmax top-1 probabilities 0.75 (label 0, right),
/// 0.5 (argmax 0, label 1, wrong) and 0.9 (right). Fifteen equal-mass bins over three rows put
/// each row in a bin of its own, so ECE = (|1 - 0.75| + |0 - 0.5| + |1 - 0.9|) / 3 = 0.85 / 3.
/// At temperature 2 the probabilities are sqrt(3) / (sqrt(3) + 1), 0.5 and 0.75:
/// ECE = (0.5 + (1 - 0.6339746) + 0.25) / 3.
#[test]
fn ece_matches_a_hand_worked_fixture() {
    let dir = scratch("ece-hand");
    let (path, sha) = gold_file(&dir, &[ROLE, ROLE, ROLE], &[0, 1, 0], 2);
    let gold = read_gold(&path, &sha).unwrap();
    let l = vec![vec![3f32.ln(), 0.0], vec![0.0, 0.0], vec![9f32.ln(), 0.0]];
    let a = arm(&dir, "bf16", &gold, &sha, &"1".repeat(64), "letters", &l);
    let raw = arm_ece(&a, &gold, None).unwrap();
    assert!((raw.per_slot[ROLE] - 0.85 / 3.0).abs() < 1e-6, "{raw:?}");
    assert!((raw.pooled - 0.85 / 3.0).abs() < 1e-6, "{raw:?}");
    let t = BTreeMap::from([(ROLE.to_string(), 2.0)]);
    let scaled = arm_ece(&a, &gold, Some(&t)).unwrap();
    let p = 3f64.sqrt() / (3f64.sqrt() + 1.0);
    assert!(
        (scaled.pooled - (0.5 + (1.0 - p) + 0.25) / 3.0).abs() < 1e-6,
        "{scaled:?}"
    );
    let missing = BTreeMap::from([(WORK.to_string(), 2.0)]);
    assert!(arm_ece(&a, &gold, Some(&missing)).is_err());
    let bad = BTreeMap::from([(ROLE.to_string(), 0.0)]);
    assert!(arm_ece(&a, &gold, Some(&bad)).is_err());
}

#[test]
fn a_label_outside_the_arms_options_is_refused() {
    let dir = scratch("label-k");
    let (path, sha) = gold_file(&dir, &[ROLE, ROLE], &[0, 2], 2);
    let gold = read_gold(&path, &sha).unwrap();
    let a = arm(
        &dir,
        "bf16",
        &gold,
        &sha,
        &"1".repeat(64),
        "letters",
        &[vec![1.0, 0.0], vec![0.0, 1.0]],
    );
    assert!(arm_ece(&a, &gold, None).unwrap_err().contains("label"));
}

#[test]
fn eval_rows_without_labels_are_not_gold() {
    let dir = scratch("no-label");
    let body =
        json!({"i": 0, "slot": ROLE, "ids": [1], "k": 2, "letters": [30, 31]}).to_string() + "\n";
    let path = dir.join("eval.jsonl");
    std::fs::write(&path, &body).unwrap();
    assert!(
        read_gold(&path, &sha_hex(body.as_bytes()))
            .unwrap_err()
            .contains("label")
    );
    assert!(read_gold(&path, &"0".repeat(64)).is_err());
}

#[test]
fn the_registration_block_is_read_strictly() {
    let reg = window_reg(WINDOW, WINDOW);
    let good = json!({
        "format": "qd-d3-quant-gate.v1",
        "readout": "letters",
        "precisions": ["q8", "q4"],
        "flip_rate": {"floor_multiple": 1.0, "plus": 0.0},
        "ece_difference": {"floor_multiple": 1.0, "plus": 0.005},
    });
    let s = parse_spec(&good, &reg).unwrap();
    assert_eq!(
        s.ece_difference,
        Bound {
            floor_multiple: 1.0,
            plus: 0.005
        }
    );
    assert_eq!(s.precisions, vec!["q8".to_string(), "q4".to_string()]);
    // The 2026-10 `d3_gate` block's bars mean something else; it is not read as this one.
    let old =
        json!({"argmax_agreement_min": 0.99, "mean_abs_delta_logp_max": 0.02, "min_prompts": 500});
    assert!(parse_spec(&old, &reg).is_err());
    for (key, bad) in [
        ("format", json!("d3_gate")),
        ("readout", json!("")),
        ("precisions", json!([])),
        ("precisions", json!(["q8", "q8"])),
        ("precisions", json!(["q2"])),
        ("flip_rate", json!({"floor_multiple": -1.0, "plus": 0.0})),
        ("flip_rate", json!({"floor_multiple": 1.0})),
        (
            "ece_difference",
            json!({"floor_multiple": 1.0, "plus": 0.0, "extra": 1}),
        ),
    ] {
        let mut v = good.clone();
        v[key] = bad;
        assert!(parse_spec(&v, &reg).is_err(), "{key}");
    }
    let mut extra = good.clone();
    extra["bound_fitted_later"] = json!(true);
    assert!(parse_spec(&extra, &reg).is_err());
}

#[test]
fn the_gate_reuses_letter_rows_compare_for_its_flips() {
    // The flip count of a pair is compare_arms' argmax disagreement count: one comparator.
    let f = fixture("one-comparator");
    let s = seeds(&f, &[("q8", vec![1, 2]), ("q4", vec![])], true);
    let pr = letter_rows::compare_arms(&s[0].quant["q8"], &s[0].bf16).unwrap();
    assert_eq!(pr.overall.n - pr.overall.argmax_agree, 2);
}

// --- the binary, end to end -------------------------------------------------------------------

fn manifest(f: &Fixture, s: &[SeedArms], measured_files: bool) -> PathBuf {
    manifest_with(f, s, measured_files, |_| {})
}

/// The arms manifest, each quantised arm with its own run summary (the harness's stdout: its
/// `arms` map names the arm's logits pin) and `time -l` output; `tweak` edits it before it is
/// written.
fn manifest_with(
    f: &Fixture,
    s: &[SeedArms],
    measured_files: bool,
    tweak: impl Fn(&mut Value),
) -> PathBuf {
    let time_l = f.dir.join("time-l.txt");
    std::fs::write(&time_l, "  1.0 real\n  2147483648  peak memory footprint\n").unwrap();
    let summary_of = |name: &str, a: &Arm| {
        let p = f.dir.join(format!("summary-{name}.json"));
        std::fs::write(
            &p,
            json!({"served_latency": {"n": 40, "p50_ms": 210.0, "p99_ms": 400.0},
                   "arms": {name: a.logits_sha256}})
            .to_string(),
        )
        .unwrap();
        p
    };
    let seeds: Vec<Value> = s
        .iter()
        .map(|sa| {
            let mut arms = serde_json::Map::new();
            let entry = |name: &str, a: &Arm, q: bool| {
                let mut e = json!({
                    "index": f.dir.join(format!("{name}.index.json")).display().to_string(),
                    "logits": f.dir.join(format!("{name}.logits.f32")).display().to_string(),
                    "logits_sha256": a.logits_sha256,
                });
                if q && measured_files {
                    e["run_summary"] = json!(summary_of(name, a).display().to_string());
                    e["time_l"] = json!(time_l.display().to_string());
                }
                e
            };
            arms.insert(
                "bf16".into(),
                entry(&format!("bf16-s{}", sa.seed), &sa.bf16, false),
            );
            for (p, a) in &sa.quant {
                arms.insert(p.clone(), entry(&format!("{p}-s{}", sa.seed), a, true));
            }
            json!({"seed": sa.seed, "temperature": null, "arms": arms})
        })
        .collect();
    let mut m = json!({
        "format": "qd-metal-quant-gate-arms.v1",
        "rows": {"path": f.dir.join("gate-rows.jsonl").display().to_string(), "sha256": f.rows_sha},
        "seeds": seeds,
    });
    tweak(&mut m);
    let p = f.dir.join(format!("arms-{measured_files}.json"));
    let _ = std::fs::remove_file(&p);
    std::fs::write(&p, m.to_string()).unwrap();
    p
}

fn registration(f: &Fixture, block: Option<Value>) -> (PathBuf, String) {
    registration_at(f, block, WINDOW, WINDOW)
}

/// A fixture registration whose eval and serve windows are `eval` and `serve`.
fn registration_at(f: &Fixture, block: Option<Value>, eval: u64, serve: u64) -> (PathBuf, String) {
    let mut reg = window_reg(eval, serve);
    reg["format"] = json!("synthetic-registration");
    reg["name"] = json!("lane-i-fixture");
    if let Some(b) = block {
        reg["d3_quant_gate"] = b;
    }
    let body = reg.to_string();
    let p = f.dir.join("registration.json");
    std::fs::write(&p, &body).unwrap();
    (p, sha_hex(body.as_bytes()))
}

fn gate_block(flip_plus: f64, ece_plus: f64) -> Value {
    json!({
        "format": "qd-d3-quant-gate.v1",
        "readout": "letters",
        "precisions": ["q8", "q4"],
        "flip_rate": {"floor_multiple": 1.0, "plus": flip_plus},
        "ece_difference": {"floor_multiple": 1.0, "plus": ece_plus},
    })
}

fn run_gate(reg: &Path, reg_sha: &str, arms: &Path) -> (i32, Value, String) {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_qd-metal-quant-gate"))
        .args([
            "--registration",
            &reg.display().to_string(),
            "--registration-sha256",
            reg_sha,
        ])
        .args([
            "--gate-block",
            "/d3_quant_gate",
            "--arms",
            &arms.display().to_string(),
        ])
        .output()
        .unwrap();
    let v = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    (
        out.status.code().unwrap(),
        v,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn the_binary_fails_a_seeded_flip_fixture_with_exit_1_and_exact_counts() {
    let f = fixture("bin-seeded");
    let s = seeds(&f, &[("q8", vec![22]), ("q4", vec![2, 3, 4, 23])], true);
    let arms = manifest(&f, &s, true);
    let (reg, sha) = registration(&f, Some(gate_block(0.0, 1.0)));
    let (code, v, err) = run_gate(&reg, &sha, &arms);
    assert_eq!(code, 1, "{err}");
    assert_eq!(v["verdict"], json!("outside_bound"));
    assert_eq!(scope(&v, "q4", ROLE)["flips"], json!([3, 3, 3]));
    assert_eq!(scope(&v, "q4", POOLED)["flips"], json!([4, 4, 4]));
    assert_eq!(
        v["precisions"]["q4"]["measured"][0]["peak_footprint_bytes"],
        json!(2_147_483_648u64)
    );
    assert_eq!(v["n_rows"], json!(40));
}

#[test]
fn the_binary_reads_within_bound_with_exit_0_and_not_run_with_exit_3() {
    let f = fixture("bin-within");
    let s = seeds(&f, &[("q8", vec![22]), ("q4", vec![5])], true);
    let (reg, sha) = registration(&f, Some(gate_block(0.0, 1.0)));
    let (code, v, err) = run_gate(&reg, &sha, &manifest(&f, &s, true));
    assert_eq!(code, 0, "{err} {v}");
    assert_eq!(v["verdict"], json!("within_bound"));
    let (code, v, err) = run_gate(&reg, &sha, &manifest(&f, &s, false));
    assert_eq!(code, 3, "{err} {v}");
    assert_eq!(v["verdict"], json!("not_run"));
}

#[test]
fn the_binary_refuses_with_exit_2_without_a_registered_bound_or_a_noise_floor() {
    let f = fixture("bin-refuse");
    let s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    let arms = manifest(&f, &s, true);
    let (reg, sha) = registration(&f, None);
    let (code, v, err) = run_gate(&reg, &sha, &arms);
    assert_eq!(code, 2);
    assert_eq!(v, Value::Null);
    assert!(err.contains("gate block"), "{err}");
    let (reg, sha) = registration(&f, Some(gate_block(0.0, 0.0)));
    let (code, _, err) = run_gate(&reg, &"0".repeat(64), &arms);
    assert_eq!(code, 2);
    assert!(err.contains("sha256"), "{err}");
    // Two seeds: no noise floor, no verdict.
    let two = manifest(&f, &s[..2], true);
    let (code, v, err) = run_gate(&reg, &sha, &two);
    assert_eq!(code, 2);
    assert_eq!(v, Value::Null);
    assert!(err.contains("noise floor"), "{err}");
}

// --- ruling R8: the scoring window is registered, and arms at another window are refused --------

/// An arm like the fixture's, scored at another window.
fn arm_at_window(f: &Fixture, name: &str, model: &str, window: Value) -> Arm {
    let extra = json!({"rows_sha256": f.rows_sha, "readout_id": "letters", "model_sha256": model,
                       "window": window});
    let sha = write_arm(
        &f.dir,
        name,
        "val",
        &letter_rows_of(&f.gold),
        &base_logits(&[]),
        &extra,
    )
    .unwrap();
    read_arm(
        &f.dir.join(format!("{name}.index.json")),
        &f.dir.join(format!("{name}.logits.f32")),
        Some(&sha),
    )
    .unwrap()
}

#[test]
fn an_arm_scored_at_another_window_is_refused() {
    let f = fixture("window-other");
    let mut s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    s[1].quant.insert(
        "q4".into(),
        arm_at_window(&f, "q4-2048", &"9".repeat(64), json!(2048)),
    );
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("window"), "{err}");
}

#[test]
fn an_arm_without_a_recorded_window_is_refused() {
    let f = fixture("window-none");
    let mut s = seeds(&f, &[("q8", vec![]), ("q4", vec![])], true);
    s[0].bf16 = arm_at_window(&f, "bf16-nowin", &"7".repeat(64), Value::Null);
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).unwrap_err();
    assert!(err.contains("window"), "{err}");
}

/// The gate's window is the registration's eval/serve window, read by the one owner
/// (`Window::from_registration` through `qd_metal::window::scoring_window`); the block carries none.
#[test]
fn the_gate_window_is_the_registrations_eval_serve_window() {
    let b = gate_block(0.0, 0.0);
    for n in [5u64, 2048, 4096] {
        let reg = window_reg(n, n);
        assert_eq!(parse_spec(&b, &reg).unwrap().window, n);
        assert_eq!(
            qd_metal::window::scoring_window(&reg).unwrap().tokens() as u64,
            n
        );
    }
    // A block stating a window of its own is a second source: refused, even when it agrees.
    let mut own = gate_block(0.0, 0.0);
    own["window"] = json!(4096);
    assert!(parse_spec(&own, &window_reg(4096, 4096)).is_err());
    // Eval and serve must be one window.
    let err = parse_spec(&b, &window_reg(4096, 4095)).unwrap_err();
    assert!(err.contains("eval") && err.contains("serve"), "{err}");
    // No window registered, or one too small to hold a prompt token and the answer.
    assert!(parse_spec(&b, &json!({"name": "no-window"})).is_err());
    assert!(parse_spec(&b, &json!({"window": {"eval": {"tokens": 4096}}})).is_err());
    for bad in [json!(0), json!(1), json!(-1), json!(4096.5), json!("4096")] {
        let reg = json!({"window": {"eval": {"tokens": bad}, "serve": {"tokens": bad}}});
        assert!(parse_spec(&b, &reg).is_err(), "{bad}");
    }
}

/// End to end through the binary: arms scored at 4,096 pass the window check under a registration
/// fixing 4,096, and are refused under one fixing 4,095 or 4,097 (the block is the same).
#[test]
fn the_binary_refuses_arms_scored_at_another_window_than_the_registrations() {
    let f = fixture("bin-window");
    let s = seeds(&f, &[("q8", vec![22]), ("q4", vec![5])], true);
    let arms = manifest(&f, &s, true);
    let (reg, sha) = registration_at(&f, Some(gate_block(1.0, 1.0)), WINDOW, WINDOW);
    let (code, _, err) = run_gate(&reg, &sha, &arms);
    assert_ne!(code, 2, "arms at the registered window were refused: {err}");
    for n in [WINDOW - 1, WINDOW + 1] {
        let (reg, sha) = registration_at(&f, Some(gate_block(1.0, 1.0)), n, n);
        let (code, v, err) = run_gate(&reg, &sha, &arms);
        assert_eq!(code, 2, "{n}: {err}");
        assert_eq!(v, Value::Null);
        assert!(
            err.contains(&format!("the registered window {n}")),
            "{n}: {err}"
        );
    }
    let (reg, sha) = registration_at(&f, Some(gate_block(1.0, 1.0)), WINDOW, WINDOW - 1);
    let (code, _, err) = run_gate(&reg, &sha, &arms);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("eval") && err.contains("serve"), "{err}");
}

/// A temperature is applied to every seed or to none: a mix would read some seeds' ECE after
/// calibration and others raw, and the floor would mix the two.
#[test]
fn a_temperature_on_some_seeds_only_is_refused() {
    let f = fixture("mixed-temperature");
    let mut s = seeds(&f, &[("q8", vec![22]), ("q4", vec![5])], true);
    s[0].temperature = Some(BTreeMap::from([
        (ROLE.to_string(), 1.5),
        (WORK.to_string(), 1.5),
    ]));
    let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s)
        .expect_err("a temperature on one seed of three was read");
    assert!(err.contains("temperature"), "{err}");
    for sa in &mut s {
        sa.temperature = Some(BTreeMap::from([
            (ROLE.to_string(), 1.5),
            (WORK.to_string(), 1.5),
        ]));
    }
    assert!(evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).is_ok());
}

/// The nine towers (three seeds, each bf16, q8 and q4) are nine models: a model pin seen twice
/// means one tower stands in for another, so the comparison would not be the one registered.
#[test]
fn every_one_of_the_nine_model_pins_must_be_distinct() {
    let f = fixture("nine-pins");
    let base = seeds(&f, &[("q8", vec![22]), ("q4", vec![5])], true);
    assert!(evaluate(&ok_spec(), &f.rows_sha, &f.gold, &base).is_ok());
    drop(base);
    let pin = |s: &[SeedArms], seed: usize, p: &str| -> Option<String> {
        if p == "bf16" {
            s[seed].bf16.model_sha256.clone()
        } else {
            s[seed].quant[p].model_sha256.clone()
        }
    };
    // (seed, precision) that takes the pin of (seed, precision).
    let cases = [
        ((1, "q4"), (0, "q4")),
        ((0, "q8"), (0, "q4")),
        ((2, "q8"), (1, "bf16")),
    ];
    for (n, ((ts, tp), (fs, fp))) in cases.into_iter().enumerate() {
        // write_arm never overwrites: each case writes its arms into its own fixture.
        let f = fixture(&format!("nine-pins-{n}"));
        let mut s = seeds(&f, &[("q8", vec![22]), ("q4", vec![5])], true);
        let from = pin(&s, fs, fp);
        s[ts].quant.get_mut(tp).unwrap().model_sha256 = from;
        let err = evaluate(&ok_spec(), &f.rows_sha, &f.gold, &s).expect_err(&format!(
            "seed index {ts} {tp} carrying seed index {fs} {fp}'s model pin was read"
        ));
        assert!(err.contains("model pin"), "{err}");
    }
}

/// A measured row belongs to its arm: the run summary's `arms` map must name the arm's logits
/// pin, and a run summary without its `time -l` output (or the reverse) is refused, not read as
/// unmeasured.
#[test]
fn a_measured_row_from_another_arm_or_half_a_measured_row_is_refused() {
    let f = fixture("bin-measured-bind");
    let s = seeds(&f, &[("q8", vec![22]), ("q4", vec![5])], true);
    let (reg, sha) = registration(&f, Some(gate_block(0.0, 1.0)));
    let (code, v, err) = run_gate(&reg, &sha, &manifest(&f, &s, true));
    assert_eq!(code, 0, "{err} {v}");
    let swapped = manifest_with(&f, &s, true, |m| {
        let other = m["seeds"][0]["arms"]["q8"]["run_summary"].clone();
        m["seeds"][0]["arms"]["q4"]["run_summary"] = other;
    });
    let (code, _, err) = run_gate(&reg, &sha, &swapped);
    assert_eq!(code, 2, "a run summary of another arm was read: {err}");
    assert!(err.contains("logits"), "{err}");
    for half in ["run_summary", "time_l"] {
        let m = manifest_with(&f, &s, true, |m| {
            m["seeds"][1]["arms"]["q8"]
                .as_object_mut()
                .unwrap()
                .remove(half);
        });
        let (code, _, err) = run_gate(&reg, &sha, &m);
        assert_eq!(code, 2, "a measured row without {half} was read: {err}");
    }
}
