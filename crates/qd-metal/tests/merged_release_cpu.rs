//! Lane W (Lappi v2, 2026-12-04): the D17 readout of a merged release through qd-metal's scorer
//! harness, `qd-metal-letter-logits --readout d17`, and its arm files.
//!
//! The CPU tests run the harness only as far as its admission, which refuses before the GPU opens
//! (exit 2): a release whose pins or `d17` block do not match, a release with no D17, and the
//! D17-only flags in letter mode. The one `#[ignore]`d test runs the harness on the GPU over the
//! tiny fixture tower and checks its 17 columns against `Model::score` with the release's D17.
//!
//! ```text
//! cargo test -p qd-metal --test merged_release_cpu
//! cargo test --release -p qd-metal --test merged_release_cpu -- --ignored --test-threads=1
//! ```
#![cfg(target_os = "macos")]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{Temp, tiny_release};
use qd_export::lora_merge::{LORA_TARGET_SUFFIXES, MergeRequest, TEXT_PREFIX, merge_lora};
use qd_export::safetensors::{Dtype, PlannedTensor, SafeTensorsFile, Writer, sha256_file};
use qd_metal::letter_rows::{
    D17_LOGITS_FORMAT, LetterRow, compare_arms, read_arm, write_arm, write_d17_arm,
};
use serde_json::{Value, json};

const RANK: usize = 2;
const ALPHA: u32 = 4;
const HIDDEN: usize = common::HIDDEN;

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn rows(n: usize) -> Vec<LetterRow> {
    (0..n)
        .map(|i| LetterRow {
            i,
            slot: "career.jd_role_fit".to_string(),
            ids: vec![18, 19, 20, 60, 28, 61, 62, 63, 1, 64, 2, 65, 17, 68, 69, 70],
            k: 3,
            letters: vec![1, 2, 3],
        })
        .collect()
}

fn d17_logits(n: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|r| (0..17).map(|j| (r * 17 + j) as f32 / 8.0 - 1.0).collect())
        .collect()
}

#[test]
fn a_d17_arm_round_trips_with_its_17_columns_and_compares_only_with_another_d17_arm() {
    let dir = Temp::new("d17arm");
    let rs = rows(2);
    let sha = write_d17_arm(
        &dir.0,
        "merged",
        "val",
        &rs,
        &d17_logits(2),
        &json!({"probe": "t"}),
    )
    .expect("a D17 arm");
    let arm = read_arm(
        &dir.0.join("merged.index.json"),
        &dir.0.join("merged.logits.f32"),
        Some(&sha),
    )
    .expect("read back");
    assert_eq!(arm.format, D17_LOGITS_FORMAT);
    assert_eq!(
        arm.k,
        vec![17, 17],
        "every row holds all 17 rows, noul last"
    );
    assert_eq!(arm.logits, d17_logits(2));
    let index: Value =
        serde_json::from_slice(&std::fs::read(dir.0.join("merged.index.json")).unwrap()).unwrap();
    assert_eq!(
        index["options"],
        json!([3, 3]),
        "each row's own option count is kept"
    );
    assert_eq!(
        index["row_letters"],
        json!(qd_export::export::d17_row_letters())
    );
    // Lane I's quant gate reads an arm's readout from the index's `readout_id`.
    assert_eq!(
        index["readout_id"],
        json!("d17"),
        "the D17 index names its readout"
    );
    let e = write_d17_arm(
        &dir.0,
        "named",
        "val",
        &rs,
        &d17_logits(2),
        &json!({"readout_id": "letters"}),
    )
    .expect_err("extra metadata cannot rename the D17 readout");
    assert!(e.contains("readout_id"), "{e}");
    let same = compare_arms(&arm, &arm).unwrap();
    assert_eq!(same.overall.argmax_agree, 2);
    assert_eq!(same.overall.max_rel_l2, 0.0);

    // A letter arm over the same rows is another readout: comparing the two is refused.
    let letters: Vec<Vec<f32>> = (0..2).map(|_| vec![0.5, -0.5, 0.25]).collect();
    write_arm(&dir.0, "letters", "val", &rs, &letters, &json!({})).unwrap();
    let l = read_arm(
        &dir.0.join("letters.index.json"),
        &dir.0.join("letters.logits.f32"),
        None,
    )
    .unwrap();
    let e = compare_arms(&arm, &l).expect_err("a D17 arm against a letter arm");
    assert!(e.contains("readout"), "{e}");

    // A row that is not 17 wide is refused, and so is a D17 index whose kmax is not 17.
    let short: Vec<Vec<f32>> = (0..2).map(|_| vec![0.0; 16]).collect();
    let e = write_d17_arm(&dir.0, "short", "val", &rs, &short, &json!({})).expect_err("16 wide");
    assert!(e.contains("17"), "{e}");
    let mut bad = index.clone();
    bad["kmax"] = json!(16);
    std::fs::write(
        dir.0.join("bad.index.json"),
        serde_json::to_vec(&bad).unwrap(),
    )
    .unwrap();
    let e = read_arm(
        &dir.0.join("bad.index.json"),
        &dir.0.join("merged.logits.f32"),
        None,
    )
    .expect_err("kmax 16 in a D17 index");
    assert!(e.contains("17"), "{e}");
}

/// The tiny fixture tower as a base snapshot plus an adapter over every one of its targets (rank 2,
/// a ramp), with or without a D17, merged into a release.
struct Merged {
    _root: Temp,
    _keep: Temp,
    release: PathBuf,
    base_sha256: String,
    adapter_sha256: String,
}

fn ramp(n: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.37 + offset).sin() * scale)
        .collect()
}

fn merged(tag: &str, with_d17: bool) -> Merged {
    let (keep, tiny) = tiny_release(tag, |_| {});
    let root = Temp::new(&format!("{tag}-merge"));
    let base = root.0.join("base");
    std::fs::create_dir_all(&base).unwrap();
    for f in ["config.json", "tokenizer.json", "model.safetensors"] {
        std::fs::copy(tiny.join(f), base.join(f)).unwrap();
    }
    let st = SafeTensorsFile::open(&base.join("model.safetensors")).unwrap();
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, info) in st.tensors() {
        let Some(module) = name
            .strip_prefix(TEXT_PREFIX)
            .and_then(|m| m.strip_suffix(".weight"))
        else {
            continue;
        };
        if !LORA_TARGET_SUFFIXES
            .iter()
            .any(|s| module.ends_with(&format!(".{s}")))
        {
            continue;
        }
        let (out, inp) = (info.shape[0], info.shape[1]);
        let seed = tensors.len() as f32 * 0.31;
        tensors.push((
            format!("{module}.lora_A.weight"),
            vec![RANK, inp],
            ramp(RANK * inp, 0.5, seed),
        ));
        tensors.push((
            format!("{module}.lora_B.weight"),
            vec![out, RANK],
            ramp(out * RANK, 0.02, seed + 1.3),
        ));
    }
    assert!(!tensors.is_empty(), "the tiny tower has targets");
    if with_d17 {
        tensors.push((
            "d17.delta".into(),
            vec![17, HIDDEN],
            ramp(17 * HIDDEN, 0.25, 0.4),
        ));
    }
    let adapter = root.0.join("adapter.safetensors");
    let plan = tensors
        .iter()
        .map(|(n, s, _)| PlannedTensor {
            name: n.clone(),
            dtype: Dtype::F32,
            shape: s.clone(),
        })
        .collect();
    let mut w = Writer::create(&adapter, plan).unwrap();
    for p in w.order() {
        let (_, _, v) = tensors.iter().find(|(n, _, _)| *n == p.name).unwrap();
        w.begin(&p.name).unwrap();
        w.write(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
            .unwrap();
        w.end().unwrap();
    }
    w.finish().unwrap();
    let base_sha256 = hex(sha256_file(&base.join("model.safetensors")).unwrap());
    let adapter_sha256 = hex(sha256_file(&adapter).unwrap());
    let release = root.0.join("release");
    merge_lora(&MergeRequest {
        base_snapshot: base,
        base_sha256: base_sha256.clone(),
        adapter,
        adapter_sha256: adapter_sha256.clone(),
        rank: RANK,
        alpha: ALPHA,
        pins_from: None,
        arm: None,
        out: release.clone(),
    })
    .expect("merge");
    Merged {
        _root: root,
        _keep: keep,
        release,
        base_sha256,
        adapter_sha256,
    }
}

/// A rows file of one row over the tiny vocabulary, and its sha256.
fn rows_file(dir: &Path) -> (PathBuf, String) {
    let p = dir.join("rows.jsonl");
    let line = json!({"i": 0, "slot": "career.jd_role_fit",
        "ids": [18, 19, 20, 60, 28, 61, 62, 63, 1, 64, 2, 65, 3, 66, 17, 68, 69, 70], "k": 3, "letters": [1, 2, 3]});
    std::fs::write(&p, format!("{line}\n")).unwrap();
    let sha = hex(sha256_file(&p).unwrap());
    (p, sha)
}

/// A registration fixing the eval and serve windows, written under `dir` as `name`.
fn window_registration(dir: &Path, name: &str, eval: Value, serve: Value) -> PathBuf {
    let p = dir.join(name);
    let reg = json!({"window": {"train": {"tokens": 2048}, "eval": {"tokens": eval},
                                "serve": {"tokens": serve}}});
    std::fs::write(&p, reg.to_string()).unwrap();
    p
}

fn harness(
    m: &Merged,
    out: &Path,
    readout: &str,
    edit: impl FnOnce(&mut Vec<(String, String)>),
) -> (i32, String) {
    let (rows, rows_sha) = rows_file(m.release.parent().unwrap());
    let model_sha = hex(sha256_file(&m.release.join("model.safetensors")).unwrap());
    let reg = window_registration(
        m.release.parent().unwrap(),
        "registration-4096.json",
        json!(4096),
        json!(4096),
    );
    let mut args: Vec<(String, String)> = vec![
        ("--snapshot".into(), m.release.display().to_string()),
        ("--model-sha256".into(), model_sha),
        ("--rows".into(), rows.display().to_string()),
        ("--rows-sha256".into(), rows_sha),
        ("--set".into(), "val".into()),
        ("--arm".into(), "merged".into()),
        ("--out".into(), out.display().to_string()),
        ("--probe".into(), "lane-w".into()),
        ("--wall-clock-cap-s".into(), "600".into()),
        ("--readout".into(), readout.into()),
        ("--window-registration".into(), reg.display().to_string()),
        ("--expect-base-sha256".into(), m.base_sha256.clone()),
        ("--expect-adapter-sha256".into(), m.adapter_sha256.clone()),
        ("--expect-rank".into(), RANK.to_string()),
        ("--expect-alpha".into(), ALPHA.to_string()),
    ];
    edit(&mut args);
    let o = Command::new(env!("CARGO_BIN_EXE_qd-metal-letter-logits"))
        .args(args.iter().flat_map(|(k, v)| [k.clone(), v.clone()]))
        .output()
        .unwrap();
    (
        o.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn set(args: &mut [(String, String)], flag: &str, v: &str) {
    args.iter_mut().find(|(k, _)| k == flag).unwrap().1 = v.to_string();
}

#[test]
fn the_d17_harness_refuses_a_release_whose_pins_or_d17_do_not_match_before_the_gpu_opens() {
    let m = merged("harness-pins", true);
    for (needle, flag, value) in [
        ("alpha", "--expect-alpha", "8"),
        ("rank", "--expect-rank", "4"),
        (
            "base",
            "--expect-base-sha256",
            "0000000000000000000000000000000000000000000000000000000000000000",
        ),
        (
            "adapter",
            "--expect-adapter-sha256",
            "1111111111111111111111111111111111111111111111111111111111111111",
        ),
    ] {
        let out = Temp::new("harness-out");
        let (code, err) = harness(&m, &out.0.join("o"), "d17", |a| set(a, flag, value));
        assert_eq!(code, 2, "{needle}: {err}");
        assert!(
            err.contains("refused") && err.contains(needle),
            "{needle}: {err}"
        );
    }
    // The D17 file changed after the release was written.
    let d17 = m.release.join("d17.safetensors");
    let mut bytes = std::fs::read(&d17).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    std::fs::write(&d17, bytes).unwrap();
    let out = Temp::new("harness-out");
    let (code, err) = harness(&m, &out.0.join("o"), "d17", |_| {});
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("d17.safetensors"), "{err}");
}

#[test]
fn the_d17_harness_refuses_a_release_without_d17_and_letter_mode_refuses_the_d17_flags() {
    let m = merged("harness-nod17", false);
    let out = Temp::new("harness-out");
    let (code, err) = harness(&m, &out.0.join("o"), "d17", |_| {});
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("no D17"), "{err}");
    let (code, err) = harness(&m, &out.0.join("o"), "letters", |_| {});
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--expect-"), "{err}");
    let (code, err) = harness(&m, &out.0.join("o"), "span", |_| {});
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--readout"), "{err}");
}

/// Ruling R8: the harness scores at the registration's eval/serve window (`--window-registration`,
/// read by the one owner `Window::from_registration`), never a number of its own; a row over it is
/// refused before the GPU opens, never cut by the harness.
#[test]
fn a_row_over_the_registrations_window_is_refused_and_the_harness_has_no_window_of_its_own() {
    let m = merged("harness-window", true);
    let out = Temp::new("harness-out");
    let dir = m.release.parent().unwrap().to_path_buf();
    let with_reg = |name: &str, eval: Value, serve: Value| {
        let p = window_registration(&dir, name, eval, serve);
        move |a: &mut Vec<(String, String)>| {
            set(a, "--window-registration", &p.display().to_string())
        }
    };
    // The rows file's one row is 18 ids: a registered window of 17 refuses it, naming 17.
    let (code, err) = harness(
        &m,
        &out.0.join("o"),
        "d17",
        with_reg("r17.json", json!(17), json!(17)),
    );
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("over the window of 17"), "{err}");
    // Eval and serve must be one window.
    let (code, err) = harness(
        &m,
        &out.0.join("o"),
        "d17",
        with_reg("r-diff.json", json!(17), json!(18)),
    );
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains("window.eval.tokens") && err.contains("window.serve.tokens"),
        "{err}"
    );
    // A window over the rows' bound.
    let (code, err) = harness(
        &m,
        &out.0.join("o"),
        "d17",
        with_reg("r4097.json", json!(4097), json!(4097)),
    );
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("registered window 4097"), "{err}");
    // No window registered.
    let none = dir.join("r-none.json");
    std::fs::write(&none, json!({"name": "no-window"}).to_string()).unwrap();
    let (code, err) = harness(&m, &out.0.join("o"), "d17", |a| {
        set(a, "--window-registration", &none.display().to_string());
    });
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("window.eval.tokens"), "{err}");
    // No registration at all, and the retired --window flag.
    let (code, err) = harness(&m, &out.0.join("o"), "d17", |a| {
        a.retain(|(k, _)| k != "--window-registration");
    });
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--window-registration is required"), "{err}");
    let (code, err) = harness(&m, &out.0.join("o"), "d17", |a| {
        a.push(("--window".into(), "17".into()));
    });
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("unknown argument"), "{err}");
}

#[test]
#[ignore = "GPU"]
fn gpu_the_d17_harness_scores_all_17_rows_with_the_releases_d17() {
    let m = merged("harness-gpu", true);
    let out = Temp::new("harness-gpu-out");
    let dir = out.0.join("o");
    let (code, err) = harness(&m, &dir, "d17", |_| {});
    assert_eq!(code, 0, "{err}");
    let arm = read_arm(
        &dir.join("merged.index.json"),
        &dir.join("merged.logits.f32"),
        None,
    )
    .expect("the D17 arm");
    assert_eq!(arm.format, D17_LOGITS_FORMAT);
    assert_eq!(arm.k, vec![17]);

    let rt = tessl::GpuRuntime::new().expect("runtime");
    let mut model = qd_metal::model::Model::load(&rt, &m.release).expect("load");
    let tok = qd_metal::tokenizer::QwenTokenizer::load(&m.release.join("tokenizer.json")).unwrap();
    let ids: Vec<u32> = vec![
        18, 19, 20, 60, 28, 61, 62, 63, 1, 64, 2, 65, 3, 66, 17, 68, 69, 70,
    ];
    let t = u32::try_from(ids.len()).unwrap();
    let run = model.run(&ids, 1, t, None, false, None).unwrap();
    let plain = model.score(&run, &[t - 1], tok.letter_ids()).unwrap();
    let delta = qd_metal::weights::open_answer_delta(&m.release, HIDDEN)
        .unwrap()
        .expect("D17");
    model.set_answer_delta(delta, *tok.letter_ids()).unwrap();
    let with = model.score(&run, &[t - 1], tok.letter_ids()).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&arm.logits[0]),
        bits(&with.logits),
        "the harness's row is Model::score with D17"
    );
    assert_ne!(
        bits(&with.logits),
        bits(&plain.logits),
        "the release's D17 moves the 17 rows"
    );
    println!(
        "p(noul) with the release's D17: {:.6}",
        with.logprobs[16].exp()
    );
}

/// The rows come from one source: a pinned rows file, or (registration 1) an eval pre-pass pinned
/// by its summary's sha256 with the export it read. Mixing the two is refused, and so is a
/// pre-pass whose summary is not the pinned one, both before the GPU opens.
#[test]
fn the_rows_are_a_pinned_file_or_a_pinned_eval_pre_pass_never_both() {
    let m = merged("harness-prepass", true);
    let out = Temp::new("harness-out");
    let dir = m.release.parent().unwrap().to_path_buf();
    let prepass = dir.join("prepass");
    let export = dir.join("export");
    std::fs::create_dir_all(&prepass).unwrap();
    std::fs::create_dir_all(&export).unwrap();
    std::fs::write(prepass.join("summary.json"), "{}\n").unwrap();
    let pre = |a: &mut Vec<(String, String)>| {
        a.push(("--prepass".into(), prepass.display().to_string()));
        a.push(("--prepass-sha256".into(), "0".repeat(64)));
        a.push(("--eval-export".into(), export.display().to_string()));
    };
    let (code, err) = harness(&m, &out.0.join("o"), "d17", pre);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("never both"), "{err}");
    let (code, err) = harness(&m, &out.0.join("o"), "d17", |a| {
        a.retain(|(k, _)| k != "--rows" && k != "--rows-sha256");
        pre(a);
    });
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("not the pinned"), "{err}");
    let (code, err) = harness(&m, &out.0.join("o"), "d17", |a| {
        a.retain(|(k, _)| k != "--rows" && k != "--rows-sha256");
        pre(a);
        a.retain(|(k, _)| k != "--eval-export");
    });
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("never both"), "{err}");
    assert!(!out.0.join("o").exists(), "nothing written");
}
