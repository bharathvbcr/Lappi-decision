//! The LoRA recipe on the command line (ft-57fc7484 item b5, closed by the Tape port).
//!
//! Until the port, a LoRA recipe was refused here: the only provider was full fine-tuning and
//! `qd_train::ledger::lora_ft_row` had no caller. qd-train-metal now opens ojas-model's
//! `TapeStepProvider::open_lora` and writes its row through `lora_ft_row`. Pinned: a LoRA run
//! parses only with its 17 D17 answer ids, refuses what the Tape LoRA path does not run here
//! (the lower-layer split, `--resume`, `--checkpoint-every`), never resumes across the LoRA
//! boundary, and takes its device pre-flight as all four flags or none. CPU only: nothing here
//! opens a shard set, a snapshot or a GPU.

use serde_json::json;

use qd_train_metal::args::{AnswerIds, ArgsError, answer_ids_from_tokenizer_json, parse};

fn base() -> Vec<String> {
    [
        "--snapshot",
        "/nonexistent/snap/b1485b2f",
        "--registration",
        "/nonexistent/registration.json",
        "--arm",
        "2b.bf16",
        "--data-root",
        "/nonexistent/out",
        "--shards",
        "/nonexistent/out/shards/train",
        "--manifest",
        "/nonexistent/out/data/pool/train.json",
        "--qd-data",
        "/nonexistent/python/qd_data",
        "--head-init",
        "/nonexistent/span_head_init-seed0.safetensors",
        "--head-init-sha256",
        "8f10b58bb45af911e5e8524157f1898604c3bca7fb97ff66437614cda5d48230",
        "--head-init-content-digest",
        "81bd953e1f27e8e2b703264df663f15f239327c9523d3e85973687009db471d6",
        "--out",
        "/nonexistent/run",
        "--ledger",
        "/nonexistent/ledger/mac-ojas-rung-d-2026-10-01.jsonl",
        "--repo",
        "/nonexistent",
        "--seed",
        "0",
        "--lr",
        "1e-5",
        "--steps",
        "200",
        "--batch-tokens",
        "35403",
        "--span-weight",
        "1.0",
        "--cap-s",
        "21600",
        "--operands",
        "bf16",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect()
}

fn with(extra: &[&str]) -> Vec<String> {
    let mut v = base();
    v.extend(extra.iter().map(|s| (*s).to_owned()));
    v
}

/// Seventeen distinct ids (sixteen letters, then noul), as `--answer-ids` takes them.
const IDS: &str = "32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,248000";

#[test]
fn a_lora_recipe_with_its_answer_ids_parses_as_a_lora_run() {
    for form in [
        with(&["--optimizer-recipe", "lora", "--answer-ids", IDS]),
        with(&["--optimizer-recipe=lora", &format!("--answer-ids={IDS}")]),
    ] {
        let a = parse(&form).expect("a LoRA run parses");
        let lora = a.lora.as_ref().expect("the LoRA recipe is recorded");
        let AnswerIds::Given(ids) = &lora.answer_ids else {
            panic!("--answer-ids is given ids")
        };
        assert_eq!(ids[0], 32);
        assert_eq!(ids[16], 248_000, "noul is the last row");
        assert_eq!(a.checkpoint_recipe()["optimizer_recipe"], json!("lora"));
    }
}

#[test]
fn a_lora_recipe_without_answer_ids_is_refused_naming_the_d17_rows() {
    for form in [
        with(&["--optimizer-recipe", "lora"]),
        with(&["--optimizer-recipe=lora"]),
    ] {
        match parse(&form) {
            Err(ArgsError::Refused(m)) => {
                assert!(
                    m.contains("--answer-ids")
                        && m.contains("--answer-ids-from-tokenizer")
                        && m.contains("D17"),
                    "{m}"
                );
            }
            other => panic!("a LoRA recipe without its answer rows must be Refused, got {other:?}"),
        }
    }
}

#[test]
fn answer_ids_must_be_seventeen_distinct_ids_and_only_under_lora() {
    let short = "1,2,3";
    let repeated = "32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,32,248000";
    for ids in [short, repeated, "1,2,x"] {
        assert!(
            matches!(
                parse(&with(&["--optimizer-recipe", "lora", "--answer-ids", ids])),
                Err(ArgsError::Usage(_))
            ),
            "{ids}"
        );
    }
    assert!(matches!(
        parse(&with(&["--answer-ids", IDS])),
        Err(ArgsError::Usage(_))
    ));
}

/// D6's schedule cools to 0 (`python/qd_train/lora.py` `lora_schedule`, min_lr 0.0). Without
/// `--min-lr` this binary's floor is lr / 10 (`LrSchedule::real_ft`), so a LoRA run takes 0, says
/// so in its recipe, and refuses any other floor; the f32 recipe keeps real_ft's default.
#[test]
fn the_lora_recipe_runs_its_cosine_to_zero_and_refuses_another_floor() {
    let lora = ["--optimizer-recipe", "lora", "--answer-ids", IDS];
    let a = parse(&with(&lora)).expect("a LoRA run parses");
    assert_eq!(a.min_lr, Some(0.0));
    assert_eq!(a.recipe_extra(1)["min_lr"], json!(0.0));
    let mut zero = lora.to_vec();
    zero.extend_from_slice(&["--min-lr", "0"]);
    assert_eq!(
        parse(&with(&zero)).expect("--min-lr 0 parses").min_lr,
        Some(0.0)
    );
    let mut floor = lora.to_vec();
    floor.extend_from_slice(&["--min-lr", "1e-6"]);
    match parse(&with(&floor)) {
        Err(ArgsError::Refused(m)) => {
            assert!(
                m.contains("--min-lr") && m.contains("cosine runs to 0"),
                "{m}"
            );
        }
        other => panic!("a LoRA run with a floor above 0 must be Refused, got {other:?}"),
    }
    assert_eq!(parse(&base()).expect("the f32 recipe parses").min_lr, None);
}

#[test]
fn the_lora_recipe_refuses_the_lower_layer_split_and_checkpoints() {
    for extra in [
        &["--lower-layers-n", "8", "--lower-layers-lr-scale", "0.1"][..],
        &["--resume", "/nonexistent/ckpt-5"][..],
        &["--checkpoint-every", "10"][..],
    ] {
        let mut v = vec!["--optimizer-recipe", "lora", "--answer-ids", IDS];
        v.extend_from_slice(extra);
        assert!(
            matches!(parse(&with(&v)), Err(ArgsError::Refused(_))),
            "{extra:?}"
        );
    }
}

#[test]
fn only_the_two_known_recipe_labels_parse_and_f32_is_the_default() {
    let plain = parse(&base()).unwrap();
    let named = parse(&with(&["--optimizer-recipe", "f32"])).unwrap();
    assert_eq!(plain, named, "f32 is the default label");
    assert!(plain.lora.is_none());
    for bad in ["master", "LoRA", "lora-2b", "adamw"] {
        assert!(
            matches!(
                parse(&with(&["--optimizer-recipe", bad])),
                Err(ArgsError::Usage(_))
            ),
            "{bad}"
        );
    }
    assert!(matches!(
        parse(&with(&[
            "--optimizer-recipe",
            "f32",
            "--optimizer-recipe",
            "lora"
        ])),
        Err(ArgsError::Usage(_))
    ));
}

#[test]
fn a_resume_across_the_lora_boundary_is_refused_both_ways() {
    let full = parse(&base()).unwrap();
    let lora = parse(&with(&["--optimizer-recipe", "lora", "--answer-ids", IDS])).unwrap();
    // A full fine-tune's recipe.json never names optimizer_recipe, so an existing checkpoint
    // still resumes; a LoRA one does, and neither resumes as the other.
    assert!(full.checkpoint_recipe().get("optimizer_recipe").is_none());
    assert!(full.check_resume_recipe(&full.checkpoint_recipe()).is_ok());
    let err = full
        .check_resume_recipe(&lora.checkpoint_recipe())
        .unwrap_err();
    assert!(err.contains("optimizer_recipe"), "{err}");
    let err = lora
        .check_resume_recipe(&full.checkpoint_recipe())
        .unwrap_err();
    assert!(err.contains("optimizer_recipe"), "{err}");
}

#[test]
fn the_preflight_flags_come_together() {
    let all = [
        "--preflight-label",
        "0.8B lora rows",
        "--preflight-resident-bytes",
        "1987938368",
        "--preflight-points",
        "2048:3941531648,9638:7833255936",
        "--device-budget-bytes",
        "30064771072",
    ];
    let a = parse(&with(&all)).unwrap();
    let p = a.preflight.expect("all four given");
    assert_eq!(p.points, vec![(2048, 3_941_531_648), (9638, 7_833_255_936)]);
    assert_eq!(p.device_budget_bytes, 30_064_771_072);
    assert!(parse(&base()).unwrap().preflight.is_none());
    for skip in 0..4 {
        let partial: Vec<&str> = all
            .chunks(2)
            .enumerate()
            .filter(|(i, _)| *i != skip)
            .flat_map(|(_, c)| c.iter().copied())
            .collect();
        assert!(
            matches!(parse(&with(&partial)), Err(ArgsError::Usage(_))),
            "{skip}"
        );
    }
    let mut one_point = all;
    one_point[5] = "2048:3941531648";
    assert!(matches!(parse(&with(&one_point)), Err(ArgsError::Usage(_))));
}

/// `--answer-ids-from-tokenizer`: the path is recorded at parse (nothing is read), one of the two
/// forms only, and only under the LoRA recipe.
#[test]
fn answer_ids_from_a_tokenizer_parse_as_a_path_and_exclude_given_ids() {
    let a = parse(&with(&[
        "--optimizer-recipe",
        "lora",
        "--answer-ids-from-tokenizer",
        "/nonexistent/tokenizer.json",
    ]))
    .expect("parses without reading the file");
    assert_eq!(
        a.lora.unwrap().answer_ids,
        AnswerIds::FromTokenizer("/nonexistent/tokenizer.json".into())
    );
    assert!(matches!(
        parse(&with(&[
            "--optimizer-recipe",
            "lora",
            "--answer-ids",
            IDS,
            "--answer-ids-from-tokenizer",
            "/t.json",
        ])),
        Err(ArgsError::Usage(_))
    ));
    assert!(matches!(
        parse(&with(&["--answer-ids-from-tokenizer", "/t.json"])),
        Err(ArgsError::Usage(_))
    ));
    assert!(
        AnswerIds::FromTokenizer("/nonexistent/tokenizer.json".into())
            .resolve()
            .is_err()
    );
}

/// The derivation: each answer letter's vocabulary id, sixteen letters then `Z` (noul); a missing
/// letter or a shared id is refused.
#[test]
fn the_tokenizer_rule_is_the_torch_arms() {
    let mut vocab = serde_json::Map::new();
    for (i, l) in "ABCDEFGHIJKLMNOP".chars().enumerate() {
        vocab.insert(l.to_string(), json!(32 + i));
    }
    vocab.insert("Z".into(), json!(57));
    vocab.insert("ab".into(), json!(7));
    let tok = json!({"model": {"type": "BPE", "vocab": vocab}}).to_string();
    let ids = answer_ids_from_tokenizer_json(&tok).unwrap();
    assert_eq!(ids[0], 32);
    assert_eq!(ids[15], 47);
    assert_eq!(ids[16], 57, "noul (Z) is the last row");

    let mut missing = vocab.clone();
    missing.remove("K");
    let e = answer_ids_from_tokenizer_json(&json!({"model": {"vocab": missing}}).to_string())
        .unwrap_err();
    assert!(e.contains("\"K\""), "{e}");
    let mut shared = vocab;
    shared.insert("Z".into(), json!(32));
    assert!(
        answer_ids_from_tokenizer_json(&json!({"model": {"vocab": shared}}).to_string()).is_err()
    );
    assert!(answer_ids_from_tokenizer_json("{}").is_err());
}
