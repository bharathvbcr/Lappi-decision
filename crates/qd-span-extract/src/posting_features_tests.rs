//! Tests for [`super`], everything but the tower forward: the head-first cut (a row over the cap
//! is kept with exactly 4,096 tokens and counted), the byte cut, dedupe and the per-row index,
//! split and task checks, pinned inputs and the held-out refusals, the supplement draw, and a
//! cache `PostingCache::open` accepts with no posting key anywhere in it.

use super::*;
use crate::posting::PostingCache;
use std::path::PathBuf;

/// A word-level tokenizer: every `\w+` or punctuation run is one token.
const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#;

fn tok() -> tokenizers::Tokenizer {
    tokenizers::Tokenizer::from_bytes(TOKENIZER.as_bytes()).unwrap()
}

const KEY_A: &str = "gh:zeta-board:4411";
const KEY_B: &str = "gh:zeta-board:4412";

fn pool_row(key: &str, slot: &str, context: &str) -> Value {
    json!({"posting_key": key, "slot": slot, "split": "train", "title": "Engineer",
           "location": "Remote", "context": context, "label": "remote"})
}

fn val_line(key: &str, description: &str) -> Value {
    json!({"posting_key": key, "task": JD_TASK, "split": "val", "title": "Engineer",
           "location": "Remote", "description": description})
}

fn source(rel: &str, lines: &[Value]) -> Source {
    let body: String = lines.iter().map(|l| l.to_string() + "\n").collect();
    Source {
        rel: rel.to_owned(),
        sha256: sha256_hex(body.as_bytes()),
        bytes: body.into_bytes(),
    }
}

fn long_text() -> String {
    "word ".repeat(MAX_TOKENS + 50)
}

#[test]
fn an_over_cap_row_is_kept_with_exactly_4096_tokens_and_a_byte_cut_is_flagged() {
    let t = render_and_cut(&tok(), "Engineer", "Remote", &long_text()).unwrap();
    assert_eq!(t.tokens.len(), MAX_TOKENS);
    assert!(t.token_cut);
    assert!(t.full_tokens > MAX_TOKENS);
    assert!(!t.byte_cut);

    // One unbroken word past 24,576 bytes: the render's own cut, a single token.
    let t = render_and_cut(&tok(), "Engineer", "Remote", &"ab".repeat(15_000)).unwrap();
    assert!(t.byte_cut);
    assert!(!t.token_cut);

    let short = render_and_cut(&tok(), "Engineer", "Remote", "short text").unwrap();
    assert!(!short.byte_cut && !short.token_cut);
    assert_eq!(short.tokens.len(), short.full_tokens);
}

#[test]
fn rows_are_deduplicated_by_rendered_text_and_every_row_is_indexed_with_its_cuts() {
    let long = long_text();
    let sources = [
        source(
            "agreed/rows.jsonl",
            &[
                pool_row(KEY_A, "work_mode", "same posting text"),
                pool_row(KEY_A, "seniority", "same posting text"),
            ],
        ),
        source(
            "sonnet_single/rows.jsonl",
            &[
                pool_row(KEY_A, "role_fit", "same posting text"),
                pool_row(KEY_B, "role_fit", &long),
            ],
        ),
        source("d1_single/rows.jsonl", &[]),
    ];
    let p = prepare(Split::Train, &sources, &tok()).unwrap();
    assert_eq!(p.texts.len(), 2);
    let features: Vec<usize> = p.index.iter().map(|l| l.feature).collect();
    assert_eq!(features, [0, 0, 0, 1]);
    assert_eq!(p.index[3].source, "sonnet_single/rows.jsonl");
    assert_eq!(p.index[3].line, 2);
    assert!(p.index[3].token_cut);
    assert!(!p.index[0].token_cut);

    let counts = counts_json(&p);
    assert_eq!(counts["rows"], 4);
    assert_eq!(
        counts["by_source"]["sonnet_single/rows.jsonl"]["token_cut_rows"],
        1
    );
    assert_eq!(counts["by_source"]["agreed/rows.jsonl"]["rows"], 2);
    assert_eq!(counts["distinct_token_cut"], 1);

    let v = prepare(
        Split::Val,
        &[source(
            "val.jsonl",
            &[val_line(KEY_A, "raw val description")],
        )],
        &tok(),
    )
    .unwrap();
    assert_eq!(v.texts.len(), 1);
}

#[test]
fn a_row_of_another_split_or_task_is_refused_by_file_and_line_never_by_key() {
    let mut wrong = pool_row(KEY_A, "work_mode", "text");
    wrong["split"] = json!("val");
    let err = prepare(
        Split::Train,
        &[source(
            "agreed/rows.jsonl",
            &[pool_row(KEY_B, "seniority", "x"), wrong],
        )],
        &tok(),
    )
    .err()
    .unwrap();
    assert_eq!(err, "agreed/rows.jsonl line 2: not a train row");

    let mut other_task = val_line(KEY_A, "text");
    other_task["task"] = json!("career.kb_match");
    let err = prepare(Split::Val, &[source("val.jsonl", &[other_task])], &tok())
        .err()
        .unwrap();
    assert!(err.starts_with("val.jsonl line 1"), "{err}");
    assert!(!err.contains("zeta"), "{err}");

    assert!(
        Split::parse("test_time")
            .unwrap_err()
            .contains("train or val only")
    );
}

fn texts(n_long: usize, n_short: usize) -> Vec<(String, usize)> {
    (0..n_long)
        .map(|i| (format!("{:064x}", i * 2 + 1), 3_000))
        .chain((0..n_short).map(|i| (format!("{:064x}", i * 2), 100)))
        .collect()
}

#[test]
fn the_supplement_takes_the_long_tail_then_strides_the_rest_to_500() {
    let count_long = |pick: &[String], t: &[(String, usize)]| {
        pick.iter()
            .filter(|s| t.iter().any(|(x, n)| x == *s && *n > SUPPLEMENT_LONG_OVER))
            .count()
    };
    // More long rows than 250: strided down to 250, then 250 of the rest.
    let t = texts(300, 400);
    let pick = supplement_pick(&t).unwrap();
    assert_eq!(pick.len(), SUPPLEMENT_TOTAL);
    assert_eq!(count_long(&pick, &t), SUPPLEMENT_LONG_MAX);
    let mut sorted = pick.clone();
    sorted.sort();
    assert_eq!(pick, sorted);

    // Fewer: every long row, then a stride to 500.
    let t = texts(10, 1_000);
    let pick = supplement_pick(&t).unwrap();
    assert_eq!(pick.len(), SUPPLEMENT_TOTAL);
    assert_eq!(count_long(&pick, &t), 10);

    // Fewer than 500 in all: every one (ready then fails on its floor).
    let t = texts(5, 95);
    assert_eq!(supplement_pick(&t).unwrap().len(), 100);

    // The draw depends on the texts, not the order they arrive in.
    let mut shuffled = texts(10, 1_000);
    shuffled.reverse();
    assert_eq!(
        supplement_pick(&shuffled).unwrap(),
        supplement_pick(&texts(10, 1_000)).unwrap()
    );
}

fn temp(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("qd-j4-features-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn write_pool(dir: &Path, rows: &[(&str, &[Value])]) -> String {
    let mut pools = serde_json::Map::new();
    for p in POOLS {
        let lines = rows
            .iter()
            .find(|(name, _)| *name == p)
            .map_or(&[][..], |(_, l)| *l);
        let s = source(&format!("{p}/rows.jsonl"), lines);
        std::fs::create_dir_all(dir.join(p)).unwrap();
        std::fs::write(dir.join(p).join("rows.jsonl"), &s.bytes).unwrap();
        pools.insert(
            p.to_owned(),
            json!({"files": {"rows.jsonl": {"sha256": s.sha256}}}),
        );
    }
    let report = json!({"format": POOL_FORMAT, "pools": pools}).to_string();
    std::fs::write(dir.join("report.json"), &report).unwrap();
    sha256_hex(report.as_bytes())
}

#[test]
fn inputs_are_pinned_by_report_and_file_and_a_held_out_path_is_refused() {
    let root = temp("pins");
    let pool = root.join("pool-v2");
    let rows = [pool_row(KEY_A, "work_mode", "text")];
    let pin = write_pool(&pool, &[("agreed", &rows)]);
    let (sources, got) = read_sources(Split::Train, &pool, &pin).unwrap();
    assert_eq!(got, pin);
    assert_eq!(sources.len(), 3);

    let err = read_sources(Split::Train, &pool, &"0".repeat(64))
        .err()
        .unwrap();
    assert!(err.contains("the pool report hashes to"), "{err}");

    let held = root.join("heldout").join("pool-v2");
    let held_pin = write_pool(&held, &[("agreed", &rows)]);
    let err = read_sources(Split::Train, &held, &held_pin).err().unwrap();
    assert!(err.contains("held-out"), "{err}");

    // An edited rows file no longer matches its report's record.
    std::fs::write(pool.join("agreed").join("rows.jsonl"), "{}\n").unwrap();
    let err = read_sources(Split::Train, &pool, &pin).err().unwrap();
    assert!(err.contains("agreed/rows.jsonl hashes to"), "{err}");
}

#[test]
fn the_cache_opens_as_a_posting_cache_indexes_every_row_and_carries_no_key() {
    let root = temp("cache");
    let long = long_text();
    let sources = [
        source(
            "agreed/rows.jsonl",
            &[
                pool_row(KEY_A, "work_mode", "first"),
                pool_row(KEY_B, "work_mode", &long),
            ],
        ),
        source(
            "sonnet_single/rows.jsonl",
            &[pool_row(KEY_A, "role_fit", "first")],
        ),
        source("d1_single/rows.jsonl", &[]),
    ];
    let p = prepare(Split::Train, &sources, &tok()).unwrap();
    let hidden = 8;
    let vectors: Vec<Vec<f32>> = (0..p.texts.len())
        .map(|i| {
            (0..hidden)
                .map(|d| (i * hidden + d) as f32 * 0.01 + 0.5)
                .collect()
        })
        .collect();
    let identity = Identity {
        split: Split::Train,
        source: TextSource::Real,
        report_sha256: "r".repeat(64),
        tokenizer_sha256: "t".repeat(64),
        config_sha256: "c".repeat(64),
        weights_sha256: "w".repeat(64),
        ojas_head: "a".repeat(40),
        tessl_head: "b".repeat(40),
        tower_prefix: "model.language_model".to_owned(),
    };
    let out = root.join("features");
    let mut report = Value::Null;
    files::write_new_dir(&out, |dir| {
        report = write_outputs(dir, &p, &vectors, hidden, &sources, &identity)?;
        Ok(())
    })
    .unwrap();

    let cache = PostingCache::open(&out).unwrap();
    assert_eq!(cache.rows.len(), 2);
    assert_eq!(cache.vector(1).unwrap(), vectors[1]);
    let index: Vec<Value> = std::fs::read_to_string(out.join("index.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(index.len(), 3);
    assert_eq!(index[2]["source"], "sonnet_single/rows.jsonl");
    assert_eq!(index[2]["feature"], 0);
    assert_eq!(index[1]["token_cut"], true);

    let layout: Value =
        serde_json::from_slice(&std::fs::read(out.join("layout.json")).unwrap()).unwrap();
    assert_eq!(layout["j4"]["split"], "train");
    assert_eq!(layout["j4"]["source"], "real");
    assert_eq!(report["supplement"]["population"], 2);
    assert_eq!(report["supplement"]["selected"], 2);
    assert_eq!(report["supplement"]["at_4096_selected"], 1);

    let supplement = std::fs::read_to_string(out.join("supplement").join("inputs.jsonl")).unwrap();
    assert_eq!(supplement.lines().count(), 2);
    for name in ["layout.json", "rows.jsonl", "index.jsonl", "report.json"] {
        let text = std::fs::read_to_string(out.join(name)).unwrap();
        assert!(!text.contains("zeta"), "{name} carries a posting key");
        assert!(
            std::fs::metadata(out.join(name))
                .unwrap()
                .permissions()
                .readonly()
        );
    }
    assert!(!supplement.contains("zeta"));
}

// ---------------------------------------------------------------------------------------------
// The synthetic floor (amendment_2026_11_14_j4_synthetic_floor.reader and .tests).

const HEADERED: &str = "Target roles: early-career ML engineer\n\nTitle: Data Engineer\nLocation: London, UK\n\nWe sponsor visas.";

fn floor_row(slot: &str, context: &str) -> Value {
    json!({"family": "career.jd_sponsorship", "slot": slot, "class_index": 0,
           "class": "sponsors_visa", "template": "visa-uk", "r": 0, "context": context,
           "context_sha256": sha256_hex(context.as_bytes())})
}

fn write_floor(dir: &Path, lines: &[Value]) -> String {
    let s = source("rows.jsonl", lines);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("rows.jsonl"), &s.bytes).unwrap();
    let report = json!({"format": FLOOR_FORMAT,
                        "files": {"rows.jsonl": {"sha256": s.sha256, "lines": lines.len()}}})
    .to_string();
    std::fs::write(dir.join("report.json"), &report).unwrap();
    sha256_hex(report.as_bytes())
}

#[test]
fn a_headered_floor_row_is_wrapped_again_by_the_pool_path_and_kept_verbatim_by_the_floor_path() {
    // 8d1a72f9's train path renders title, location and context: a floor context, already
    // rendered, would be wrapped a second time and its feature would not be its text's.
    let row = floor_row("sponsorship", HEADERED);
    let twice = render_and_cut(&tok(), "Data Engineer", "London, UK", HEADERED).unwrap();
    assert_ne!(twice.sha256, row["context_sha256"].as_str().unwrap());
    let once = cut_verbatim(&tok(), HEADERED).unwrap();
    assert_eq!(once.sha256, row["context_sha256"].as_str().unwrap());
    assert_eq!(once.tokens, encode(&tok(), HEADERED).unwrap());
    assert!(!once.byte_cut && !once.token_cut);

    let p = prepare_floor(&[source("rows.jsonl", &[row.clone(), row])], &tok()).unwrap();
    assert_eq!(p.texts.len(), 1);
    assert_eq!(p.index.len(), 2);
    assert_eq!(p.index[1].feature, 0);
}

#[test]
fn a_floor_context_is_cut_at_4096_tokens_and_refused_over_the_byte_cap() {
    let t = cut_verbatim(&tok(), &long_text()).unwrap();
    assert_eq!(t.tokens.len(), MAX_TOKENS);
    assert!(t.token_cut && !t.byte_cut);
    let over = "a".repeat(synth_career::MAX_CONTEXT_BYTES + 1);
    assert!(
        cut_verbatim(&tok(), &over)
            .unwrap_err()
            .contains("over the render's")
    );
}

#[test]
fn a_floor_row_whose_sha_is_not_its_contexts_is_refused_by_line() {
    let mut row = floor_row("sponsorship", HEADERED);
    row["context_sha256"] = json!("0".repeat(64));
    let e = prepare_floor(&[source("rows.jsonl", &[row])], &tok())
        .err()
        .unwrap();
    assert!(
        e.contains("rows.jsonl line 1") && e.contains("context_sha256"),
        "{e}"
    );
}

#[test]
fn a_floor_directory_is_refused_on_the_pool_path_and_a_pool_directory_on_the_floor_path() {
    let root = temp("floor-paths");
    let floor = root.join("floor");
    let floor_pin = write_floor(&floor, &[floor_row("sponsorship", HEADERED)]);
    let (sources, got) = read_floor(&floor, &floor_pin).unwrap();
    assert_eq!((sources.len(), got.as_str()), (1, floor_pin.as_str()));
    let e = read_sources(Split::Train, &floor, &floor_pin)
        .err()
        .unwrap();
    assert!(e.contains("is not qd-job-pool.v2"), "{e}");

    let pool = root.join("pool-v2");
    let pool_pin = write_pool(
        &pool,
        &[("agreed", &[pool_row(KEY_A, "work_mode", "text")])],
    );
    let e = read_floor(&pool, &pool_pin).err().unwrap();
    assert!(e.contains("is not qd-job-floor.v1"), "{e}");

    let held = root.join("heldout").join("floor");
    let held_pin = write_floor(&held, &[floor_row("sponsorship", HEADERED)]);
    assert!(
        read_floor(&held, &held_pin)
            .err()
            .unwrap()
            .contains("held-out")
    );
}

#[test]
fn a_floor_cache_says_synthetic_and_writes_no_supplement() {
    let root = temp("floor-cache");
    let sources = [source("rows.jsonl", &[floor_row("sponsorship", HEADERED)])];
    let p = prepare_floor(&sources, &tok()).unwrap();
    let vectors = vec![vec![0.25_f32; 4]];
    let identity = Identity {
        split: Split::Train,
        source: TextSource::Synthetic,
        report_sha256: "r".repeat(64),
        tokenizer_sha256: "t".repeat(64),
        config_sha256: "c".repeat(64),
        weights_sha256: "w".repeat(64),
        ojas_head: "a".repeat(40),
        tessl_head: "b".repeat(40),
        tower_prefix: "model.language_model".to_owned(),
    };
    let out = root.join("features");
    let mut report = Value::Null;
    files::write_new_dir(&out, |dir| {
        report = write_outputs(dir, &p, &vectors, 4, &sources, &identity)?;
        Ok(())
    })
    .unwrap();
    let layout: Value =
        serde_json::from_slice(&std::fs::read(out.join("layout.json")).unwrap()).unwrap();
    assert_eq!(layout["j4"]["source"], "synthetic");
    assert!(
        layout["j4"]["render"]
            .as_str()
            .unwrap()
            .starts_with("none:")
    );
    assert!(!out.join("supplement").exists());
    assert!(report.get("supplement").is_none());
    assert_eq!(
        TextSource::parse("synthetic").unwrap(),
        TextSource::Synthetic
    );
    assert!(TextSource::parse("floor").is_err());
}

#[test]
fn floor_lengths_count_per_slot_with_no_forward() {
    let rows = [
        floor_row("sponsorship", HEADERED),
        floor_row("sponsorship", &long_text()),
        floor_row("work_mode", "Title: X\nLocation: Y\n\nRemote."),
    ];
    let v = floor_lengths(&[source("rows.jsonl", &rows)], &tok()).unwrap();
    assert_eq!(v["byte_cut_rows"], 0);
    assert_eq!(v["by_slot"]["sponsorship"]["rows"], 2);
    assert_eq!(v["by_slot"]["sponsorship"]["over_4096"], 1);
    assert_eq!(v["by_slot"]["sponsorship"]["over_3984"], 1);
    assert_eq!(v["by_slot"]["work_mode"]["over_4096"], 0);
    assert!(v["by_slot"]["sponsorship"]["max_tokens"].as_u64().unwrap() > 4096);
}
