//! Tests for [`super`]: the regenerated rows are `posting_forward::draw`'s (first position per
//! key, empty descriptions and over-cap rows left out, even stride), each counted by its export
//! split; pins and the held-out output path are enforced with nothing written; no key reaches
//! the summary or the report.

use super::*;
use std::path::PathBuf;

/// A word-level tokenizer: every whitespace or punctuation piece is one token.
const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#;

fn posting(key: &str, description: &str) -> String {
    json!({"posting": {"key": key, "title": "Engineer", "location": "Remote",
                       "description": description}})
    .to_string()
}

struct Fixture {
    root: PathBuf,
    snapshot_sha: String,
    report_sha: String,
}

impl Fixture {
    fn new(name: &str, report_snapshot_sha: Option<&str>) -> Fixture {
        let root =
            std::env::temp_dir().join(format!("qd-ready-rows-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("split")).unwrap();
        std::fs::create_dir_all(root.join("heldout")).unwrap();
        std::fs::write(root.join("tokenizer.json"), TOKENIZER).unwrap();
        let long = "word ".repeat(MAX_TOKENS + 10);
        let lines = [
            posting("gh:alpha:1", "first text"),
            posting("gh:alpha:2", ""),
            posting("gh:alpha:3", &long),
            posting("gh:alpha:4", "fourth"),
            posting("gh:alpha:1", "first text edited later"),
            posting("gh:alpha:5", "fifth"),
            posting("gh:alpha:6", "sixth"),
            posting("gh:alpha:7", "seventh"),
        ];
        let snapshot = lines.join("\n") + "\n";
        std::fs::write(root.join("snapshot.jsonl"), &snapshot).unwrap();
        let snapshot_sha = sha256_hex(snapshot.as_bytes());
        let placements = [
            json!({"posting_key": "gh:alpha:1", "initial": "train", "split": "train", "export": "train"}),
            json!({"posting_key": "gh:alpha:4", "initial": "train", "split": "val", "export": "val"}),
        ]
        .iter()
        .map(|v| v.to_string() + "\n")
        .collect::<String>();
        std::fs::write(root.join("split").join("placements.jsonl"), &placements).unwrap();
        let report = json!({
            "inputs": {"snapshot_sha256": report_snapshot_sha.unwrap_or(&snapshot_sha)},
            "placements_sha256": sha256_hex(placements.as_bytes()),
        })
        .to_string();
        std::fs::write(root.join("split").join("report.json"), &report).unwrap();
        Fixture {
            root,
            snapshot_sha,
            report_sha: sha256_hex(report.as_bytes()),
        }
    }

    fn run(
        &self,
        out: &str,
        snapshot_sha: &str,
        report_sha: &str,
    ) -> (Result<String, String>, PathBuf) {
        let out_dir = self.root.join(out);
        let got = run(&ReadyRowsArgs {
            snapshot: &self.root.join("snapshot.jsonl"),
            snapshot_sha256: snapshot_sha,
            tokenizer: &self.root.join("tokenizer.json"),
            limit: 2,
            split_dir: &self.root.join("split"),
            split_report_sha256: report_sha,
            out_dir: &out_dir,
        });
        (got, out_dir)
    }
}

#[test]
fn the_rows_are_the_draws_and_each_is_counted_by_its_export_split() {
    let f = Fixture::new("draw", None);
    let (got, out) = f.run("heldout/rows", &f.snapshot_sha, &f.report_sha);
    let msg = got.unwrap();
    // Within the cap, in first-position order: 1, 4, 5, 6, 7 (2 is empty, 3 is over the cap).
    // Five rows down to two: stride 2, rows 0 and 2.
    let rows: Vec<Value> = std::fs::read_to_string(out.join("rows.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let keys: Vec<&str> = rows
        .iter()
        .map(|r| r["posting_key"].as_str().unwrap())
        .collect();
    assert_eq!(keys, ["gh:alpha:1", "gh:alpha:5"]);
    assert_eq!(rows[0]["export"], "train");
    assert_eq!(rows[1]["export"], NO_PLACEMENT);

    // The same rows posting_forward::draw selects for posting-extract.
    let d = draw(
        &f.root.join("snapshot.jsonl"),
        &f.root.join("tokenizer.json"),
        2,
    )
    .unwrap();
    let ids: Vec<&str> = d.selected.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids, keys);

    let report: Value =
        serde_json::from_slice(&std::fs::read(out.join("report.json")).unwrap()).unwrap();
    // One posting per key with a description: 1, 3, 4, 5, 6, 7 (2 is empty; 1's repeat updates
    // its text in place).
    assert_eq!(report["rendered"], 6);
    assert_eq!(report["within_cap"], 5);
    assert_eq!(report["stride"], 2);
    assert_eq!(report["selected"], 2);
    assert_eq!(report["by_export"], json!({"no_placement": 1, "train": 1}));
    assert_eq!(report["at_cap_4096"], 0);
    let rows_bytes = std::fs::read(out.join("rows.jsonl")).unwrap();
    assert_eq!(report["rows_sha256"], sha256_hex(&rows_bytes));
    assert!(msg.contains("by export: no_placement 1, train 1"), "{msg}");

    // No key in the summary or the report; both files read-only.
    let report_text = std::fs::read_to_string(out.join("report.json")).unwrap();
    for needle in ["gh:alpha", "first text"] {
        assert!(!msg.contains(needle), "the summary carries {needle:?}");
        assert!(
            !report_text.contains(needle),
            "the report carries {needle:?}"
        );
    }
    for name in ["rows.jsonl", "report.json"] {
        assert!(
            std::fs::metadata(out.join(name))
                .unwrap()
                .permissions()
                .readonly()
        );
    }
}

#[test]
fn an_unpinned_input_another_snapshot_or_an_unmarked_output_is_refused_with_nothing_written() {
    let f = Fixture::new("refusals", None);
    let (got, out) = f.run("plain-out", &f.snapshot_sha, &f.report_sha);
    assert!(got.unwrap_err().contains("--out-dir"));
    assert!(!out.exists());
    let (got, out) = f.run("heldout/a", &"0".repeat(64), &f.report_sha);
    assert!(got.unwrap_err().contains("the snapshot hashes to"));
    assert!(!out.exists());
    let (got, out) = f.run("heldout/b", &f.snapshot_sha, &"0".repeat(64));
    assert!(got.unwrap_err().contains("the split report hashes to"));
    assert!(!out.exists());

    let other = "1".repeat(64);
    let g = Fixture::new("other-snapshot", Some(&other));
    let (got, out) = g.run("heldout/c", &g.snapshot_sha, &g.report_sha);
    assert!(got.unwrap_err().contains("another snapshot"));
    assert!(!out.exists());

    // An existing output is never overwritten.
    let (got, out) = f.run("heldout/d", &f.snapshot_sha, &f.report_sha);
    got.unwrap();
    let (again, _) = f.run("heldout/d", &f.snapshot_sha, &f.report_sha);
    assert!(again.unwrap_err().contains("exists"));
    assert!(out.join("report.json").exists());
}
