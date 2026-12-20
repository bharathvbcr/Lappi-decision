//! Tests for [`super`]: J2 train lines become per-(posting, slot) rows in three pools through the
//! vani-pool gates as `amendment_2026_11_11_j3_pool` orders, and every line that contradicts
//! itself, is not a jd train line, or comes from an unpinned input refuses the whole run with
//! nothing written.

use super::*;
use crate::job_pairs::D1_MODEL;
use std::path::PathBuf;

const SONNET: &str = "claude-sonnet-5-5";
const HAIKU: &str = "claude-haiku-5-5";

/// A posting of 40 distinct words that shares no 8-gram with another prefix's.
fn text(prefix: &str) -> String {
    (0..40)
        .map(|i| format!("{prefix}w{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// A scratch tree: `pairs/{train.jsonl,report.json}` and `heldout/split/{signatures.json,
/// report.json}`, with the two report pins.
struct Dir {
    root: PathBuf,
    pairs_pin: String,
    split_pin: String,
}

impl Dir {
    fn new(name: &str) -> Dir {
        let root = std::env::temp_dir().join(format!("qd-job-pool-{name}-{}", std::process::id()));
        if root.exists() {
            make_writable(&root);
            std::fs::remove_dir_all(&root).unwrap();
        }
        std::fs::create_dir_all(root.join("pairs")).unwrap();
        let sig = root.join("heldout").join("split").join("signatures.json");
        PostingDoor::build(20260919, &[("held".to_owned(), text("held"))])
            .unwrap()
            .write(&sig)
            .unwrap();
        let sig_sha = sha256_hex(&std::fs::read(&sig).unwrap());
        let split_report = json!({"format": "qd-job-split.v1",
                                  "inputs": {"signatures_sha256": sig_sha}})
        .to_string();
        std::fs::write(
            root.join("heldout").join("split").join("report.json"),
            &split_report,
        )
        .unwrap();
        Dir {
            root,
            pairs_pin: String::new(),
            split_pin: sha256_hex(split_report.as_bytes()),
        }
    }

    fn write_lines(&mut self, lines: &[Value]) {
        let mut body = lines
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        body.push('\n');
        std::fs::write(self.root.join("pairs").join("train.jsonl"), &body).unwrap();
        let report = json!({"format": "qd-job-pairs.v2", "files": {"train.jsonl": {
            "sha256": sha256_hex(body.as_bytes()), "rows": lines.len()}}})
        .to_string();
        std::fs::write(self.root.join("pairs").join("report.json"), &report).unwrap();
        self.pairs_pin = sha256_hex(report.as_bytes());
    }

    fn run_with_contract(
        &self,
        out: &str,
        pairs_pin: &str,
        split_pin: &str,
        slot_contract: Option<&str>,
    ) -> (Result<String, String>, PathBuf) {
        let out_dir = self.root.join(out);
        let got = run(&Inputs {
            pairs_dir: &self.root.join("pairs"),
            pairs_report_sha256: pairs_pin,
            split_dir: &self.root.join("heldout").join("split"),
            split_report_sha256: split_pin,
            out_dir: &out_dir,
            slot_contract,
        });
        (got, out_dir)
    }

    fn run_with(
        &self,
        out: &str,
        pairs_pin: &str,
        split_pin: &str,
    ) -> (Result<String, String>, PathBuf) {
        self.run_with_contract(out, pairs_pin, split_pin, None)
    }

    fn run(&self, out: &str) -> (Result<String, String>, PathBuf) {
        self.run_with(out, &self.pairs_pin, &self.split_pin)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        make_writable(&self.root);
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn make_writable(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries {
        let p = entry.unwrap().path();
        if p.is_dir() {
            make_writable(&p);
        } else {
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
    }
}

fn reader(model: &str, source: &str, slots: &[(&str, &str)]) -> Value {
    let slots: serde_json::Map<String, Value> = slots
        .iter()
        .map(|(s, v)| ((*s).to_owned(), json!(v)))
        .collect();
    json!({"model": model, "tier": Tier::of(model).name(), "source": source, "batch": null,
           "seed": null, "uniform_batch": false, "slots": slots, "lines": {}})
}

/// A train line for `key`: Sonnet and Haiku agree on role_fit (`strong_fit`) and disagree on
/// seniority; d1 reads role_fit and seniority.
fn line(key: &str, body: &str) -> Value {
    json!({
        "posting_key": key, "task": JD_TASK, "split": "train", "stratum": "s",
        "row_version_sha256": sha256_hex(body.as_bytes()), "title": "Data Engineer",
        "location": "Remote", "description": body,
        "readers": [
            reader(SONNET, "teacher_store", &[("role_fit", "strong_fit"), ("seniority", "senior")]),
            reader(HAIKU, "teacher_store", &[("role_fit", "strong_fit"), ("seniority", "mid")]),
            reader(D1_MODEL, "ledger", &[("role_fit", "partial_fit"), ("seniority", "senior")]),
        ],
        "pairs": {
            "role_fit": {"models": [SONNET, HAIKU], "tiers": ["sonnet", "haiku"], "agreed": true},
            "seniority": {"models": [SONNET, HAIKU], "tiers": ["sonnet", "haiku"], "agreed": false},
        },
        "no_pair": {}, "uniform_sample": true, "in_b1": false,
    })
}

fn rows(out: &Path, pool: &str, file: &str) -> Vec<Value> {
    std::fs::read_to_string(out.join(pool).join(file))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn report(out: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(out.join("report.json")).unwrap()).unwrap()
}

#[test]
fn a_train_line_becomes_agreed_and_single_reader_rows_with_its_metadata() {
    let mut d = Dir::new("rows");
    d.write_lines(&[line("k1", &text("a"))]);
    let (got, out) = d.run("pool");
    let summary = got.unwrap();
    assert!(
        summary.contains("rows agreed 1, sonnet_single 2, d1_single 2; stops none"),
        "{summary}"
    );
    let agreed = rows(&out, "agreed", "rows.jsonl");
    let r = &agreed[0];
    assert_eq!(r["source"], VANI_AGREED_SOURCE);
    assert_eq!(r["slot"], "role_fit");
    assert_eq!(r["label"], "strong_fit");
    assert_eq!(r["family_id"], "career.jd_role_fit");
    assert_eq!(r["teacher_pair"], "sonnet+haiku");
    assert_eq!(r["teachers"], json!([SONNET, HAIKU]));
    assert_eq!(r["title"], "Data Engineer");
    assert_eq!(r["location"], "Remote");
    assert_eq!(r["split"], "train");
    assert_eq!(r["weight"], 1.0);
    assert_eq!(r["uniform_sample"], true);
    assert_eq!(r["context"], text("a"));
    // The disagreeing seniority pair is a counted refusal, naming no value.
    let refused = rows(&out, "agreed", "refusals.jsonl");
    assert_eq!(refused.len(), 1);
    assert_eq!(refused[0]["kind"], "disagree");
    assert_eq!(refused[0].as_object().unwrap().len(), 2, "{}", refused[0]);
    // Single-reader pools: one row per slot the reader answered, under their own sources.
    let sonnet = rows(&out, "sonnet_single", "rows.jsonl");
    assert_eq!(sonnet.len(), 2);
    assert!(sonnet.iter().all(|r| r["source"] == SONNET_SINGLE_SOURCE
        && r["teachers"] == json!([SONNET])
        && r["teacher_pair"] == "sonnet"
        && r["weight"] == 1.0));
    let d1 = rows(&out, "d1_single", "rows.jsonl");
    assert_eq!(d1.len(), 2);
    let d1_role = d1.iter().find(|r| r["slot"] == "role_fit").unwrap();
    assert_eq!(d1_role["label"], "partial_fit");
    assert_eq!(d1_role["source"], D1_SINGLE_SOURCE);
    // Three pools never share a row id for one posting and slot.
    let ids: std::collections::BTreeSet<&str> = [&agreed[0], &sonnet[0], &d1[0]]
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids.len(), 3);
    // Files are read-only, and the report names no key, text or value.
    use std::os::unix::fs::PermissionsExt;
    for p in [
        "agreed/rows.jsonl",
        "d1_single/refusals.jsonl",
        "report.json",
    ] {
        let mode = std::fs::metadata(out.join(p)).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o444, "{p}");
    }
    let text_report = std::fs::read_to_string(out.join("report.json")).unwrap();
    for leaked in [
        "\"k1\"",
        "aw0",
        "strong_fit",
        "partial_fit",
        "\"senior\"",
        "Data Engineer",
    ] {
        assert!(!text_report.contains(leaked), "{leaked} in the report");
    }
    let rep = report(&out);
    let seniority = &rep["pools"]["agreed"]["slots"]["seniority"];
    assert_eq!(seniority["refused_by_kind"]["disagree"], 1);
    let role = &rep["pools"]["agreed"]["slots"]["role_fit"];
    assert_eq!(role["admitted_by_teacher_pair"]["sonnet+haiku"], 1);
    assert_eq!(role["redaction_changed"], 0);
    assert_eq!(rep["inputs"]["train_lines"], 1);
    assert_eq!(rep["stops"], json!([]));
}

#[test]
fn title_and_location_are_screened_never_rewritten_and_a_door_hit_is_a_stop() {
    let mut d = Dir::new("screen");
    let mut stray_at = line("k2", &text("b"));
    stray_at["title"] = json!("Engineer @ the lab");
    let mut emailed = line("k3", &text("c"));
    emailed["location"] = json!("Remote, write to jobs@example.com");
    let mut clean = line("k4", &text("d"));
    clean["description"] = json!(format!("{} reach us at hr@example.com", text("d")));
    d.write_lines(&[line("k1", &text("held")), stray_at, emailed, clean]);
    let (got, out) = d.run("pool");
    let summary = got.unwrap();
    assert!(
        summary.contains("5 door refusals where 0 were expected"),
        "{summary}"
    );
    assert!(
        summary.contains("title/location refusals on 2 of 4"),
        "{summary}"
    );
    // k1 is the held-out text. Its seniority pair disagrees before the door is asked, so the
    // agreed pool meets the door once and each single-reader pool twice.
    for (pool, door_refused) in [("agreed", 1), ("sonnet_single", 2), ("d1_single", 2)] {
        let kinds: Vec<String> = rows(&out, pool, "refusals.jsonl")
            .iter()
            .map(|r| r["kind"].as_str().unwrap().to_owned())
            .collect();
        for want in ["title_residual_pii", "location_residual_pii"] {
            assert!(kinds.iter().any(|k| k == want), "{pool}: {kinds:?}");
        }
        assert!(
            kinds.iter().any(|k| k == "near_duplicate_of_held_out"),
            "{pool}: {kinds:?}"
        );
        assert_eq!(
            report(&out)["pools"][pool]["door_refused"],
            door_refused,
            "{pool}"
        );
    }
    // Only k4 gives rows: its description's email is redacted; its title is untouched.
    let k4 = rows(&out, "sonnet_single", "rows.jsonl");
    assert_eq!(k4.len(), 2);
    assert!(!k4[0]["context"].as_str().unwrap().contains("example.com"));
    assert_eq!(k4[0]["title"], "Data Engineer");
    let rep = report(&out);
    assert_eq!(
        rep["pools"]["sonnet_single"]["slots"]["role_fit"]["redaction_changed"],
        1
    );
    assert_eq!(rep["title_location_refused_lines"]["title_residual_pii"], 1);
    assert_eq!(
        rep["title_location_refused_lines"]["location_residual_pii"],
        1
    );
    assert_eq!(rep["stops"].as_array().unwrap().len(), 2);
}

#[test]
fn a_single_reader_row_comes_only_from_that_readers_own_store() {
    let mut d = Dir::new("store");
    let mut retriaged = line("k1", &text("a"));
    retriaged["readers"][0]["source"] = json!("retriage_store");
    retriaged["readers"][2]["source"] = json!("teacher_store");
    d.write_lines(&[retriaged]);
    let (got, out) = d.run("pool");
    let summary = got.unwrap();
    assert!(
        summary.contains("sonnet_single 0, d1_single 0"),
        "{summary}"
    );
    assert_eq!(rows(&out, "agreed", "rows.jsonl").len(), 1);
}

#[test]
fn a_line_that_contradicts_itself_or_is_not_a_jd_train_line_refuses_the_whole_run() {
    let mut d = Dir::new("refuse");
    let mut flipped = line("k1", &text("a"));
    flipped["pairs"]["seniority"]["agreed"] = json!(true);
    let mut val = line("k1", &text("a"));
    val["split"] = json!("val");
    let mut kb = line("k1", &text("a"));
    kb["task"] = json!("career.kb_match");
    let mut orphan = line("k1", &text("a"));
    orphan["pairs"]["role_fit"]["models"] = json!([SONNET, "claude-opus-5-5"]);
    let mut twice = line("k1", &text("a"));
    twice["pairs"]["role_fit"]["models"] = json!([SONNET, SONNET]);
    let mut no_claude = line("k1", &text("a"));
    no_claude["readers"][0] = reader("local-d3", "ledger", &[("role_fit", "partial_fit")]);
    no_claude["pairs"]["role_fit"] =
        json!({"models": [D1_MODEL, "local-d3"], "tiers": ["d1", "other"], "agreed": true});
    for (name, bad, want) in [
        ("flipped", flipped, "agreed flag"),
        ("val", val, "split is not train"),
        ("kb", kb, "kb_match lines are not pooled"),
        ("orphan", orphan, "which has no role_fit value"),
        ("twice", twice, "one model twice"),
        ("no-claude", no_claude, "no Claude-tier reader"),
    ] {
        d.write_lines(&[bad]);
        let (got, out) = d.run(name);
        let err = got.unwrap_err();
        assert!(err.contains(want), "{name}: {err}");
        assert!(!out.exists(), "{name} wrote output");
    }
}

#[test]
fn unpinned_reports_edited_lines_another_door_or_a_held_out_output_are_refused() {
    let mut d = Dir::new("pins");
    d.write_lines(&[line("k1", &text("a"))]);
    let other = "0".repeat(64);
    let err = d.run_with("p1", &other, &d.split_pin).0.unwrap_err();
    assert!(err.contains("the pairs report hashes to"), "{err}");
    let err = d.run_with("p2", &d.pairs_pin, &other).0.unwrap_err();
    assert!(err.contains("the split report hashes to"), "{err}");
    let path = d.root.join("pairs").join("train.jsonl");
    let edited = std::fs::read_to_string(&path)
        .unwrap()
        .replace("strong_fit", "partial_fit");
    std::fs::write(&path, edited).unwrap();
    let err = d.run("p3").0.unwrap_err();
    assert!(err.contains("not the pairs report's"), "{err}");
    d.write_lines(&[line("k1", &text("a"))]);
    let sig = d.root.join("heldout").join("split").join("signatures.json");
    let original = std::fs::read(&sig).unwrap();
    make_writable(&d.root);
    std::fs::write(&sig, [&original[..], b" "].concat()).unwrap();
    let err = d.run("p4").0.unwrap_err();
    assert!(err.contains("not the split report's"), "{err}");
    std::fs::write(&sig, &original).unwrap();
    let err = d.run("heldout/pool").0.unwrap_err();
    assert!(err.contains("held-out marker"), "{err}");
    for name in ["p1", "p2", "p3", "p4", "heldout/pool"] {
        assert!(!d.root.join(name).exists(), "{name} wrote output");
    }
    assert!(d.run("ok").0.is_ok());
}

#[test]
fn a_numeric_job_id_in_the_key_is_not_a_phone_number_and_gives_rows_in_all_three_pools() {
    // amendment_2026_11_13_j3_key_screen: a digits-only run in a posting key is an identifier.
    let mut d = Dir::new("numeric-key");
    d.write_lines(&[line("gh:acme:4012345678", &text("n"))]);
    let (got, out) = d.run("pool");
    let summary = got.unwrap();
    assert!(
        summary.contains("rows agreed 1, sonnet_single 2, d1_single 2; stops none"),
        "{summary}"
    );
    assert_eq!(report(&out)["format"], "qd-job-pool.v2");
    assert_eq!(report(&out)["text_mode"], vani_pool::TEXT_SCREEN_MODE);
    let door = PostingDoor::build(20260919, &[("held".to_owned(), text("held"))]).unwrap();
    let got = vani_pool::gate(
        "gh:acme:4012345678",
        "role_fit",
        &text("n"),
        &["a"],
        "x",
        &door,
    );
    assert!(got.is_ok(), "{got:?}");
}

#[test]
fn a_key_with_an_email_a_formatted_phone_or_a_secret_is_still_refused_by_field_and_kind() {
    let mut d = Dir::new("bad-keys");
    d.write_lines(&[
        line("gh:jobs@acme.com:1", &text("e")),
        line("gh:acme:+1 415 555 1234", &text("p")),
        line("gh:acme:415-555-1234", &text("q")),
        line("gh:acme:ghp_abcdefghijklmnopqrstuvwxyz0123", &text("s")),
    ]);
    let (got, out) = d.run("pool");
    let summary = got.unwrap();
    assert!(
        summary.contains("rows agreed 0, sonnet_single 0, d1_single 0"),
        "{summary}"
    );
    let refused = rows(&out, "sonnet_single", "refusals.jsonl");
    let residual_fields: Vec<(&str, Vec<&str>)> = refused
        .iter()
        .filter(|r| r["kind"] == "residual_pii")
        .map(|r| {
            let kinds = r["residual_kinds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|k| k.as_str().unwrap())
                .collect();
            (r["field"].as_str().unwrap(), kinds)
        })
        .collect();
    // Two slots per line: email key, +1 key, dashed key; the secret key is kind `secret`.
    assert_eq!(residual_fields.len(), 6, "{refused:?}");
    assert!(residual_fields.iter().all(|(f, _)| *f == "posting_key"));
    assert_eq!(
        residual_fields
            .iter()
            .filter(|(_, k)| *k == ["email"])
            .count(),
        2
    );
    assert_eq!(
        residual_fields
            .iter()
            .filter(|(_, k)| *k == ["phone"])
            .count(),
        4
    );
    let secrets = refused.iter().filter(|r| r["kind"] == "secret").count();
    assert_eq!(secrets, 2, "{refused:?}");
    let role = &report(&out)["pools"]["sonnet_single"]["slots"]["role_fit"];
    assert_eq!(role["refused_by_field_kind"]["posting_key:email"], 1);
    assert_eq!(role["refused_by_field_kind"]["posting_key:phone"], 2);
    assert_eq!(role["refused_by_field_kind"]["posting_key:secret"], 1);
}

#[test]
fn a_residual_refusal_record_names_its_field_and_kinds_and_nothing_else() {
    let mut d = Dir::new("record");
    let mut stray = line("k1", &text("a"));
    stray["description"] = json!(format!("{} ping @ the team", text("a")));
    let mut titled = line("k2", &text("b"));
    titled["title"] = json!("Engineer 4155551234");
    d.write_lines(&[stray, titled]);
    let (got, out) = d.run("pool");
    got.unwrap();
    let refused = rows(&out, "agreed", "refusals.jsonl");
    let rec = refused
        .iter()
        .find(|r| r["kind"] == "residual_pii")
        .expect("a residual refusal");
    let keys: std::collections::BTreeSet<&str> = rec
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        ["field", "id", "kind", "residual_kinds"]
            .into_iter()
            .collect()
    );
    assert_eq!(rec["field"], "context");
    assert_eq!(rec["residual_kinds"], json!(["email"]));
    let rep = report(&out);
    assert_eq!(
        rep["pools"]["agreed"]["slots"]["role_fit"]["refused_by_field_kind"]["context:email"],
        1
    );
    // A ten-digit run in a title is still refused: free text keeps the full screen.
    assert_eq!(rep["title_location_refused_lines"]["title_residual_pii"], 1);
    assert_eq!(
        rep["title_location_refused_by_field_kind"]["title:phone"],
        1
    );
    for r in &refused {
        if r["kind"] != "residual_pii" {
            assert_eq!(r.as_object().unwrap().len(), 2, "{r}");
        }
    }
}

#[test]
fn the_shared_gate_refuses_no_teacher_and_three_teachers() {
    let door = PostingDoor::build(20260919, &[("held".to_owned(), text("held"))]).unwrap();
    for teachers in [&[][..], &["a", "b", "c"][..]] {
        let got = vani_pool::gate("k", "role_fit", &text("a"), teachers, "x", &door);
        assert!(
            matches!(got, Err(Refusal::ReadingCount(n)) if n == teachers.len()),
            "{got:?}"
        );
    }
    assert!(vani_pool::gate("k", "role_fit", &text("a"), &["a"], "x", &door).is_ok());
}

fn line_with_domain_fit(key: &str, body: &str) -> Value {
    json!({
        "posting_key": key, "task": JD_TASK, "split": "train", "stratum": "s",
        "row_version_sha256": sha256_hex(body.as_bytes()), "title": "Staff ML Engineer",
        "location": "Remote", "description": body,
        "readers": [
            reader(
                SONNET,
                "teacher_store",
                &[
                    ("role_fit", "mismatch_seniority"),
                    ("seniority", "staff_plus"),
                    ("domain_fit", "strong_fit"),
                ],
            ),
            reader(
                HAIKU,
                "teacher_store",
                &[
                    ("role_fit", "mismatch_seniority"),
                    ("seniority", "staff_plus"),
                    ("domain_fit", "strong_fit"),
                ],
            ),
            reader(
                D1_MODEL,
                "ledger",
                &[
                    ("role_fit", "mismatch_seniority"),
                    ("seniority", "staff_plus"),
                    ("domain_fit", "partial_fit"),
                ],
            ),
        ],
        "pairs": {
            "role_fit": {"models": [SONNET, HAIKU], "tiers": ["sonnet", "haiku"], "agreed": true},
            "seniority": {"models": [SONNET, HAIKU], "tiers": ["sonnet", "haiku"], "agreed": true},
            "domain_fit": {"models": [SONNET, HAIKU], "tiers": ["sonnet", "haiku"], "agreed": true},
        },
        "no_pair": {}, "uniform_sample": true, "in_b1": false,
    })
}

#[test]
fn v2_five_slot_contract_emits_domain_fit_into_all_three_pools_and_report() {
    let mut d = Dir::new("v2-5slot");
    d.write_lines(&[line_with_domain_fit("k1", &text("v2post"))]);
    let (got, out) = d.run_with_contract("pool-v2", &d.pairs_pin, &d.split_pin, Some("v2-5slot"));
    got.unwrap();

    for pool in ["agreed", "sonnet_single", "d1_single"] {
        let pool_rows = rows(&out, pool, "rows.jsonl");
        let df = pool_rows
            .iter()
            .find(|r| r["slot"] == "domain_fit")
            .unwrap_or_else(|| panic!("{pool} missing domain_fit row"));
        assert_eq!(df["family_id"], "career.jd_domain_fit");
        if pool == "d1_single" {
            assert_eq!(df["label"], "partial_fit");
        } else {
            assert_eq!(df["label"], "strong_fit");
        }
    }

    let rep = report(&out);
    assert_eq!(rep["slot_contract"], "v2-5slot");
    assert_eq!(rep["fixture_version"], 3);
    for pool in ["agreed", "sonnet_single", "d1_single"] {
        assert_eq!(rep["pools"][pool]["slots"]["domain_fit"]["admitted"], 1);
    }
}

#[test]
fn v1_four_slot_contract_fails_closed_on_domain_fit_without_writing_outputs() {
    let mut d = Dir::new("v1-refuses-domain-fit");
    d.write_lines(&[line_with_domain_fit("k1", &text("v2post"))]);
    let (got, out) = d.run_with_contract("pool-v1", &d.pairs_pin, &d.split_pin, Some("v1-4slot"));
    let err = got.unwrap_err();
    assert!(
        err.contains("domain_fit") && err.contains("v1-4slot"),
        "unexpected error: {err}"
    );
    assert!(!out.exists(), "refused run must not write output dir");
}

#[test]
fn v2_five_slot_contract_fails_closed_on_unknown_sixth_slot() {
    let mut d = Dir::new("v2-refuses-sixth");
    let mut l = line_with_domain_fit("k1", &text("v2post"));
    l["pairs"]["unknown_sixth"] =
        json!({"models": [SONNET, HAIKU], "tiers": ["sonnet", "haiku"], "agreed": true});
    d.write_lines(&[l]);
    let (got, out) = d.run_with_contract("pool-v2", &d.pairs_pin, &d.split_pin, Some("v2-5slot"));
    let err = got.unwrap_err();
    assert!(
        err.contains("unknown_sixth") && err.contains("v2-5slot"),
        "unexpected error: {err}"
    );
    assert!(!out.exists(), "refused run must not write output dir");
}

#[test]
fn url_redaction_increments_redaction_changed_and_records_url_count() {
    let mut d = Dir::new("url-redaction-counter");
    let body = format!(
        "{} Connect at https://www.linkedin.com/in/jane-doe-123 today",
        text("urlpost")
    );
    d.write_lines(&[line("k1", &body)]);
    let (got, out) = d.run("pool");
    got.unwrap();
    let rep = report(&out);
    assert_eq!(
        rep["pools"]["agreed"]["slots"]["role_fit"]["redaction_changed"],
        1
    );
    let admitted = rows(&out, "agreed", "rows.jsonl");
    assert_eq!(admitted[0]["redaction"]["urls"], 1);
    assert!(admitted[0]["context"].as_str().unwrap().contains("[URL]"));
}
