//! Tests for [`super`]: the amendment's pair rule and row version, reading admission (ledger
//! and stores), owner labels, render ambiguity, and the two commands end to end.

use super::*;
use std::path::PathBuf;

const SONNET: &str = "claude-sonnet-5-5";
const HAIKU: &str = "claude-haiku-5-5";

fn rec(model: &str, source: Source, order: u64, version: &str, slots: &[(&str, &str)]) -> Record {
    Record {
        key: "k".into(),
        task: JD_TASK,
        model: model.into(),
        source,
        order,
        version: version.into(),
        slots: slots
            .iter()
            .map(|(s, v)| ((*s).to_owned(), (*v).to_owned()))
            .collect(),
        batch: None,
        prompt_binding: None,
        prompt_hash: None,
    }
}

fn line_readers(records: &[Record]) -> Vec<LineReader> {
    let readers = readers_of(records);
    let v = row_version(&readers).unwrap();
    readers.iter().filter_map(|r| reading_of(r, &v)).collect()
}

fn pair_models(lrs: &[LineReader], slot: &str) -> (String, String) {
    match pair_for(lrs, slot) {
        PairOutcome::Pair { first, second } => {
            (lrs[first].model.clone(), lrs[second].model.clone())
        }
        other => panic!("no pair: {other:?}"),
    }
}

#[test]
fn the_pair_is_the_two_highest_tiers_and_ignores_the_third_reader_whatever_the_values() {
    for values in [["a", "a", "b"], ["a", "b", "a"], ["b", "a", "a"]] {
        let rs = vec![
            rec(
                D1_MODEL,
                Source::Ledger,
                10,
                "v1",
                &[("role_fit", values[0])],
            ),
            rec(HAIKU, Source::Teacher, 20, "v1", &[("role_fit", values[1])]),
            rec(
                SONNET,
                Source::Teacher,
                30,
                "v1",
                &[("role_fit", values[2])],
            ),
        ];
        let lrs = line_readers(&rs);
        assert_eq!(
            pair_models(&lrs, "role_fit"),
            (SONNET.to_string(), HAIKU.to_string())
        );
        // Shuffled input gives the same pair.
        let mut rev = rs.clone();
        rev.reverse();
        assert_eq!(
            pair_models(&line_readers(&rev), "role_fit"),
            (SONNET.to_string(), HAIKU.to_string())
        );
    }
}

#[test]
fn a_lower_reader_enters_only_where_a_higher_one_is_absent_for_the_slot() {
    let rs = vec![
        rec(
            SONNET,
            Source::Teacher,
            30,
            "v1",
            &[("role_fit", "a"), ("work_mode", "x")],
        ),
        rec(HAIKU, Source::Teacher, 20, "v1", &[("work_mode", "x")]),
        rec(D1_MODEL, Source::Ledger, 10, "v1", &[("role_fit", "b")]),
    ];
    let lrs = line_readers(&rs);
    assert_eq!(
        pair_models(&lrs, "role_fit"),
        (SONNET.to_string(), D1_MODEL.to_string())
    );
    assert_eq!(
        pair_models(&lrs, "work_mode"),
        (SONNET.to_string(), HAIKU.to_string())
    );
    assert_eq!(pair_for(&lrs, "seniority"), PairOutcome::NoReader);
    let d1_only = vec![
        rec(D1_MODEL, Source::Ledger, 10, "v1", &[("role_fit", "b")]),
        rec("local-d3", Source::Ledger, 11, "v1", &[("role_fit", "b")]),
    ];
    assert_eq!(
        pair_for(&line_readers(&d1_only), "role_fit"),
        PairOutcome::NoClaudeTier
    );
    let single = vec![rec(SONNET, Source::Teacher, 1, "v1", &[("role_fit", "a")])];
    assert_eq!(
        pair_for(&line_readers(&single), "role_fit"),
        PairOutcome::SingleReader
    );
}

#[test]
fn the_row_version_is_the_top_readers_current_text_and_no_slot_decides_it() {
    // Sonnet's last row is of v2 and abstained on every slot: the row is still v2.
    let rs = vec![
        rec(SONNET, Source::Teacher, 5, "v1", &[("role_fit", "a")]),
        rec(SONNET, Source::Teacher, 9, "v2", &[]),
        rec(HAIKU, Source::Teacher, 7, "v1", &[("role_fit", "a")]),
        rec(D1_MODEL, Source::Ledger, 3, "v2", &[("role_fit", "c")]),
        rec(
            D1_MODEL,
            Source::Ledger,
            8,
            "v2",
            &[("seniority", "senior")],
        ),
    ];
    let readers = readers_of(&rs);
    assert_eq!(row_version(&readers).as_deref(), Some("v2"));
    let lrs: Vec<LineReader> = readers.iter().filter_map(|r| reading_of(r, "v2")).collect();
    // Haiku read only v1: not in the row.
    assert!(lrs.iter().all(|l| l.model != HAIKU));
    let d1 = lrs.iter().find(|l| l.model == D1_MODEL).unwrap();
    // d1's slots come from its latest event of the version that carries each slot.
    assert_eq!(d1.slots["role_fit"], "c");
    assert_eq!(d1.slots["seniority"], "senior");
    assert_eq!((d1.lines["role_fit"], d1.lines["seniority"]), (3, 8));
    assert_eq!(pair_for(&lrs, "role_fit"), PairOutcome::SingleReader);
    // A teacher reader's reading is its last row of the version, whole: an older row of the
    // same version is never mixed in.
    let rereads = vec![
        rec(
            SONNET,
            Source::Teacher,
            1,
            "v1",
            &[("role_fit", "a"), ("seniority", "mid")],
        ),
        rec(SONNET, Source::Teacher, 2, "v1", &[("role_fit", "b")]),
    ];
    let lrs = line_readers(&rereads);
    assert_eq!(lrs[0].slots.len(), 1);
    assert_eq!(lrs[0].slots["role_fit"], "b");
}

#[test]
fn one_model_from_two_sources_keeps_the_higher_source_only() {
    let rs = vec![
        rec(SONNET, Source::Retriage, 50, "v1", &[("role_fit", "a")]),
        rec(SONNET, Source::Teacher, 10, "v1", &[("role_fit", "b")]),
        rec(
            "Claude-Sonnet-5-5",
            Source::Teacher,
            11,
            "v1",
            &[("seniority", "mid")],
        ),
    ];
    let readers = readers_of(&rs);
    assert_eq!(
        readers.len(),
        1,
        "one model id, compared case-insensitively"
    );
    assert_eq!(readers[0].source, Source::Teacher);
    assert_eq!(readers[0].records.len(), 2);
}

#[test]
fn production_eligible_reads_sonnets_last_row_of_the_version_whole() {
    // A later Sonnet row of v1 that did not answer role_fit makes the flag unknown, even though
    // an earlier row of v1 answered it. Haiku, retriage and the other version do not enter.
    let rs = vec![
        rec(
            SONNET,
            Source::Teacher,
            1,
            "v1",
            &[("role_fit", "strong_fit")],
        ),
        rec(SONNET, Source::Teacher, 4, "v1", &[("seniority", "mid")]),
        rec(
            HAIKU,
            Source::Teacher,
            6,
            "v1",
            &[("role_fit", "strong_fit")],
        ),
        rec(
            SONNET,
            Source::Retriage,
            9,
            "v1",
            &[("role_fit", "strong_fit")],
        ),
        rec(
            SONNET,
            Source::Teacher,
            2,
            "v2",
            &[("role_fit", "partial_fit")],
        ),
        rec(
            SONNET,
            Source::Teacher,
            7,
            "v2",
            &[("role_fit", "mismatch_domain")],
        ),
        rec(
            SONNET,
            Source::Teacher,
            3,
            "v3",
            &[("role_fit", "partial_fit")],
        ),
    ];
    let got = sonnet_role_fit(&rs);
    assert_eq!(got.get(&("k", "v1")), Some(&None));
    assert_eq!(got.get(&("k", "v2")), Some(&Some("mismatch_domain")));
    assert_eq!(got.get(&("k", "v3")), Some(&Some("partial_fit")));
    assert_eq!(got.len(), 3);

    let long = "word ".repeat(KB_MIN_WORDS);
    let short = "word ".repeat(KB_MIN_WORDS - 1);
    assert_eq!(production_eligible(None, &long), None);
    assert_eq!(
        production_eligible(Some("mismatch_domain"), &long),
        Some(false)
    );
    assert_eq!(
        production_eligible(Some("partial_fit"), &short),
        Some(false)
    );
    assert_eq!(production_eligible(Some("partial_fit"), &long), Some(true));
}

#[test]
fn timestamps_with_offsets_and_fractions_land_on_the_utc_day() {
    assert_eq!(utc_day("2026-10-21T23:00:00-05:00").unwrap(), "2026-10-22");
    assert_eq!(
        utc_day("2026-11-09T23:59:59.999999Z").unwrap(),
        "2026-11-09"
    );
    assert_eq!(utc_day("2026-11-10T00:30:00+01:00").unwrap(), "2026-11-09");
    assert!(
        utc_micros("2026-11-09T23:59:59.5Z").unwrap() > utc_micros("2026-11-09T23:59:59Z").unwrap()
    );
    for bad in [
        "2026-11-09",
        "2026-13-01T00:00:00Z",
        "2026-11-09T00:00:00",
        "x",
    ] {
        assert!(utc_micros(bad).is_err(), "{bad}");
    }
    assert_eq!(Tier::of("claude-opus-5-5"), Tier::Opus);
    assert_eq!(Tier::of(HAIKU), Tier::Haiku);
    assert_eq!(Tier::of(D1_MODEL), Tier::D1);
    assert_eq!(Tier::of("local-vllm-d3-mini-q8_0-combined"), Tier::Other);
    let m = "or=liquid/d1-ultra;llm=anthropic/claude-opus-5-5;lappi=off;ctx=abc";
    assert_eq!(model_part(m, "or"), Some("liquid/d1-ultra"));
    assert_eq!(model_part(m, "ctx"), Some("abc"));
    assert_eq!(model_part("ctx=", "ctx"), None);
}

fn options() -> BTreeMap<String, BTreeSet<String>> {
    let mut o = BTreeMap::new();
    for (slot, vals) in [
        (
            "role_fit",
            &["strong_fit", "partial_fit", "mismatch_domain"][..],
        ),
        ("seniority", &["senior", "mid"][..]),
        ("sponsorship", &["not_stated"][..]),
        ("work_mode", &["remote", "onsite"][..]),
    ] {
        o.insert(
            slot.to_owned(),
            vals.iter().map(|v| (*v).to_owned()).collect(),
        );
    }
    o
}

const CTX: &str = "or=liquid/d1-ultra;llm=anthropic/claude-opus-5-5;lappi=off;ctx=c1";

fn event(key: &str, at: &str, desc: Option<&str>, ann: Value) -> String {
    let mut ev = json!({"v": 1, "key": key, "at": at, "status": "triaged", "reason": "",
                        "annotations": ann});
    if let Some(d) = desc {
        ev["posting"] = json!({"key": key, "description": d, "company": "Acme ", "title": "T",
                               "location": "L", "seen_at": at,
                               "url": format!("https://x.test/{key}")});
    }
    ev.to_string()
}

fn d1_ann(extra: Value) -> Value {
    let mut a = json!({
        "triage.model": CTX,
        "triage.role_fit": "strong_fit", "triage.role_fit.backend": "d1-ultra",
        "triage.role_fit.reading": "answered",
        "triage.role_fit.shadow": "partial_fit", "triage.role_fit.shadow_backend": "escalate",
        "triage.role_fit.shadow_reading": "answered",
        "triage.seniority": "senior", "triage.seniority.backend": "title",
        "triage.seniority.reading": "answered",
    });
    for (k, v) in extra.as_object().expect("an object") {
        a[k] = v.clone();
    }
    a
}

#[test]
fn the_ledger_admits_only_d1_inside_the_window_and_never_the_escalate_shadow() {
    let lines = [
        event(
            "k1",
            "2026-10-21T23:00:00-05:00",
            Some("text one"),
            d1_ann(json!({})),
        ),
        event(
            "k1",
            "2026-10-25T10:00:00-05:00",
            None,
            d1_ann(json!({"triage.role_fit": "mismatch_domain"})),
        ),
        event(
            "k2",
            "2026-10-20T10:00:00Z",
            Some("text two"),
            d1_ann(json!({})),
        ),
        event(
            "k3",
            "2026-10-25T10:00:00Z",
            Some("text three"),
            d1_ann(json!({"triage.inherited_from": "k1"})),
        ),
        event(
            "k4",
            "2026-10-25T10:00:00Z",
            Some("text four"),
            d1_ann(json!({"triage.role_fit.reading": "abstained"})),
        ),
        event(
            "k5",
            "2026-10-25T10:00:00Z",
            Some("text five"),
            d1_ann(json!({"triage.role_fit": "not_an_option"})),
        ),
        event(
            "k6",
            "2026-10-25T10:00:00Z",
            Some("text six"),
            d1_ann(json!({"triage.model": "or=other/model;ctx=c1"})),
        ),
    ]
    .join("\n");
    let mut tally = Tally::default();
    let got = read_ledger(lines.as_bytes(), &options(), &mut tally).unwrap();
    assert_eq!(got.records.len(), 2, "{:?}", got.records);
    let last = got.records.last().unwrap();
    assert_eq!(last.key, "k1");
    assert_eq!(last.slots["role_fit"], "mismatch_domain");
    assert_eq!(last.version, sha256_hex(b"text one"));
    assert!(
        got.records
            .iter()
            .all(|r| r.model == D1_MODEL && r.source == Source::Ledger)
    );
    assert_eq!(got.ctx.as_deref(), Some("c1"));
    let g = "ledger_primary:role_fit";
    assert_eq!(tally.get(g, "outside_hashless_window"), 1);
    assert_eq!(tally.get(g, "inherited_copy"), 1);
    assert_eq!(tally.get(g, "not_answered:abstained"), 1);
    assert_eq!(tally.get(g, "value_not_an_option"), 1);
    assert_eq!(tally.get(g, "triage_model_not_d1"), 1);
    assert_eq!(
        tally.get("ledger_shadow:role_fit", "not_admitted:escalate"),
        7
    );
    assert_eq!(
        tally.get("ledger_primary:seniority", "backend_not_admitted:title"),
        7
    );
    // Two ctx values among admitted readings refuse the whole run.
    let two = [
        event("a", "2026-10-25T10:00:00Z", Some("t a"), d1_ann(json!({}))),
        event(
            "b",
            "2026-10-25T10:00:00Z",
            Some("t b"),
            d1_ann(json!({"triage.model": "or=liquid/d1-ultra;ctx=c2"})),
        ),
    ]
    .join("\n");
    assert!(read_ledger(two.as_bytes(), &options(), &mut Tally::default()).is_err());
}

#[test]
fn a_kept_edit_whose_basis_is_not_what_the_triage_read_drops_the_keys_ledger_readings() {
    let lines = [
        event(
            "ok",
            "2026-10-25T10:00:00Z",
            Some("v1"),
            json!({"desc_hash": "h1"}),
        ),
        event("ok", "2026-10-25T11:00:00Z", None, d1_ann(json!({}))),
        event(
            "ok",
            "2026-10-26T10:00:00Z",
            Some("v1 edited"),
            json!({"desc_hash": "h2", "triage.kept_across_edit": "0.97",
                   "triage.basis_hash": "h1"}),
        ),
        event(
            "bad",
            "2026-10-25T10:00:00Z",
            Some("w1"),
            json!({"desc_hash": "g1"}),
        ),
        event("bad", "2026-10-25T11:00:00Z", None, d1_ann(json!({}))),
        event(
            "bad",
            "2026-10-25T12:00:00Z",
            Some("w2"),
            json!({"desc_hash": "g2"}),
        ),
        event(
            "bad",
            "2026-10-26T10:00:00Z",
            Some("w2 edited"),
            json!({"desc_hash": "g3", "triage.kept_across_edit": "0.95",
                   "triage.basis_hash": "g2"}),
        ),
    ]
    .join("\n");
    let mut tally = Tally::default();
    let got = read_ledger(lines.as_bytes(), &options(), &mut tally).unwrap();
    assert_eq!(got.kept_events_match, 1);
    assert_eq!(got.kept_events_mismatch, 1);
    assert_eq!(got.keys_excluded_by_kept_check, 1);
    let keys: Vec<&str> = got.records.iter().map(|r| r.key.as_str()).collect();
    assert_eq!(keys, ["ok"]);
    assert_eq!(got.records[0].version, sha256_hex(b"v1"));
}

fn bindings() -> Bindings {
    Bindings {
        format: PREREG_FORMAT_V1,
        jd_fixture_sha256: "f".repeat(64),
        jd_prompt_hash: "a".repeat(64),
        jd_domain_fit_prompt_hash: None,
        domain_fit_options: None,
        kb_fixture_sha256: KB_FIXTURE_SHA256.into(),
        kb_prompt_hash: "b".repeat(64),
        kb_focused_prompt_hash: None,
        kb_digest_sha256: "d".repeat(64),
    }
}

fn store_row(b: &Bindings, key: &str, model: &str, at: &str, sha: &str, slots: Value) -> String {
    json!({"v": 1, "key": key, "model": model, "at": at, "prompt_hash": b.jd_prompt_hash,
           "fixture_sha": b.jd_fixture_sha256, "text_sha256": sha, "slots": slots})
    .to_string()
}

fn kb_row(b: &Bindings, key: &str, model: &str, sha: &str, value: &str) -> String {
    json!({"v": 1, "key": key, "model": model, "at": "2026-11-10T03:10:00Z",
           "task": KB_TASK, "prompt_hash": b.kb_prompt_hash, "fixture_sha": b.kb_fixture_sha256,
           "kb_digest_sha": b.kb_digest_sha256, "text_sha256": sha,
           "slots": {"kb_match": {"reading": "answered", "value": value}}})
    .to_string()
}

fn batches_for_test(dir: &Path) -> (PathBuf, Vec<Batch>) {
    std::fs::write(dir.join("S1.txt"), "2026-11-09T21:10:19Z\n").unwrap();
    std::fs::write(dir.join("H1.txt"), "2026-11-09T21:16:10Z\n").unwrap();
    std::fs::write(dir.join("S2.txt"), "2026-11-09T21:24:26Z\n").unwrap();
    std::fs::write(dir.join("K1.txt"), "2026-11-10T03:05:00Z\n").unwrap();
    let table = json!({"format": "lappi-job-teacher-batches.v1", "batches": [
        {"name": "census", "task": JD_TASK, "model": HAIKU, "started_utc": null,
         "started_file": null, "seed": null, "uniform_sample": false},
        {"name": "S1", "task": JD_TASK, "model": SONNET, "started_utc": "2026-11-09T21:10:19Z",
         "started_file": "S1.txt", "seed": 1, "uniform_sample": true},
        {"name": "H1", "task": JD_TASK, "model": HAIKU, "started_utc": "2026-11-09T21:16:10Z",
         "started_file": "H1.txt", "seed": null, "uniform_sample": false},
        {"name": "S2", "task": JD_TASK, "model": SONNET, "started_utc": "2026-11-09T21:24:26Z",
         "started_file": "S2.txt", "seed": 2, "uniform_sample": true},
        {"name": "K1", "task": KB_TASK, "model": SONNET, "started_utc": "2026-11-10T03:05:00Z",
         "started_file": "K1.txt", "seed": null, "uniform_sample": false}]});
    let path = dir.join("batches.json");
    std::fs::write(&path, table.to_string()).unwrap();
    let loaded = load_batches(&path).unwrap();
    (path, loaded)
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("qd-job-pairs-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn batches_follow_start_times_and_a_moved_start_refuses_the_table() {
    let dir = scratch("batches");
    let (path, b) = batches_for_test(&dir);
    let at = |s: &str| utc_micros(s).unwrap();
    assert_eq!(
        batch_of(&b, JD_TASK, SONNET, at("2026-11-09T21:20:00Z")),
        "S1"
    );
    assert_eq!(
        batch_of(&b, JD_TASK, SONNET, at("2026-11-09T21:30:00Z")),
        "S2"
    );
    assert_eq!(
        batch_of(&b, JD_TASK, HAIKU, at("2026-10-22T03:00:00Z")),
        "before_audit"
    );
    assert_eq!(
        batch_of(&b, KB_TASK, SONNET, at("2026-11-10T03:10:00Z")),
        "K1"
    );
    std::fs::write(dir.join("S2.txt"), "2026-11-09T21:24:27Z\n").unwrap();
    assert!(load_batches(&path).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

fn versions_of(pairs: &[(&str, &str)]) -> HashMap<String, BTreeMap<String, VersionInfo>> {
    let mut out: HashMap<String, BTreeMap<String, VersionInfo>> = HashMap::new();
    for (key, text) in pairs {
        out.entry((*key).to_owned()).or_default().insert(
            sha256_hex(text.as_bytes()),
            VersionInfo {
                text: (*text).to_owned(),
                title: String::new(),
                location: String::new(),
                ambiguous: false,
            },
        );
    }
    out
}

#[test]
fn a_store_row_is_admitted_at_record_level_and_a_slot_is_present_only_with_an_option() {
    let dir = scratch("store");
    let (_, batches) = batches_for_test(&dir);
    let b = bindings();
    let v1 = sha256_hex(b"text one");
    let versions = versions_of(&[("k1", "text one")]);
    let slots = json!({"role_fit": {"reading": "answered", "value": "strong_fit"},
                       "seniority": {"reading": "abstained"},
                       "sponsorship": {"reading": "answered", "value": " "},
                       "work_mode": {"reading": "answered", "value": "hybrid-ish"}});
    let base = store_row(&b, "k1", SONNET, "2026-11-09T21:20:00Z", &v1, slots);
    let with = |field: &str, value: &str| {
        let mut v: Value = serde_json::from_str(&base).unwrap();
        v[field] = json!(value);
        v.to_string()
    };
    let lines = [
        base.clone(),
        with("prompt_hash", &"c".repeat(64)),
        with("fixture_sha", &"e".repeat(64)),
        with("text_sha256", &"9".repeat(64)),
        with("key", "not-in-snapshot"),
        with("task", "career.other"),
        kb_row(&b, "k1", SONNET, &v1, "core"),
        kb_row(&b, "k1", HAIKU, &v1, "none"),
        {
            let mut v: Value = serde_json::from_str(&kb_row(&b, "k1", HAIKU, &v1, "core")).unwrap();
            v["kb_digest_sha"] = json!("0".repeat(64));
            v.to_string()
        },
    ]
    .join("\n");
    let mut tally = Tally::default();
    let got = read_store(
        lines.as_bytes(),
        Source::Teacher,
        &b,
        &options(),
        &versions,
        &batches,
        &mut tally,
    )
    .unwrap();
    assert_eq!(got.len(), 3, "{got:?}");
    assert_eq!(got[0].slots.len(), 1);
    assert_eq!(got[0].slots["role_fit"], "strong_fit");
    assert_eq!(got[0].batch.as_deref(), Some("S1"));
    assert_eq!(got[0].order, 0);
    assert_eq!(got[1].task, KB_TASK);
    assert_eq!(got[1].slots["kb_match"], "core");
    assert!(
        got[2].slots.is_empty(),
        "none is an abstention, not an option"
    );
    let g = format!("teacher_store:{JD_TASK}");
    assert_eq!(tally.get(&g, "prompt_hash_not_bound"), 1);
    assert_eq!(tally.get(&g, "fixture_sha_not_bound"), 1);
    assert_eq!(tally.get(&g, "text_not_a_snapshot_version"), 1);
    assert_eq!(tally.get(&g, "key_not_in_snapshot"), 1);
    assert_eq!(
        tally.get("teacher_store", "task_out_of_scope:career.other"),
        1
    );
    assert_eq!(
        tally.get(&format!("teacher_store:{KB_TASK}"), "digest_sha_not_bound"),
        1
    );
    assert_eq!(
        tally.get(&format!("{g}:seniority"), "not_answered:abstained"),
        1
    );
    assert_eq!(tally.get(&format!("{g}:sponsorship"), "empty_value"), 1);
    assert_eq!(
        tally.get(&format!("{g}:work_mode"), "value_not_an_option"),
        1
    );
    // A retriage clear row folds in file order: a clear before a set tallies clear_row and lets
    // the later set re-admit the posting; a set followed by a clear drops the earlier set record;
    // an unknown op is tallied explicitly.
    let retriage = [
        json!({"op": "clear", "key": "k1"}).to_string(),
        with("op", "set"),
        json!({"op": "bogus", "key": "k1"}).to_string(),
    ]
    .join("\n");
    let mut t2 = Tally::default();
    let got = read_store(
        retriage.as_bytes(),
        Source::Retriage,
        &b,
        &options(),
        &versions,
        &batches,
        &mut t2,
    )
    .unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].source, Source::Retriage);
    assert_eq!(t2.get(&format!("retriage_store:{JD_TASK}"), "clear_row"), 1);
    assert_eq!(
        t2.get(&format!("retriage_store:{JD_TASK}"), "unknown_op:bogus"),
        1
    );

    // set -> clear drops the earlier set record so cleared readings cannot leak into pairs.
    let cleared = [
        with("op", "set"),
        json!({"op": "clear", "key": "k1"}).to_string(),
    ]
    .join("\n");
    let mut t3 = Tally::default();
    let got_cleared = read_store(
        cleared.as_bytes(),
        Source::Retriage,
        &b,
        &options(),
        &versions,
        &batches,
        &mut t3,
    )
    .unwrap();
    assert!(
        got_cleared.is_empty(),
        "clear tombstone must drop earlier retriage set record: {got_cleared:?}"
    );
    assert_eq!(t3.get(&format!("retriage_store:{JD_TASK}"), "clear_row"), 1);

    // set -> clear -> set re-admits only the later set record in file order.
    let readmitted = [
        with("op", "set"),
        json!({"op": "clear", "key": "k1"}).to_string(),
        with("op", "set"),
    ]
    .join("\n");
    let mut t4 = Tally::default();
    let got_readmitted = read_store(
        readmitted.as_bytes(),
        Source::Retriage,
        &b,
        &options(),
        &versions,
        &batches,
        &mut t4,
    )
    .unwrap();
    assert_eq!(got_readmitted.len(), 1);
    assert_eq!(got_readmitted[0].order, 2);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_owner_keys_are_the_labels_at_the_snapshot_and_any_other_count_is_refused() {
    let line = |i: usize, at: &str, sha: &str| {
        json!({"key": format!("o{i}"), "labeled_at": at, "text_sha256": sha}).to_string()
    };
    let mut rows: Vec<String> = (0..28)
        .map(|i| line(i, "2026-11-01T00:00:00Z", "sha_v1"))
        .collect();
    rows.push(line(99, "2026-11-09T20:53:47.5Z", "sha_99"));
    let got = owner_labels(rows.join("\n").as_bytes(), "2026-11-09T20:53:47Z").unwrap();
    assert_eq!(got.at_snapshot.len(), 28);
    assert!(
        !got.at_snapshot.contains("o99"),
        "half a second late is after the freeze"
    );
    assert_eq!(got.all.len(), 29);

    // Append-only update to an existing key after taken_utc folds in file order:
    // freeze membership is preserved and the latest text_sha256 wins.
    rows.push(
        json!({"op": "set", "key": "o5", "labeled_at": "2026-11-12T00:00:00Z", "text_sha256": "sha_v2"})
            .to_string(),
    );
    let updated = owner_labels(rows.join("\n").as_bytes(), "2026-11-09T20:53:47Z").unwrap();
    assert_eq!(updated.at_snapshot.len(), 28);
    assert!(updated.at_snapshot.contains("o5"));
    assert_eq!(updated.all.len(), 29);
    assert!(
        updated
            .all
            .contains(&("o5".to_owned(), "sha_v2".to_owned()))
    );
    assert!(
        !updated
            .all
            .contains(&("o5".to_owned(), "sha_v1".to_owned()))
    );

    // Clearing a post-freeze key removes it from `all` while keeping freeze count intact.
    rows.push(
        json!({"op": "clear", "key": "o99", "labeled_at": "2026-11-12T01:00:00Z"}).to_string(),
    );
    let cleared = owner_labels(rows.join("\n").as_bytes(), "2026-11-09T20:53:47Z").unwrap();
    assert_eq!(cleared.at_snapshot.len(), 28);
    assert_eq!(cleared.all.len(), 28);
    assert!(!cleared.all.iter().any(|(k, _)| k == "o99"));

    // Re-setting after a clear restores the key with the new text_sha256.
    rows.push(
        json!({"op": "set", "key": "o99", "labeled_at": "2026-11-12T02:00:00Z", "text_sha256": "sha_99_v2"})
            .to_string(),
    );
    let restored = owner_labels(rows.join("\n").as_bytes(), "2026-11-09T20:53:47Z").unwrap();
    assert!(
        restored
            .all
            .contains(&("o99".to_owned(), "sha_99_v2".to_owned()))
    );

    // Unknown op is rejected explicitly.
    let mut bad_op = rows.clone();
    bad_op.push(json!({"op": "bogus", "key": "o99", "labeled_at": "2026-11-12T03:00:00Z", "text_sha256": "x"}).to_string());
    assert!(owner_labels(bad_op.join("\n").as_bytes(), "2026-11-09T20:53:47Z").is_err());

    // Wrong freeze count is still refused.
    rows.truncate(27);
    assert!(owner_labels(rows.join("\n").as_bytes(), "2026-11-09T20:53:47Z").is_err());
}

#[test]
fn a_version_seen_with_two_titles_is_ambiguous_and_the_unit_is_the_first_description() {
    let mut second: Value = serde_json::from_str(&event(
        "k1",
        "2026-10-26T10:00:00Z",
        Some("text one"),
        json!({}),
    ))
    .unwrap();
    second["posting"]["title"] = json!("Another title");
    let lines = [
        event("k0", "2026-10-25T10:00:00Z", None, json!({})),
        event("k1", "2026-10-25T10:00:00Z", Some("text one"), json!({})),
        second.to_string(),
        event("k1", "2026-10-27T10:00:00Z", Some("text two"), json!({})),
    ]
    .join("\n");
    let p = read_postings(lines.as_bytes()).unwrap();
    assert_eq!(p.units.len(), 1);
    assert_eq!(p.keys_without_description, 1);
    assert_eq!(p.units[0].company, "acme");
    assert_eq!(p.units[0].text, "text one");
    let v = &p.versions["k1"];
    assert!(v[&sha256_hex(b"text one")].ambiguous);
    assert!(!v[&sha256_hex(b"text two")].ambiguous);
    assert_eq!(p.order.len(), 2);
}

// ---------- the two commands end to end ----------

fn real_freeze() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../campaign/job-model-split-2026-11-09.json")
}

fn freeze_with(snapshot: &[u8], postings: usize, dir: &Path) -> PathBuf {
    let mut v: Value =
        serde_json::from_str(&std::fs::read_to_string(real_freeze()).unwrap()).unwrap();
    v["snapshot"]["sha256"] = json!(sha256_hex(snapshot));
    v["snapshot"]["lines"] = json!(snapshot.iter().filter(|&&b| b == b'\n').count());
    v["unit"]["counts_at_freeze"]["postings"] = json!(postings);
    let path = dir.join("freeze.json");
    std::fs::write(&path, v.to_string()).unwrap();
    path
}

fn words(tag: &str, n: usize) -> String {
    (0..n)
        .map(|i| format!("w{tag}x{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

struct Fixture {
    dir: PathBuf,
    snapshot: PathBuf,
    freeze: PathBuf,
    labels: PathBuf,
    prereg: PathBuf,
    jd_fixture: PathBuf,
    teacher: PathBuf,
    retriage: PathBuf,
    batches: PathBuf,
    b1: PathBuf,
}

impl Fixture {
    fn split_inputs<'a>(&'a self, out_dir: &'a Path) -> SplitInputs<'a> {
        SplitInputs {
            snapshot: &self.snapshot,
            freeze: &self.freeze,
            labels: &self.labels,
            out_dir,
            dedupe_mode: job_split::DedupeMode::ExactBoilerplateAware,
        }
    }

    fn inputs<'a>(&'a self, split_dir: &'a Path, out: &'a Path, held: &'a Path) -> Inputs<'a> {
        Inputs {
            snapshot: &self.snapshot,
            freeze: &self.freeze,
            prereg: &self.prereg,
            jd_fixture: &self.jd_fixture,
            teacher_store: &self.teacher,
            retriage_store: &self.retriage,
            split_dir,
            batches: &self.batches,
            b1_keys: &self.b1,
            out_dir: out,
            heldout_out_dir: held,
        }
    }

    /// Postings: `tr` (train, Sonnet + Haiku + d1, 40 words), `va` (val), `te` (test_time),
    /// `late-owner` (train by the rules, owner-labelled after the freeze), `near-late` (a near
    /// duplicate of it), `tr2` (train, whose later version is the val posting's text), and 28
    /// owner postings labelled before the freeze.
    fn new(name: &str) -> Fixture {
        let dir = scratch(name);
        std::fs::create_dir_all(dir.join("heldout")).unwrap();
        let salt = job_split::load_freeze(&real_freeze()).unwrap().salt;
        let company_in = |bucket: u8| {
            (0..5000)
                .map(|i| format!("co-{i}"))
                .find(|c| job_split::employer_bucket(&salt, c) == bucket)
                .unwrap()
        };
        let (train_co, val_co) = (company_in(2), company_in(1));
        let ev = |key: &str, co: &str, day: &str, body: &str, ann: Value| {
            let mut e: Value =
                serde_json::from_str(&event(key, &format!("{day}T12:00:00Z"), Some(body), ann))
                    .unwrap();
            e["posting"]["company"] = json!(co);
            e.to_string()
        };
        let d1 = || d1_ann(json!({}));
        let tr_text = words("tr", 40);
        let mut snapshot_lines = vec![
            ev("tr", &train_co, "2026-10-25", &tr_text, d1()),
            ev("va", &val_co, "2026-10-25", &words("va", 20), d1()),
            ev("te", &train_co, "2026-11-05", &words("te", 20), d1()),
            ev(
                "late-owner",
                &train_co,
                "2026-10-25",
                &words("late", 20),
                json!({}),
            ),
            ev(
                "near-late",
                &train_co,
                "2026-10-25",
                &format!("{} plus two", words("late", 20)),
                json!({}),
            ),
            ev("tr2", &train_co, "2026-10-25", &words("tr2", 20), json!({})),
            ev(
                "tr2",
                &train_co,
                "2026-10-26",
                &format!("{} extra", words("va", 20)),
                json!({}),
            ),
        ];
        for i in 0..28 {
            snapshot_lines.push(ev(
                &format!("owner{i}"),
                &train_co,
                "2026-10-25",
                &words(&format!("own{i}"), 20),
                json!({}),
            ));
        }
        snapshot_lines.push(String::new());
        let snapshot_text = snapshot_lines.join("\n");
        let snapshot = dir.join("snapshot.jsonl");
        std::fs::write(&snapshot, &snapshot_text).unwrap();
        let freeze = freeze_with(snapshot_text.as_bytes(), 34, &dir);

        let mut label_rows: Vec<String> = (0..28)
            .map(|i| {
                json!({"key": format!("owner{i}"), "labeled_at": "2026-11-01T00:00:00Z",
                       "text_sha256": sha256_hex(words(&format!("own{i}"), 20).as_bytes())})
                .to_string()
            })
            .collect();
        label_rows.push(
            json!({"key": "late-owner", "labeled_at": "2026-11-11T00:00:00Z",
                   "text_sha256": sha256_hex(words("late", 20).as_bytes())})
            .to_string(),
        );
        let labels = dir.join("labels.jsonl");
        std::fs::write(&labels, label_rows.join("\n")).unwrap();

        let fixture_doc = json!({"families": SLOTS.iter().map(|s| json!({"slot": {"name": s,
            "options": options()[*s].iter().map(|o| json!({"value": o})).collect::<Vec<_>>()}}))
            .collect::<Vec<_>>()});
        let jd_fixture = dir.join("fixture.json");
        std::fs::write(&jd_fixture, fixture_doc.to_string()).unwrap();
        let mut b = bindings();
        b.jd_fixture_sha256 = sha256_hex(fixture_doc.to_string().as_bytes());
        let prereg = dir.join("j1.json");
        std::fs::write(
            &prereg,
            json!({"format": "lappi-job-preregistration.v1",
                   "amendment_2026_11_11_j2_admission": {},
                   "bindings": {"jd_fixture_sha256": b.jd_fixture_sha256,
                                "jd_prompt_hash": b.jd_prompt_hash,
                                "kbmatch_fixture_sha256": b.kb_fixture_sha256,
                                "kbmatch_prompt_hash": b.kb_prompt_hash,
                                "kb_digest_sha256": b.kb_digest_sha256}})
            .to_string(),
        )
        .unwrap();
        let sha = |t: &str| sha256_hex(t.as_bytes());
        let answered = |v: &str| json!({"reading": "answered", "value": v});
        let teacher_rows = [
            store_row(
                &b,
                "tr",
                SONNET,
                "2026-11-09T21:20:00Z",
                &sha(&tr_text),
                json!({"role_fit": answered("strong_fit"), "seniority": answered("senior")}),
            ),
            store_row(
                &b,
                "tr",
                HAIKU,
                "2026-11-09T21:20:00Z",
                &sha(&tr_text),
                json!({"role_fit": answered("partial_fit")}),
            ),
            store_row(
                &b,
                "va",
                SONNET,
                "2026-11-09T21:20:00Z",
                &sha(&words("va", 20)),
                json!({"role_fit": answered("strong_fit")}),
            ),
            // va's last Sonnet jd row of the version skips role_fit: its kb_match flag is unknown.
            store_row(
                &b,
                "va",
                SONNET,
                "2026-11-09T21:20:00Z",
                &sha(&words("va", 20)),
                json!({"seniority": answered("senior")}),
            ),
            kb_row(&b, "va", SONNET, &sha(&words("va", 20)), "core"),
            kb_row(&b, "va", HAIKU, &sha(&words("va", 20)), "partial"),
            store_row(
                &b,
                "te",
                SONNET,
                "2026-11-09T21:20:00Z",
                &sha(&words("te", 20)),
                json!({"role_fit": answered("mismatch_domain")}),
            ),
            store_row(
                &b,
                "tr2",
                SONNET,
                "2026-11-09T21:20:00Z",
                &sha(&words("tr2", 20)),
                json!({"role_fit": answered("strong_fit")}),
            ),
            store_row(
                &b,
                "owner3",
                SONNET,
                "2026-11-09T21:20:00Z",
                &sha(&words("own3", 20)),
                json!({"role_fit": answered("strong_fit")}),
            ),
            kb_row(&b, "tr", SONNET, &sha(&tr_text), "core"),
            kb_row(&b, "tr", HAIKU, &sha(&tr_text), "core"),
        ];
        let teacher = dir.join("teacher.jsonl");
        std::fs::write(&teacher, teacher_rows.join("\n")).unwrap();
        let retriage = dir.join("retriage.jsonl");
        std::fs::write(
            &retriage,
            json!({"v": 1, "op": "set", "key": "tr", "model": SONNET,
                   "at": "2026-11-01T00:00:00Z", "prompt_hash": "c".repeat(64), "slots": {}})
            .to_string(),
        )
        .unwrap();
        let (batches, _) = batches_for_test(&dir);
        let b1 = dir.join("b1-keys.txt");
        std::fs::write(&b1, "tr\nte\n").unwrap();
        Fixture {
            dir,
            snapshot,
            freeze,
            labels,
            prereg,
            jd_fixture,
            teacher,
            retriage,
            batches,
            b1,
        }
    }

    fn remove(self) {
        make_writable(&self.dir);
        std::fs::remove_dir_all(&self.dir).unwrap();
    }
}

fn make_writable(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    for entry in std::fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            make_writable(&p);
        } else {
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
    }
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap()
}

fn exports(split_dir: &Path) -> HashMap<String, String> {
    read(&split_dir.join("placements.jsonl"))
        .lines()
        .map(|l| {
            let v: Value = serde_json::from_str(l).unwrap();
            (
                v["posting_key"].as_str().unwrap().to_owned(),
                v["export"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[test]
fn the_split_places_before_any_reading_and_the_doors_keep_held_out_text_out_of_train() {
    let fx = Fixture::new("split");
    let split_dir = fx.dir.join("heldout").join("split");
    let line = run_split(&fx.split_inputs(&split_dir)).unwrap();
    assert!(line.contains("stops none"), "{line}");
    let e = exports(&split_dir);
    assert_eq!(e["tr"], "train");
    assert_eq!(e["va"], "val");
    assert_eq!(e["te"], "test_time");
    assert_eq!(e["late-owner"], "excluded:door_held_out_key");
    assert_eq!(e["near-late"], "excluded:door_near_duplicate_of_held_out");
    assert_eq!(e["tr2"], "excluded:version_door");
    assert!((0..28).all(|i| e[&format!("owner{i}")] == "heldout_owner"));
    let report: Value = serde_json::from_str(&read(&split_dir.join("report.json"))).unwrap();
    assert_eq!(report["inputs"]["door_entries"], 29);
    assert_eq!(report["inputs"]["owner_keys_at_snapshot"], 28);
    assert_eq!(
        report["version_door"]["train:near_duplicate_outside_train"],
        1
    );
    assert_eq!(report["closure"]["stops"], json!([]));
    let text = read(&split_dir.join("report.json"));
    assert!(
        !text.contains("late-owner") && !text.contains("wtrx"),
        "a key or text leaked"
    );
    // Not a held-out path: refused before anything is written.
    let plain = fx.dir.join("split-plain");
    assert!(run_split(&fx.split_inputs(&plain)).is_err());
    assert!(!plain.exists());
    // A second run never overwrites.
    assert!(run_split(&fx.split_inputs(&split_dir)).is_err());
    fx.remove();
}

fn clusters_inputs<'a>(
    fx: &'a Fixture,
    split_dir: &'a Path,
    out_dir: &'a Path,
) -> ClustersInputs<'a> {
    ClustersInputs {
        snapshot: &fx.snapshot,
        freeze: &fx.freeze,
        labels: &fx.labels,
        split_dir,
        out_dir,
    }
}

#[test]
fn job_clusters_reproduces_the_frozen_split_and_writes_held_out_cluster_ids_only() {
    let fx = Fixture::new("clusters");
    let split_dir = fx.dir.join("heldout").join("split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();
    let out = fx.dir.join("heldout").join("clusters");
    let line = run_clusters(&clusters_inputs(&fx, &split_dir, &out)).unwrap();
    assert!(line.contains("reproduced the frozen placements"), "{line}");
    let cl = out.join("clusters.jsonl");
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        std::fs::metadata(&cl).unwrap().permissions().mode() & 0o777,
        0o400
    );
    let rows: Vec<Value> = read(&cl)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let e = exports(&split_dir);
    for r in &rows {
        assert_ne!(r["split"], "train", "a train key got a cluster id");
        assert_eq!(r["cluster_id"].as_str().unwrap().len(), 64);
    }
    // Every non-train placement has exactly one id; the late posting and its near-duplicate
    // repost share one (the repost was pulled out of train with it).
    let ids: HashMap<String, String> = rows
        .iter()
        .map(|r| {
            (
                r["posting_key"].as_str().unwrap().to_owned(),
                r["cluster_id"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert!(ids.contains_key("te"));
    assert!(!ids.contains_key("tr"));
    assert_eq!(e["te"], "test_time");
    let report: Value = serde_json::from_str(&read(&out.join("report.json"))).unwrap();
    assert_eq!(report["keys"], rows.len());
    let tt = rows.iter().filter(|r| r["split"] == "test_time").count();
    assert_eq!(report["by_split"]["test_time"]["keys"], tt);
    assert!(
        report["by_split"]["test_time"]["clusters"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert!(
        report["by_split"]["test_time"]["largest_cluster"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert!(
        !read(&out.join("report.json")).contains("late-owner"),
        "a key leaked into the report"
    );
    // Written once.
    assert!(run_clusters(&clusters_inputs(&fx, &split_dir, &out)).is_err());
    fx.remove();
}

#[test]
fn run_split_and_run_clusters_support_explicit_legacy_v0_mode() {
    let fx = Fixture::new("split-legacy-v0");
    let split_dir = fx.dir.join("heldout").join("split-v0");
    let mut inputs = fx.split_inputs(&split_dir);
    inputs.dedupe_mode = job_split::DedupeMode::LegacyV0;
    run_split(&inputs).unwrap();
    let report: Value = serde_json::from_str(&read(&split_dir.join("report.json"))).unwrap();
    assert!(
        report["closure"].get("dedupe_mode").is_none(),
        "LegacyV0 must preserve the frozen report schema: {report}"
    );
    let out = fx.dir.join("heldout").join("clusters-v0");
    let line = run_clusters(&clusters_inputs(&fx, &split_dir, &out)).unwrap();
    assert!(line.contains("reproduced the frozen placements"), "{line}");
    fx.remove();
}

#[test]
fn job_clusters_refuses_when_the_frozen_placements_are_not_reproduced() {
    let fx = Fixture::new("clusters-tamper");
    let split_dir = fx.dir.join("heldout").join("split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();
    // A frozen placements file that no longer hashes to its report refuses before any re-run.
    let pl = split_dir.join("placements.jsonl");
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&pl, std::fs::Permissions::from_mode(0o644)).unwrap();
    let mut text = read(&pl);
    text.push_str("{\"posting_key\":\"x\"}\n");
    std::fs::write(&pl, text).unwrap();
    let out = fx.dir.join("heldout").join("clusters");
    assert!(
        run_clusters(&clusters_inputs(&fx, &split_dir, &out))
            .unwrap_err()
            .contains("placements_sha256")
    );
    assert!(!out.exists());
    fx.remove();
}

#[test]
fn the_pairs_run_writes_one_line_per_key_and_no_held_out_key_reaches_train() {
    let fx = Fixture::new("pairs");
    let split_dir = fx.dir.join("heldout").join("split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();
    let out = fx.dir.join("pairs");
    let held = fx.dir.join("heldout").join("pairs");
    let line = run(&fx.inputs(&split_dir, &out, &held)).unwrap();
    assert!(
        line.contains("jd lines train 1 val 1 test_time 1 test_employer 0 heldout_owner 1"),
        "{line}"
    );
    let train = read(&out.join("train.jsonl"));
    assert_eq!(train.lines().count(), 1);
    let row: Value = serde_json::from_str(train.lines().next().unwrap()).unwrap();
    assert_eq!(row["posting_key"], "tr");
    assert_eq!(row["description"], words("tr", 40));
    assert_eq!(row["title"], "T");
    assert_eq!(row["pairs"]["role_fit"]["models"], json!([SONNET, HAIKU]));
    assert_eq!(row["pairs"]["role_fit"]["agreed"], false);
    assert_eq!(row["no_pair"]["seniority"], "single_reader");
    assert_eq!(row["uniform_sample"], true);
    assert_eq!(row["in_b1"], true);
    assert_eq!(row["readers"].as_array().unwrap().len(), 3, "{row}");
    for key in ["te", "late-owner", "near-late", "tr2", "owner3"] {
        assert!(
            !train.contains(&format!("\"{key}\"")),
            "{key} reached train"
        );
    }
    assert!(read(&held.join("test_time.jsonl")).contains("\"te\""));
    assert!(read(&held.join("heldout_owner.jsonl")).contains("\"owner3\""));
    let kb = read(&out.join("kb_match").join("train.jsonl"));
    let kb_row: Value = serde_json::from_str(kb.lines().next().unwrap()).unwrap();
    assert_eq!(kb_row["pairs"]["kb_match"]["agreed"], true);
    assert_eq!(
        kb_row["production_eligible"], true,
        "strong_fit and 40 words"
    );
    let kb_val = read(&out.join("kb_match").join("val.jsonl"));
    let kb_va: Value = serde_json::from_str(kb_val.lines().next().unwrap()).unwrap();
    assert_eq!(kb_va["posting_key"], "va");
    assert_eq!(
        kb_va["production_eligible"],
        Value::Null,
        "Sonnet's last jd row of the version skipped role_fit"
    );
    // Files are read-only.
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(out.join("train.jsonl"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o444);
    // The reports carry no value, and only the held-out one carries reference counts.
    let main_report = read(&out.join("report.json"));
    for leaked in [
        "strong_fit",
        "partial_fit",
        "\"tr\"",
        "wtrx",
        "\"agreed\"",
        "core",
    ] {
        assert!(!main_report.contains(leaked), "{leaked} in the main report");
    }
    let held_report: Value = serde_json::from_str(&read(&held.join("report.json"))).unwrap();
    assert_eq!(
        held_report["sonnet_reference_class_counts"]
            [format!("{JD_TASK}:test_time:role_fit:mismatch_domain")],
        1
    );
    let report: Value = serde_json::from_str(&main_report).unwrap();
    assert_eq!(
        report["readings_by_source_and_kind"][format!("retriage_store:{JD_TASK}")]["prompt_hash_not_bound"],
        1
    );
    assert_eq!(report["files"]["train.jsonl"]["rows"], 1);
    // The training process's path door refuses the held-out side.
    assert!(crate::heldout::refuse_training_input(&held.join("test_time.jsonl"), "x").is_err());
    // A second run over the same directories is refused: nothing is overwritten.
    assert!(run(&fx.inputs(&split_dir, &out, &held)).is_err());
    fx.remove();
}

#[test]
fn a_stop_in_the_split_report_or_a_changed_placement_refuses_the_pairs_run() {
    let fx = Fixture::new("stop");
    let split_dir = fx.dir.join("heldout").join("split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();
    make_writable(&split_dir);
    let out = fx.dir.join("pairs");
    let held = fx.dir.join("heldout").join("pairs");
    let report_path = split_dir.join("report.json");
    let original = read(&report_path);
    let mut report: Value = serde_json::from_str(&original).unwrap();
    report["stops"] = json!(["closure moved too much"]);
    std::fs::write(&report_path, report.to_string()).unwrap();
    let err = run(&fx.inputs(&split_dir, &out, &held)).unwrap_err();
    assert!(err.contains("stop"), "{err}");
    std::fs::write(&report_path, &original).unwrap();
    let pl = split_dir.join("placements.jsonl");
    let edited = read(&pl).replacen("\"export\":\"test_time\"", "\"export\":\"train\"", 1);
    std::fs::write(&pl, edited).unwrap();
    let err = run(&fx.inputs(&split_dir, &out, &held)).unwrap_err();
    assert!(err.contains("does not hash"), "{err}");
    assert!(!out.exists() && !held.exists());
    fx.remove();
}

fn rule(fx: &Fixture, ruling: Value) {
    let mut p: Value = serde_json::from_str(&read(&fx.prereg)).unwrap();
    p[PROCEED_AMENDMENT] = ruling;
    std::fs::write(&fx.prereg, p.to_string()).unwrap();
}

fn proceed(report_sha: &str, placements_sha: &str, stops: Value) -> Value {
    json!({"kind": "closure_stop_ruling", "ruling": "proceed",
           "split_report_sha256": report_sha, "placements_sha256": placements_sha,
           "accepted_stops": stops})
}

#[test]
fn only_the_owners_ruling_on_exactly_this_report_and_its_closure_stop_lets_the_pairs_run() {
    let fx = Fixture::new("ruled-stop");
    let split_dir = fx.dir.join("heldout").join("split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();
    make_writable(&split_dir);
    let report_path = split_dir.join("report.json");
    let pl_sha = sha256_hex(read(&split_dir.join("placements.jsonl")).as_bytes());
    let attempt = |name: &str| {
        let out = fx.dir.join(format!("pairs-{name}"));
        let held = fx.dir.join("heldout").join(format!("pairs-{name}"));
        let got = run(&fx.inputs(&split_dir, &out, &held));
        if got.is_err() {
            assert!(!out.exists() && !held.exists(), "{name} wrote output");
        }
        (got, held)
    };

    // A ruling on a report with no stop changes nothing, and the reports say no stop was accepted.
    let clean_sha = sha256_hex(read(&report_path).as_bytes());
    rule(
        &fx,
        proceed(&clean_sha, &pl_sha, json!(["closure moved 1 of 1"])),
    );
    let (got, held) = attempt("clean");
    got.unwrap();
    let held_report: Value = serde_json::from_str(&read(&held.join("report.json"))).unwrap();
    assert_eq!(held_report["inputs"]["split_stops_accepted"], Value::Null);

    let closure = format!(
        "{}9 of 10 initially-train postings out of train (over 10%): tell the owner; the options \
         are proceed or stop",
        job_split::CLOSURE_STOP_PREFIX
    );
    let unsignable = "3 unsignable postings in test_time of 10 (over 0.5%): ask the owner";
    let mut report: Value = serde_json::from_str(&read(&report_path)).unwrap();
    report["stops"] = json!([closure]);
    std::fs::write(&report_path, report.to_string()).unwrap();
    let sha = sha256_hex(read(&report_path).as_bytes());

    // Refused: no ruling at all.
    let mut p: Value = serde_json::from_str(&read(&fx.prereg)).unwrap();
    p.as_object_mut().unwrap().remove(PROCEED_AMENDMENT);
    std::fs::write(&fx.prereg, p.to_string()).unwrap();
    let err = attempt("none").0.unwrap_err();
    assert!(err.contains("no owner ruling"), "{err}");
    // Refused: a ruling on another report, on other placements, or on another stop list.
    rule(&fx, proceed(&clean_sha, &pl_sha, json!([closure])));
    let err = attempt("other-report").0.unwrap_err();
    assert!(err.contains("not this one"), "{err}");
    rule(&fx, proceed(&sha, &"0".repeat(64), json!([closure])));
    let err = attempt("other-placements").0.unwrap_err();
    assert!(err.contains("rules on placements"), "{err}");
    let other = format!("{}8 of 10", job_split::CLOSURE_STOP_PREFIX);
    rule(&fx, proceed(&sha, &pl_sha, json!([closure, other])));
    let err = attempt("other-stops").0.unwrap_err();
    assert!(err.contains("different stop list"), "{err}");
    // Refused: a ruling that names the unsignable stop, or that is not "proceed".
    rule(&fx, proceed(&sha, &pl_sha, json!([closure, unsignable])));
    let err = attempt("unsignable-ruled").0.unwrap_err();
    assert!(err.contains("not the closure stop"), "{err}");
    let mut stop_ruling = proceed(&sha, &pl_sha, json!([closure]));
    stop_ruling["ruling"] = json!("stop");
    rule(&fx, stop_ruling);
    let err = attempt("ruled-stop").0.unwrap_err();
    assert!(
        err.contains("not a closure_stop_ruling of proceed"),
        "{err}"
    );

    // Accepted: exactly this report, these placements and this one closure stop.
    rule(&fx, proceed(&sha, &pl_sha, json!([closure])));
    let (got, held) = attempt("ruled");
    got.unwrap();
    let want = json!({"amendment": PROCEED_AMENDMENT, "stops": [closure]});
    let held_report: Value = serde_json::from_str(&read(&held.join("report.json"))).unwrap();
    assert_eq!(held_report["inputs"]["split_stops_accepted"], want);
    let main_report: Value =
        serde_json::from_str(&read(&fx.dir.join("pairs-ruled").join("report.json"))).unwrap();
    assert_eq!(main_report["inputs"]["split_stops_accepted"], want);

    // Refused: the unsignable stop in the report, even beside a ruled closure stop.
    report["stops"] = json!([closure, unsignable]);
    std::fs::write(&report_path, report.to_string()).unwrap();
    let sha2 = sha256_hex(read(&report_path).as_bytes());
    rule(&fx, proceed(&sha2, &pl_sha, json!([closure])));
    let err = attempt("unsignable-in-report").0.unwrap_err();
    assert!(err.contains("different stop list"), "{err}");
    fx.remove();
}

#[test]
fn a_snapshot_that_is_not_the_frozen_one_is_refused_before_anything_is_written() {
    let fx = Fixture::new("wrong-snapshot");
    std::fs::write(&fx.snapshot, "{}\n").unwrap();
    let split_dir = fx.dir.join("heldout").join("split");
    let err = run_split(&fx.split_inputs(&split_dir)).unwrap_err();
    assert!(err.contains("not the frozen"), "{err}");
    assert!(!split_dir.exists());
    fx.remove();
}

#[test]
fn train_output_under_a_held_out_marker_and_held_out_output_without_one_are_refused() {
    let fx = Fixture::new("markers");
    let split_dir = fx.dir.join("heldout").join("split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();
    let marked = fx.dir.join("heldout").join("train");
    let unmarked = fx.dir.join("plain");
    let held = fx.dir.join("heldout").join("h");
    assert!(run(&fx.inputs(&split_dir, &marked, &held)).is_err());
    assert!(run(&fx.inputs(&split_dir, &fx.dir.join("pairs"), &unmarked)).is_err());
    assert!(!marked.exists() && !unmarked.exists() && !held.exists());
    fx.remove();
}

#[test]
fn v1_preregistration_stays_strict_and_rejects_five_slot_rows() {
    let dir = scratch("v1-strict");
    let (_, batches) = batches_for_test(&dir);
    let b = bindings();
    let df_prompt = "e".repeat(64);
    let v1 = sha256_hex(b"text one");
    let versions = versions_of(&[("k1", "text one")]);
    let five_slot_row = json!({
        "v": 1, "key": "k1", "model": SONNET, "at": "2026-11-09T21:20:00Z",
        "prompt_hash": df_prompt, "fixture_sha": b.jd_fixture_sha256, "text_sha256": v1,
        "slots": {
            "role_fit": {"reading": "answered", "value": "strong_fit"},
            "domain_fit": {"reading": "answered", "value": "strong_fit"}
        }
    })
    .to_string();
    let mut tally = Tally::default();
    let got = read_store(
        five_slot_row.as_bytes(),
        Source::Teacher,
        &b,
        &options(),
        &versions,
        &batches,
        &mut tally,
    )
    .unwrap();
    assert!(got.is_empty(), "v1 must reject 5-slot rows: {got:?}");
    assert_eq!(
        tally.get(&format!("teacher_store:{JD_TASK}"), "prompt_hash_not_bound"),
        1
    );

    // v1 preregistration file must refuse v2 binding fields.
    let bad_v1 = dir.join("bad-v1.json");
    std::fs::write(
        &bad_v1,
        json!({
            "format": PREREG_FORMAT_V1,
            "amendment_2026_11_11_j2_admission": {},
            "bindings": {
                "jd_fixture_sha256": b.jd_fixture_sha256,
                "jd_prompt_hash": b.jd_prompt_hash,
                "jd_domain_fit_prompt_hash": df_prompt,
                "domain_fit_options": DOMAIN_FIT_OPTIONS,
                "kbmatch_fixture_sha256": b.kb_fixture_sha256,
                "kbmatch_prompt_hash": b.kb_prompt_hash,
                "kb_digest_sha256": b.kb_digest_sha256,
            }
        })
        .to_string(),
    )
    .unwrap();
    let err = load_bindings(&bad_v1).unwrap_err();
    assert!(err.contains("v1 must not set v2 bindings"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn v2_preregistration_validates_bindings_and_load_jd_options_keeps_four_slot_fixture() {
    let dir = scratch("v2-bindings");
    let b = bindings();
    let df_hash = "e".repeat(64);
    let write_prereg = |name: &str, mut doc: Value| {
        let p = dir.join(name);
        if doc["format"].is_null() {
            doc["format"] = json!(PREREG_FORMAT_V2);
        }
        std::fs::write(&p, doc.to_string()).unwrap();
        p
    };
    let valid_doc = || {
        json!({
            "format": PREREG_FORMAT_V2,
            "amendment_2026_11_11_j2_admission": {},
            "bindings": {
                "jd_fixture_sha256": b.jd_fixture_sha256,
                "jd_prompt_hash": b.jd_prompt_hash,
                "jd_domain_fit_prompt_hash": df_hash,
                "domain_fit_options": DOMAIN_FIT_OPTIONS,
                "kbmatch_fixture_sha256": b.kb_fixture_sha256,
                "kbmatch_prompt_hash": b.kb_prompt_hash,
                "kb_digest_sha256": b.kb_digest_sha256,
            }
        })
    };

    // Valid v2 loads cleanly.
    let (loaded, _, _) = load_bindings(&write_prereg("ok.json", valid_doc())).unwrap();
    assert!(loaded.is_v2());
    assert_eq!(
        loaded.jd_domain_fit_prompt_hash.as_deref(),
        Some(df_hash.as_str())
    );
    assert_eq!(loaded.jd_slots().len(), 5);

    // Identical 4-slot and 5-slot prompt hashes are refused.
    let mut same = valid_doc();
    same["bindings"]["jd_domain_fit_prompt_hash"] = json!(b.jd_prompt_hash);
    assert!(load_bindings(&write_prereg("same.json", same)).is_err());

    // Invalid domain_fit_options are refused.
    let mut bad_opts = valid_doc();
    bad_opts["bindings"]["domain_fit_options"] = json!(["strong_fit", "bogus"]);
    assert!(load_bindings(&write_prereg("bad-opts.json", bad_opts)).is_err());

    // Duplicate domain_fit_options are refused.
    let mut dup_opts = valid_doc();
    dup_opts["bindings"]["domain_fit_options"] = json!([
        "strong_fit",
        "strong_fit",
        "partial_fit",
        "adjacent",
        "mismatch_domain"
    ]);
    assert!(load_bindings(&write_prereg("dup-opts.json", dup_opts)).is_err());

    // load_jd_options verifies 4-slot fixture.json unchanged and appends domain_fit options.
    let fixture_doc = json!({"families": SLOTS.iter().map(|s| json!({"slot": {"name": s,
        "options": options()[*s].iter().map(|o| json!({"value": o})).collect::<Vec<_>>()}}))
        .collect::<Vec<_>>()});
    let fixture_path = dir.join("fixture.json");
    std::fs::write(&fixture_path, fixture_doc.to_string()).unwrap();
    let mut b_v2 = loaded;
    b_v2.jd_fixture_sha256 = sha256_hex(fixture_doc.to_string().as_bytes());
    let opts = load_jd_options(&fixture_path, &b_v2).unwrap();
    assert_eq!(opts.len(), 5);
    assert!(opts.contains_key(DOMAIN_FIT_SLOT));
    for opt in DOMAIN_FIT_OPTIONS {
        assert!(opts[DOMAIN_FIT_SLOT].contains(opt));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn v2_pairs_run_admits_five_slot_teacher_and_retriage_rows_and_emits_domain_fit_pairs() {
    let fx = Fixture::new("v2-e2e");
    let split_dir = fx.dir.join("heldout").join("split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();

    // Upgrade prereg to v2 with a distinct 5-slot jd_domain_fit_prompt_hash.
    let mut prereg_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&fx.prereg).unwrap()).unwrap();
    let df_prompt = "e".repeat(64);
    let jd_fixture_sha = prereg_doc["bindings"]["jd_fixture_sha256"]
        .as_str()
        .unwrap()
        .to_owned();
    let jd_4slot_prompt = prereg_doc["bindings"]["jd_prompt_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    prereg_doc["format"] = json!(PREREG_FORMAT_V2);
    prereg_doc["bindings"]["jd_domain_fit_prompt_hash"] = json!(df_prompt);
    prereg_doc["bindings"]["domain_fit_options"] = json!(DOMAIN_FIT_OPTIONS);
    std::fs::write(&fx.prereg, prereg_doc.to_string()).unwrap();

    let tr_sha = sha256_hex(words("tr", 40).as_bytes());
    let va_sha = sha256_hex(words("va", 20).as_bytes());
    let te_sha = sha256_hex(words("te", 20).as_bytes());
    let answered = |v: &str| json!({"reading": "answered", "value": v});

    // Write 5-slot teacher rows for tr (Sonnet + Haiku), va (Sonnet + invalid domain_fit on Haiku),
    // and te (Sonnet + Haiku), plus a 4-slot row on tr to ensure provenance is recorded.
    let five_slot_row = |key: &str, model: &str, sha: &str, slots: Value| {
        json!({
            "v": 1, "key": key, "model": model, "at": "2026-11-09T21:20:00Z",
            "prompt_hash": df_prompt, "fixture_sha": jd_fixture_sha, "text_sha256": sha,
            "slots": slots
        })
        .to_string()
    };
    let teacher_rows = [
        // tr: Sonnet and Haiku agree on domain_fit=strong_fit under v2 5-slot binding.
        five_slot_row(
            "tr",
            SONNET,
            &tr_sha,
            json!({"role_fit": answered("mismatch_seniority"), "domain_fit": answered("strong_fit")}),
        ),
        five_slot_row(
            "tr",
            HAIKU,
            &tr_sha,
            json!({"role_fit": answered("mismatch_seniority"), "domain_fit": answered("strong_fit")}),
        ),
        // va: Sonnet has valid domain_fit, Haiku has an invalid option value (must be rejected).
        five_slot_row(
            "va",
            SONNET,
            &va_sha,
            json!({"role_fit": answered("strong_fit"), "domain_fit": answered("partial_fit")}),
        ),
        five_slot_row(
            "va",
            HAIKU,
            &va_sha,
            json!({"role_fit": answered("strong_fit"), "domain_fit": answered("not_a_real_option")}),
        ),
        // te (held-out): Sonnet and Haiku disagree on domain_fit.
        five_slot_row(
            "te",
            SONNET,
            &te_sha,
            json!({"role_fit": answered("mismatch_domain"), "domain_fit": answered("adjacent")}),
        ),
        five_slot_row(
            "te",
            HAIKU,
            &te_sha,
            json!({"role_fit": answered("mismatch_domain"), "domain_fit": answered("mismatch_domain")}),
        ),
    ];
    std::fs::write(&fx.teacher, teacher_rows.join("\n")).unwrap();

    // Manual retriage 5-slot row for tr (Opus): admitted into train (never held-out).
    let retriage_rows = [
        json!({
            "v": 1, "op": "set", "key": "tr", "model": "claude-opus-4-5",
            "at": "2026-11-09T21:25:00Z",
            "prompt_hash": df_prompt, "fixture_sha": jd_fixture_sha, "text_sha256": tr_sha,
            "slots": {"role_fit": answered("mismatch_seniority"), "domain_fit": answered("strong_fit")}
        })
        .to_string(),
        // A 4-slot retriage row on va is also admitted under jd_4slot, without extracting domain_fit.
        json!({
            "v": 1, "op": "set", "key": "va", "model": "claude-opus-4-5",
            "at": "2026-11-09T21:25:00Z",
            "prompt_hash": jd_4slot_prompt, "fixture_sha": jd_fixture_sha, "text_sha256": va_sha,
            "slots": {"role_fit": answered("strong_fit"), "domain_fit": answered("strong_fit")}
        })
        .to_string(),
    ];
    std::fs::write(&fx.retriage, retriage_rows.join("\n")).unwrap();

    let out = fx.dir.join("pairs-v2");
    let held = fx.dir.join("heldout").join("pairs-v2");
    run(&fx.inputs(&split_dir, &out, &held)).unwrap();

    // Check train.jsonl: tr has domain_fit pair (Opus retriage + Sonnet teacher), agreed=true,
    // and every reader carries prompt_binding and prompt_hash provenance.
    let train_lines: Vec<Value> = std::fs::read_to_string(out.join("train.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let tr_line = train_lines
        .iter()
        .find(|v| v["posting_key"] == "tr")
        .expect("tr in train.jsonl");
    assert_eq!(tr_line["pairs"]["domain_fit"]["agreed"], json!(true));
    assert_eq!(
        tr_line["pairs"]["domain_fit"]["models"],
        json!(["claude-opus-4-5", SONNET])
    );
    for reader in tr_line["readers"].as_array().unwrap() {
        if reader["source"] != "ledger" {
            assert_eq!(
                reader["prompt_binding"],
                json!(PROMPT_BINDING_JD_DOMAIN_FIT)
            );
            assert_eq!(reader["prompt_hash"], json!(df_prompt));
        }
    }

    // Check val.jsonl: va's Haiku invalid domain_fit option was rejected AND Opus's 4-slot retriage
    // row did not leak domain_fit, so domain_fit has only Sonnet (single_reader).
    let val_lines: Vec<Value> = std::fs::read_to_string(out.join("val.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let va_line = val_lines
        .iter()
        .find(|v| v["posting_key"] == "va")
        .expect("va in val.jsonl");
    assert_eq!(va_line["no_pair"]["domain_fit"], json!("single_reader"));
    let opus_va = va_line["readers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["model"] == "claude-opus-4-5")
        .expect("opus on va");
    assert_eq!(opus_va["prompt_binding"], json!(PROMPT_BINDING_JD_4SLOT));
    assert_eq!(opus_va["prompt_hash"], json!(jd_4slot_prompt));
    assert!(
        opus_va["slots"].get("domain_fit").is_none(),
        "4-slot row must not extract domain_fit"
    );

    // Check heldout test_time.jsonl: te has domain_fit pair (Sonnet + Haiku), agreed=false.
    let test_lines: Vec<Value> = std::fs::read_to_string(held.join("test_time.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let te_line = test_lines
        .iter()
        .find(|v| v["posting_key"] == "te")
        .expect("te in test_time.jsonl");
    assert_eq!(te_line["pairs"]["domain_fit"]["agreed"], json!(false));
    assert_eq!(
        te_line["pairs"]["domain_fit"]["models"],
        json!([SONNET, HAIKU])
    );

    // Check report.json records v2 format, jd_domain_fit_prompt_hash, per-binding admission counts,
    // and invalid domain_fit option rejection.
    let report: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["inputs"]["prereg_format"], json!(PREREG_FORMAT_V2));
    assert_eq!(
        report["inputs"]["jd_domain_fit_prompt_hash"],
        json!(df_prompt)
    );
    let tally_json = &report["readings_by_source_and_kind"];
    assert_eq!(
        tally_json[format!("teacher_store:{JD_TASK}:domain_fit")]["value_not_an_option"],
        json!(1)
    );
    assert_eq!(
        tally_json[format!("retriage_store:{JD_TASK}")]
            [format!("admitted_row:{PROMPT_BINDING_JD_DOMAIN_FIT}")],
        json!(1)
    );
    assert_eq!(
        tally_json[format!("retriage_store:{JD_TASK}")]
            [format!("admitted_row:{PROMPT_BINDING_JD_4SLOT}")],
        json!(1)
    );
    fx.remove();
}

#[test]
fn compact_plus_focus_kbmatch_prompt_hash_is_admitted_without_mixing_full_digest_rows() {
    let dir = scratch("kb-focused-binding");
    let (_, batches) = batches_for_test(&dir);
    let mut b = bindings();
    let full_hash = "b".repeat(64);
    let focused_hash = "c".repeat(64);
    b.kb_prompt_hash = full_hash.clone();
    b.kb_focused_prompt_hash = Some(focused_hash.clone());

    let prereg = dir.join("j1.json");
    let write_prereg = |bindings_obj: Value| {
        std::fs::write(
            &prereg,
            json!({
                "format": "lappi-job-preregistration.v1",
                "amendment_2026_11_11_j2_admission": {},
                "bindings": bindings_obj,
            })
            .to_string(),
        )
        .unwrap();
    };
    write_prereg(json!({
        "jd_fixture_sha256": b.jd_fixture_sha256,
        "jd_prompt_hash": b.jd_prompt_hash,
        "kbmatch_fixture_sha256": KB_FIXTURE_SHA256,
        "kbmatch_prompt_hash": full_hash,
        "kbmatch_focused_prompt_hash": focused_hash,
        "kb_digest_sha256": b.kb_digest_sha256,
    }));
    let (loaded, _, _) = load_bindings(&prereg).unwrap();
    assert_eq!(loaded.active_kb_prompt_hash(), focused_hash);

    // Rejects mismatched kbmatch_fixture_sha256 even with focused prompt hash.
    write_prereg(json!({
        "jd_fixture_sha256": b.jd_fixture_sha256,
        "jd_prompt_hash": b.jd_prompt_hash,
        "kbmatch_fixture_sha256": "0".repeat(64),
        "kbmatch_prompt_hash": full_hash,
        "kbmatch_focused_prompt_hash": focused_hash,
        "kb_digest_sha256": b.kb_digest_sha256,
    }));
    assert!(load_bindings(&prereg).is_err());

    // Rejects malformed kbmatch_focused_prompt_hash or identical focused/full hash.
    write_prereg(json!({
        "jd_fixture_sha256": b.jd_fixture_sha256,
        "jd_prompt_hash": b.jd_prompt_hash,
        "kbmatch_fixture_sha256": KB_FIXTURE_SHA256,
        "kbmatch_prompt_hash": full_hash,
        "kbmatch_focused_prompt_hash": "not-64-hex",
        "kb_digest_sha256": b.kb_digest_sha256,
    }));
    assert!(load_bindings(&prereg).is_err());

    write_prereg(json!({
        "jd_fixture_sha256": b.jd_fixture_sha256,
        "jd_prompt_hash": b.jd_prompt_hash,
        "kbmatch_fixture_sha256": KB_FIXTURE_SHA256,
        "kbmatch_prompt_hash": full_hash,
        "kbmatch_focused_prompt_hash": full_hash,
        "kb_digest_sha256": b.kb_digest_sha256,
    }));
    assert!(load_bindings(&prereg).is_err());

    // read_store admits compact-plus-focus rows and rejects full-digest and wrong-fixture rows.
    let v1 = sha256_hex(b"text one");
    let versions = versions_of(&[("k1", "text one")]);
    let focused_row = json!({
        "v": 1, "key": "k1", "model": SONNET, "at": "2026-11-10T03:10:00Z",
        "task": KB_TASK, "prompt_hash": focused_hash, "fixture_sha": KB_FIXTURE_SHA256,
        "kb_digest_sha": b.kb_digest_sha256, "text_sha256": v1,
        "slots": {"kb_match": {"reading": "answered", "value": "core"}}
    })
    .to_string();
    let full_row = json!({
        "v": 1, "key": "k1", "model": HAIKU, "at": "2026-11-10T03:10:00Z",
        "task": KB_TASK, "prompt_hash": full_hash, "fixture_sha": KB_FIXTURE_SHA256,
        "kb_digest_sha": b.kb_digest_sha256, "text_sha256": v1,
        "slots": {"kb_match": {"reading": "answered", "value": "partial"}}
    })
    .to_string();
    let bad_fixture_row = json!({
        "v": 1, "key": "k1", "model": HAIKU, "at": "2026-11-10T03:10:00Z",
        "task": KB_TASK, "prompt_hash": focused_hash, "fixture_sha": "0".repeat(64),
        "kb_digest_sha": b.kb_digest_sha256, "text_sha256": v1,
        "slots": {"kb_match": {"reading": "answered", "value": "core"}}
    })
    .to_string();
    let lines = [focused_row, full_row, bad_fixture_row].join("\n");
    let mut tally = Tally::default();
    let got = read_store(
        lines.as_bytes(),
        Source::Teacher,
        &loaded,
        &options(),
        &versions,
        &batches,
        &mut tally,
    )
    .unwrap();
    assert_eq!(
        got.len(),
        1,
        "only the compact-plus-focus row should be admitted"
    );
    assert_eq!(got[0].model, SONNET);
    assert_eq!(got[0].slots["kb_match"], "core");
    let g = format!("teacher_store:{KB_TASK}");
    assert_eq!(tally.get(&g, "admitted_row"), 1);
    assert_eq!(tally.get(&g, "prompt_hash_not_bound"), 1);
    assert_eq!(tally.get(&g, "fixture_sha_not_bound"), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn val_refused_by_first_description_door_exports_as_excluded_door_kind() {
    let dir = scratch("val-first-door-export");
    std::fs::create_dir_all(dir.join("heldout")).unwrap();
    let salt = job_split::load_freeze(&real_freeze()).unwrap().salt;
    let company_in = |bucket: u8| {
        (0..5000)
            .map(|i| format!("valdoorco-{i}"))
            .find(|c| job_split::employer_bucket(&salt, c) == bucket)
            .unwrap()
    };
    let (train_co, val_co) = (company_in(2), company_in(1));
    let ev = |key: &str, co: &str, day: &str, body: &str| {
        let mut e: Value = serde_json::from_str(&event(
            key,
            &format!("{day}T12:00:00Z"),
            Some(body),
            json!({}),
        ))
        .unwrap();
        e["posting"]["company"] = json!(co);
        e.to_string()
    };
    let val_owner_text = words("valpostsnapowner", 20);
    let mut snapshot_lines = vec![
        ev("tr", &train_co, "2026-10-25", &words("trclean", 20)),
        ev("va-clean", &val_co, "2026-10-25", &words("vaclean", 20)),
        ev("va-late-owner", &val_co, "2026-10-25", &val_owner_text),
        ev(
            "va-near-owner",
            &val_co,
            "2026-10-25",
            &format!("{val_owner_text} extra words"),
        ),
    ];
    for i in 0..28 {
        snapshot_lines.push(ev(
            &format!("owner{i}"),
            &train_co,
            "2026-10-25",
            &words(&format!("vown{i}"), 20),
        ));
    }
    snapshot_lines.push(String::new());
    let snapshot_text = snapshot_lines.join("\n");
    let snapshot = dir.join("snapshot.jsonl");
    std::fs::write(&snapshot, &snapshot_text).unwrap();
    let freeze = freeze_with(snapshot_text.as_bytes(), 32, &dir);

    let mut label_rows: Vec<String> = (0..28)
        .map(|i| {
            json!({"key": format!("owner{i}"), "labeled_at": "2026-11-01T00:00:00Z",
                   "text_sha256": sha256_hex(words(&format!("vown{i}"), 20).as_bytes())})
            .to_string()
        })
        .collect();
    label_rows.push(
        json!({"key": "va-late-owner", "labeled_at": "2026-11-11T00:00:00Z",
               "text_sha256": sha256_hex(val_owner_text.as_bytes())})
        .to_string(),
    );
    let labels = dir.join("labels.jsonl");
    std::fs::write(&labels, label_rows.join("\n")).unwrap();

    let split_dir = dir.join("heldout").join("split");
    run_split(&SplitInputs {
        snapshot: &snapshot,
        freeze: &freeze,
        labels: &labels,
        out_dir: &split_dir,
        dedupe_mode: job_split::DedupeMode::ExactBoilerplateAware,
    })
    .unwrap();
    let e = exports(&split_dir);
    assert_eq!(e["va-clean"], "val");
    assert_eq!(e["va-late-owner"], "excluded:door_held_out_key");
    assert_eq!(
        e["va-near-owner"],
        "excluded:door_near_duplicate_of_held_out"
    );
    let report: Value = serde_json::from_str(&read(&split_dir.join("report.json"))).unwrap();
    assert_eq!(report["first_description_door"]["val_admitted"], 1);
    assert_eq!(
        report["first_description_door"]["val_refused"]["held_out_key"],
        1
    );
    assert_eq!(
        report["first_description_door"]["val_refused"]["near_duplicate_of_held_out"],
        1
    );
    assert_eq!(report["version_door"]["val:door_held_out_key"], 1);
    assert_eq!(report["version_door"]["val:door_near_duplicate"], 1);
    make_writable(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn job_pairs_run_normalizes_employer_variants_and_uses_freeze_time_cutoff() {
    let dir = scratch("known-employer-cutoff");
    std::fs::create_dir_all(dir.join("heldout")).unwrap();
    let salt = job_split::load_freeze(&real_freeze()).unwrap().salt;
    // Find a base employer name in a train bucket (neither 0 nor 1) so both variants stay out of
    // test_employer and land in train (before cutoff) / test_time (on or after cutoff).
    let base_co = (0..5000)
        .map(|i| format!("AcmeBase{i}"))
        .find(|c| {
            let b = job_split::employer_bucket(&salt, c);
            b != 0 && b != 1
        })
        .unwrap();
    let variant_early = format!("{base_co}, Inc.");
    let variant_late = format!("  {}  LLC ", base_co.to_uppercase());
    assert_eq!(
        job_split::employer_bucket(&salt, &variant_early),
        job_split::employer_bucket(&salt, &variant_late)
    );
    let new_co = (0..5000)
        .map(|i| format!("BrandNewCo{i}"))
        .find(|c| {
            let b = job_split::employer_bucket(&salt, c);
            b != 0 && b != 1
        })
        .unwrap();

    let ev = |key: &str, co: &str, day: &str, body: &str| {
        let mut e: Value = serde_json::from_str(&event(
            key,
            &format!("{day}T12:00:00Z"),
            Some(body),
            d1_ann(json!({})),
        ))
        .unwrap();
        e["posting"]["company"] = json!(co);
        e.to_string()
    };

    // Custom cutoff 2026-11-06 (NOT the hardcoded 2026-11-03):
    // - early-variant is first seen on 2026-11-04 (after 2026-11-03, before 2026-11-06), so it
    //   only enters `known` when job_pairs::run reads freeze.time_cutoff rather than "2026-11-03".
    // - late-variant is first seen on 2026-11-07 (test_time) with a legal-suffix variant of the
    //   same employer -> must be stratified as `known_employer`.
    // - late-new is first seen on 2026-11-07 with an unseen employer -> `new_employer`.
    let early_text = words("earlyvariant", 20);
    let late_text = words("latevariant", 20);
    let new_text = words("latenewco", 20);
    let mut snapshot_lines = vec![
        ev("early-variant", &variant_early, "2026-11-04", &early_text),
        ev("late-variant", &variant_late, "2026-11-07", &late_text),
        ev("late-new", &new_co, "2026-11-07", &new_text),
    ];
    let owner_co = (0..5000)
        .map(|i| format!("OwnerOnlyCo{i}"))
        .find(|c| {
            let b = job_split::employer_bucket(&salt, c);
            b != 0 && b != 1
        })
        .unwrap();
    for i in 0..28 {
        snapshot_lines.push(ev(
            &format!("owner{i}"),
            &owner_co,
            "2026-10-25",
            &words(&format!("kown{i}"), 20),
        ));
    }
    snapshot_lines.push(String::new());
    let snapshot_text = snapshot_lines.join("\n");
    let snapshot = dir.join("snapshot.jsonl");
    std::fs::write(&snapshot, &snapshot_text).unwrap();

    // Build freeze file with custom test_time cutoff 2026-11-06.
    let mut freeze_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(real_freeze()).unwrap()).unwrap();
    freeze_doc["snapshot"]["sha256"] = json!(sha256_hex(snapshot_text.as_bytes()));
    freeze_doc["snapshot"]["lines"] = json!(snapshot_text.bytes().filter(|&b| b == b'\n').count());
    freeze_doc["unit"]["counts_at_freeze"]["postings"] = json!(31);
    for rule in freeze_doc["splits"]["rules_in_precedence_order"]
        .as_array_mut()
        .unwrap()
    {
        if rule["split"].as_str() == Some("test_time") {
            rule["rule"] = json!("first_seen >= 2026-11-06 (custom cutoff for test)");
        }
    }
    let freeze = dir.join("freeze.json");
    std::fs::write(&freeze, freeze_doc.to_string()).unwrap();

    let label_rows: Vec<String> = (0..28)
        .map(|i| {
            json!({"key": format!("owner{i}"), "labeled_at": "2026-11-01T00:00:00Z",
                   "text_sha256": sha256_hex(words(&format!("kown{i}"), 20).as_bytes())})
            .to_string()
        })
        .collect();
    let labels = dir.join("labels.jsonl");
    std::fs::write(&labels, label_rows.join("\n")).unwrap();

    let fixture_doc = json!({"families": SLOTS.iter().map(|s| json!({"slot": {"name": s,
        "options": options()[*s].iter().map(|o| json!({"value": o})).collect::<Vec<_>>()}}))
        .collect::<Vec<_>>()});
    let jd_fixture = dir.join("fixture.json");
    std::fs::write(&jd_fixture, fixture_doc.to_string()).unwrap();
    let mut b = bindings();
    b.jd_fixture_sha256 = sha256_hex(fixture_doc.to_string().as_bytes());
    let prereg = dir.join("j1.json");
    std::fs::write(
        &prereg,
        json!({"format": "lappi-job-preregistration.v1",
               "amendment_2026_11_11_j2_admission": {},
               "bindings": {"jd_fixture_sha256": b.jd_fixture_sha256,
                            "jd_prompt_hash": b.jd_prompt_hash,
                            "kbmatch_fixture_sha256": b.kb_fixture_sha256,
                            "kbmatch_prompt_hash": b.kb_prompt_hash,
                            "kb_digest_sha256": b.kb_digest_sha256}})
        .to_string(),
    )
    .unwrap();
    let answered = |v: &str| json!({"reading": "answered", "value": v});
    let teacher_rows = [
        store_row(
            &b,
            "late-variant",
            SONNET,
            "2026-11-09T21:20:00Z",
            &sha256_hex(late_text.as_bytes()),
            json!({"role_fit": answered("strong_fit")}),
        ),
        store_row(
            &b,
            "late-new",
            SONNET,
            "2026-11-09T21:20:00Z",
            &sha256_hex(new_text.as_bytes()),
            json!({"role_fit": answered("strong_fit")}),
        ),
    ];
    let teacher = dir.join("teacher.jsonl");
    std::fs::write(&teacher, teacher_rows.join("\n")).unwrap();
    let retriage = dir.join("retriage.jsonl");
    std::fs::write(&retriage, "").unwrap();
    let (batches, _) = batches_for_test(&dir);
    let b1 = dir.join("b1-keys.txt");
    std::fs::write(&b1, "late-variant\nlate-new\n").unwrap();

    let split_dir = dir.join("heldout").join("split");
    run_split(&SplitInputs {
        snapshot: &snapshot,
        freeze: &freeze,
        labels: &labels,
        out_dir: &split_dir,
        dedupe_mode: job_split::DedupeMode::ExactBoilerplateAware,
    })
    .unwrap();
    let out = dir.join("pairs");
    let held = dir.join("heldout").join("pairs");
    run(&Inputs {
        snapshot: &snapshot,
        freeze: &freeze,
        prereg: &prereg,
        jd_fixture: &jd_fixture,
        teacher_store: &teacher,
        retriage_store: &retriage,
        split_dir: &split_dir,
        batches: &batches,
        b1_keys: &b1,
        out_dir: &out,
        heldout_out_dir: &held,
    })
    .unwrap();

    let test_rows: HashMap<String, Value> = read(&held.join("test_time.jsonl"))
        .lines()
        .map(|l| {
            let v: Value = serde_json::from_str(l).unwrap();
            (v["posting_key"].as_str().unwrap().to_owned(), v)
        })
        .collect();
    assert_eq!(test_rows["late-variant"]["stratum"], "known_employer");
    assert_eq!(test_rows["late-new"]["stratum"], "new_employer");
    make_writable(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn freeze_facts_reads_versioned_owner_key_policy_without_hardcoding_28() {
    let dir = std::env::temp_dir().join(format!("qd_prep_freeze_policy_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // v1 freeze manifest parses the count from the heldout_owner rule text.
    let v1_facts = freeze_facts(&real_freeze()).unwrap();
    assert_eq!(v1_facts.owner_keys_at_freeze, 28);

    // v2 freeze manifest with structured splits.owner_keys_at_freeze = 5 and no "(28 keys)" text.
    let mut v2: Value =
        serde_json::from_str(&std::fs::read_to_string(real_freeze()).unwrap()).unwrap();
    v2["format"] = json!("lappi-job-split-freeze.v2");
    v2["splits"]["owner_keys_at_freeze"] = json!(5);
    v2["splits"]["rules_in_precedence_order"][0]["rule"] =
        json!("the key is in Vani's owner-label export at snapshot time");
    let v2_path = dir.join("freeze_v2.json");
    std::fs::write(&v2_path, v2.to_string()).unwrap();

    let v2_facts = freeze_facts(&v2_path).unwrap();
    assert_eq!(v2_facts.owner_keys_at_freeze, 5);

    // owner_labels_for_freeze validates against the v2 manifest's expected count (5).
    let rows: Vec<String> = (0..5)
        .map(|i| json!({"key": format!("o{i}"), "labeled_at": "2026-11-01T00:00:00Z", "text_sha256": "x"}).to_string())
        .collect();
    let got = owner_labels_for_freeze(
        rows.join("\n").as_bytes(),
        &v2_facts.taken_utc,
        v2_facts.owner_keys_at_freeze,
    )
    .unwrap();
    assert_eq!(got.at_snapshot.len(), 5);
    assert!(owner_labels_for_freeze(rows.join("\n").as_bytes(), &v2_facts.taken_utc, 6).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn end_to_end_append_only_owner_update_and_cleared_retriage_excludes_cleared_row() {
    let fx = Fixture::new("append_only_and_retriage_clear");
    let (bindings, _, _) = load_bindings(&fx.prereg).unwrap();
    // Append an update to the first owner label after taken_utc, using its snapshot text_sha256.
    let mut labels_text = std::fs::read_to_string(&fx.labels).unwrap();
    let first_label: Value =
        serde_json::from_str(labels_text.lines().next().expect("first owner label")).unwrap();
    if !labels_text.ends_with('\n') {
        labels_text.push('\n');
    }
    labels_text.push_str(
        &json!({
            "v": 1,
            "op": "set",
            "key": first_label["key"],
            "labeled_at": "2026-11-12T00:00:00Z",
            "text_sha256": first_label["text_sha256"]
        })
        .to_string(),
    );
    labels_text.push('\n');
    std::fs::write(&fx.labels, labels_text).unwrap();

    // Find `tr`'s snapshot text_sha256 from the teacher store fixture, then write a retriage
    // set followed by a retriage clear for `tr` so no retriage reading survives for `tr`.
    let tr_sha = std::fs::read_to_string(&fx.teacher)
        .unwrap()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .find(|v| v["key"] == "tr")
        .and_then(|v| v["text_sha256"].as_str().map(str::to_owned))
        .expect("tr in teacher fixture");
    let retriage_rows = [
        json!({
            "v": 1,
            "op": "set",
            "key": "tr",
            "model": "claude-opus-4-5",
            "at": "2026-11-11T10:00:00Z",
            "prompt_hash": bindings.jd_prompt_hash,
            "fixture_sha": bindings.jd_fixture_sha256,
            "text_sha256": tr_sha,
            "slots": {
                "role_fit": {"reading": "answered", "value": "strong_fit"},
                "seniority": {"reading": "answered", "value": "senior"},
                "sponsorship": {"reading": "answered", "value": "ok"},
                "work_mode": {"reading": "answered", "value": "remote"}
            }
        })
        .to_string(),
        json!({
            "v": 1,
            "op": "clear",
            "key": "tr",
            "at": "2026-11-11T11:00:00Z"
        })
        .to_string(),
    ]
    .join("\n")
        + "\n";
    std::fs::write(&fx.retriage, retriage_rows).unwrap();

    let split_dir = fx.dir.join("heldout/split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();

    let out = fx.dir.join("out");
    let held = fx.dir.join("heldout/out");
    run(&fx.inputs(&split_dir, &out, &held)).unwrap();

    // Verify `tr` in train.jsonl has no opus/retriage reader (the cleared retriage row dropped).
    let train_lines: Vec<Value> = std::fs::read_to_string(out.join("train.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let tr_line = train_lines
        .iter()
        .find(|v| v["posting_key"] == "tr")
        .expect("tr in train.jsonl");
    assert!(
        !tr_line["readers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["source"] == "retriage_store"),
        "cleared retriage row leaked into train.jsonl: {tr_line}"
    );
    fx.remove();
}

#[test]
fn job_pairs_redacts_and_screens_all_splits_and_tasks_with_counts_only_reports() {
    let fx = Fixture::new("split-wide-pii");
    // Read the existing fixture files and enrich postings with PII/secrets across splits.
    let mut snap_lines: Vec<Value> = std::fs::read_to_string(&fx.snapshot)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut teacher_lines: Vec<Value> = std::fs::read_to_string(&fx.teacher)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    let tr_pii = format!(
        "{} Contact jobs@acme.example or +1 (415) 555-1234 or https://www.linkedin.com/in/jane-doe \
         or calendly.com/jane-doe/30min.\nRecruiter: \u{0130}smail Y\u{0131}lmaz, Senior Recruiter (he/him)",
        words("tr", 30)
    );
    let va_pii = format!(
        "{}\nReach out to Jane Doe, Talent Partner (she/her) at hr@val.example.",
        words("va", 20)
    );
    let te_pii = format!(
        "{} Schedule at https://calendly.com/test-recruiter/intro\nBest regards,\nJane Doe | Lead",
        words("te", 20)
    );
    // A posting with an unredactable secret in its description (must be refused).
    let secret_text = format!(
        "{} token sk-ant-api03-1234567890abcdef1234567890abcdef1234567890",
        words("own3", 20)
    );
    // Replace snapshot descriptions for tr, va, te, own3 and update matching teacher text_sha256.
    let mut old_to_new_sha: HashMap<String, String> = HashMap::new();
    for ev in &mut snap_lines {
        let Some(key) = ev["posting"]["key"].as_str().map(str::to_owned) else {
            continue;
        };
        let replacement = match key.as_str() {
            "tr" => Some(&tr_pii),
            "va" => Some(&va_pii),
            "te" => Some(&te_pii),
            "owner3" => Some(&secret_text),
            _ => None,
        };
        if let Some(new_desc) = replacement {
            let old_desc = ev["posting"]["description"].as_str().unwrap().to_owned();
            old_to_new_sha.insert(
                sha256_hex(old_desc.as_bytes()),
                sha256_hex(new_desc.as_bytes()),
            );
            ev["posting"]["description"] = json!(new_desc);
        }
    }
    for row in &mut teacher_lines {
        if let Some(old_sha) = row["text_sha256"].as_str()
            && let Some(new_sha) = old_to_new_sha.get(old_sha)
        {
            row["text_sha256"] = json!(new_sha);
        }
    }
    let write_jsonl = |path: &Path, vals: &[Value]| {
        let body: String = vals.iter().map(|v| v.to_string() + "\n").collect();
        std::fs::write(path, body).unwrap();
    };
    write_jsonl(&fx.snapshot, &snap_lines);
    write_jsonl(&fx.teacher, &teacher_lines);

    // Update owner labels sha256 for own3 so job-split validates against the updated snapshot.
    let mut label_lines: Vec<Value> = std::fs::read_to_string(&fx.labels)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    for row in &mut label_lines {
        if let Some(old_sha) = row["text_sha256"].as_str()
            && let Some(new_sha) = old_to_new_sha.get(old_sha)
        {
            row["text_sha256"] = json!(new_sha);
        }
    }
    write_jsonl(&fx.labels, &label_lines);

    // Recompute freeze snapshot sha256.
    let mut freeze_v: Value = serde_json::from_slice(&std::fs::read(&fx.freeze).unwrap()).unwrap();
    freeze_v["snapshot"]["sha256"] = json!(sha256_hex(&std::fs::read(&fx.snapshot).unwrap()));
    std::fs::write(&fx.freeze, freeze_v.to_string()).unwrap();

    let split_dir = fx.dir.join("heldout/split");
    run_split(&fx.split_inputs(&split_dir)).unwrap();
    let out = fx.dir.join("out");
    let held = fx.dir.join("heldout/out");
    run(&fx.inputs(&split_dir, &out, &held)).unwrap();

    // Check format v3 and text_mode on both main and held-out reports.
    let main_rep_raw = std::fs::read_to_string(out.join("report.json")).unwrap();
    let held_rep_raw = std::fs::read_to_string(held.join("report.json")).unwrap();
    let main_rep: Value = serde_json::from_str(&main_rep_raw).unwrap();
    let held_rep: Value = serde_json::from_str(&held_rep_raw).unwrap();
    assert_eq!(main_rep["format"], PAIRS_FORMAT);
    assert_eq!(held_rep["format"], PAIRS_FORMAT);
    assert_eq!(main_rep["text_mode"], TEXT_SCREEN_MODE);
    assert_eq!(held_rep["text_mode"], TEXT_SCREEN_MODE);

    // Every emitted JSONL file across main, held-out, and kb_match must carry zero residual PII
    // or secrets.
    for path in [
        out.join("train.jsonl"),
        out.join("val.jsonl"),
        out.join("kb_match/train.jsonl"),
        out.join("kb_match/val.jsonl"),
        held.join("test_time.jsonl"),
        held.join("test_employer.jsonl"),
        held.join("heldout_owner.jsonl"),
        held.join("kb_match/test_time.jsonl"),
        held.join("kb_match/test_employer.jsonl"),
        held.join("kb_match/heldout_owner.jsonl"),
    ] {
        let content = std::fs::read_to_string(&path).unwrap();
        for (idx, raw) in content.lines().enumerate() {
            let v: Value = serde_json::from_str(raw).unwrap();
            let desc = v["description"].as_str().unwrap();
            let title = v["title"].as_str().unwrap();
            let loc = v["location"].as_str().unwrap();
            let key = v["posting_key"].as_str().unwrap();
            assert!(
                redact::residual(desc).is_empty(),
                "{} line {}: residual PII in description: {desc:?}",
                path.display(),
                idx + 1
            );
            assert!(
                code_screen::screen_code(desc).is_none(),
                "{} line {}: code_screen hit in description",
                path.display(),
                idx + 1
            );
            assert!(redact::residual(title).is_empty());
            assert!(redact::residual(loc).is_empty());
            assert!(redact::residual_identifier(key).is_empty());
        }
    }

    // Verify tr, va, te were redacted cleanly, while own3 (with secret) was refused.
    let train_body = std::fs::read_to_string(out.join("train.jsonl")).unwrap();
    assert!(train_body.contains("[EMAIL]"));
    assert!(train_body.contains("[PHONE]"));
    assert!(train_body.contains("[URL]"));
    assert!(train_body.contains("[NAME]"));
    assert!(!train_body.contains("jobs@acme.example"));
    assert!(!train_body.contains("\u{0130}smail"));

    let val_kb_body = std::fs::read_to_string(out.join("kb_match/val.jsonl")).unwrap();
    assert!(val_kb_body.contains("[EMAIL]"));
    assert!(val_kb_body.contains("[NAME]"));
    assert!(!val_kb_body.contains("hr@val.example"));

    let test_time_body = std::fs::read_to_string(held.join("test_time.jsonl")).unwrap();
    assert!(test_time_body.contains("[URL]"));
    assert!(test_time_body.contains("[NAME]"));
    assert!(!test_time_body.contains("calendly.com"));

    let heldout_owner_body = std::fs::read_to_string(held.join("heldout_owner.jsonl")).unwrap();
    assert!(
        !heldout_owner_body.contains("owner3"),
        "row with secret must be refused"
    );

    // Counts-only reports record redaction and refusal summaries without leaking raw text/keys.
    assert_eq!(
        main_rep["redaction"][JD_TASK]["train"]["redaction_changed"],
        1
    );
    assert_eq!(
        main_rep["redaction"][JD_TASK]["train"]["spans_removed"]["urls"],
        2
    );
    assert_eq!(
        held_rep["redaction"][JD_TASK]["heldout_owner"]["refused_lines"],
        1
    );
    assert_eq!(
        held_rep["redaction"][JD_TASK]["heldout_owner"]["refused_by_field_kind"]["description:secret"],
        1
    );
    for forbidden in ["jobs@acme.example", "sk-ant-", "owner3", "calendly.com"] {
        assert!(
            !main_rep_raw.contains(forbidden),
            "main report leaked {forbidden}"
        );
        assert!(
            !held_rep_raw.contains(forbidden),
            "held report leaked {forbidden}"
        );
    }
    fx.remove();
}
