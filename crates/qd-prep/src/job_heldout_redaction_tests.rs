//! Tests for [`super`]: each held-out and val line is counted by what the pools' own screens
//! would do to it, per cell; the output carries no key or text; and an unpinned report, an
//! edited file, a line from the wrong split or an output outside a held-out path is refused with
//! nothing written.

use super::*;
use std::path::PathBuf;

const PROSE: &str = "We build reliable distributed storage systems and need an engineer who \
                     enjoys careful testing and clear writing about design tradeoffs";

fn line(
    split: &str,
    key: &str,
    description: &str,
    title: &str,
    stratum: &str,
    uniform: bool,
) -> Value {
    json!({"task": JD_TASK, "split": split, "posting_key": key, "description": description,
           "title": title, "location": "Remote", "stratum": stratum, "uniform_sample": uniform,
           "in_b1": false, "readers": []})
}

struct Fixture {
    root: PathBuf,
    pairs_pin: String,
    held_pin: String,
}

fn write_dir(dir: &Path, files: &[(&str, &[Value])]) -> String {
    std::fs::create_dir_all(dir).unwrap();
    let mut manifest = serde_json::Map::new();
    for (rel, lines) in files {
        let body: String = lines.iter().map(|l| l.to_string() + "\n").collect();
        std::fs::write(dir.join(rel), &body).unwrap();
        manifest.insert(
            (*rel).to_owned(),
            json!({"sha256": sha256_hex(body.as_bytes())}),
        );
    }
    let report = json!({"format": "qd-job-pairs.v2", "files": manifest}).to_string();
    std::fs::write(dir.join("report.json"), &report).unwrap();
    sha256_hex(report.as_bytes())
}

impl Fixture {
    fn new(
        name: &str,
        val: &[Value],
        test_time: &[Value],
        test_employer: &[Value],
        owner: &[Value],
    ) -> Fixture {
        let root = std::env::temp_dir().join(format!("qd-job-hr-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let pairs_pin = write_dir(&root.join("pairs"), &[("val.jsonl", val)]);
        let held_pin = write_dir(
            &root.join("heldout").join("pairs"),
            &[
                ("test_time.jsonl", test_time),
                ("test_employer.jsonl", test_employer),
                ("heldout_owner.jsonl", owner),
            ],
        );
        Fixture {
            root,
            pairs_pin,
            held_pin,
        }
    }

    fn run(&self, out: &str, pairs_pin: &str, held_pin: &str) -> (Result<String, String>, PathBuf) {
        let out_dir = self.root.join(out);
        let got = run(&Inputs {
            pairs_dir: &self.root.join("pairs"),
            pairs_report_sha256: pairs_pin,
            heldout_pairs_dir: &self.root.join("heldout").join("pairs"),
            heldout_report_sha256: held_pin,
            out_dir: &out_dir,
        });
        (got, out_dir)
    }
}

fn report(out_dir: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(out_dir.join("report.json")).unwrap()).unwrap()
}

#[test]
fn each_line_is_counted_by_what_the_pools_screens_would_do_per_cell() {
    let email = format!("{PROSE}. Apply at jobs@acme.example today");
    let f = Fixture::new(
        "cells",
        &[
            line("val", "gh:acme:1", PROSE, "Engineer", "", true),
            line("val", "gh:acme:2", &email, "Engineer", "", false),
        ],
        &[
            // Clean; a numeric job id in the key is an identifier, not a phone number.
            line(
                "test_time",
                "gh:acme:4012345678",
                PROSE,
                "Engineer",
                "known_employer",
                true,
            ),
            // Redaction removes the email: changed, admitted.
            line(
                "test_time",
                "gh:acme:3",
                &email,
                "Engineer",
                "new_employer",
                true,
            ),
            // A formatted number in the key: the key screen refuses it.
            line(
                "test_time",
                "gh:acme:415-555-1234",
                PROSE,
                "Engineer",
                "new_employer",
                false,
            ),
            // Too little left after redaction: emptied.
            line(
                "test_time",
                "gh:acme:4",
                "Call 415-555-1234 now",
                "Engineer",
                "known_employer",
                true,
            ),
        ],
        &[line(
            "test_employer",
            "gh:beta:1",
            PROSE,
            "Engineer 4155551234",
            "",
            true,
        )],
        &[],
    );
    let (got, out) = f.run("heldout/hr", &f.pairs_pin, &f.held_pin);
    let msg = got.unwrap();
    assert!(msg.contains("test_time 3/4 changed or refused"), "{msg}");
    let r = report(&out);
    assert_eq!(r["format"], FORMAT);
    let c = &r["cells"];

    assert_eq!(c["val"]["lines"], 2);
    assert_eq!(c["val"]["redaction_changed"], 1);
    assert_eq!(c["val"]["spans_removed"]["emails"], 1);
    assert_eq!(c["uniform/val"]["lines"], 1);
    assert_eq!(c["uniform/val"]["changed_or_refused"], 0);

    let tt = &c["test_time"];
    assert_eq!(tt["lines"], 4);
    assert_eq!(
        tt["redaction_changed"], 2,
        "the email line and the emptied line"
    );
    assert_eq!(
        tt["text_refused_by_kind"],
        json!({"emptied_by_redaction": 1, "residual_pii": 1})
    );
    assert_eq!(
        tt["text_refused_by_field_kind"],
        json!({"posting_key:phone": 1})
    );
    assert_eq!(tt["changed_or_refused"], 3);
    assert_eq!(c["test_time/known_employer"]["lines"], 2);
    assert_eq!(c["test_time/new_employer"]["changed_or_refused"], 2);
    assert_eq!(c["uniform/test_time"]["lines"], 3);
    assert_eq!(c["uniform/test_time/new_employer"]["redaction_changed"], 1);

    let te = &c["test_employer"];
    assert_eq!(te["title_location_refused_lines"], 1);
    assert_eq!(
        te["title_location_refused_by_field_kind"],
        json!({"title:phone": 1})
    );
    assert_eq!(te["redaction_changed"], 0);
    assert_eq!(te["changed_or_refused"], 1);

    // An empty split is a zero, not an absence.
    assert_eq!(c["heldout_owner"]["lines"], 0);
    assert_eq!(r["inputs"]["files"]["heldout_owner.jsonl"]["lines"], 0);
}

#[test]
fn the_report_carries_no_key_and_no_text_and_is_read_only() {
    let secret_key = "gh:zeta-unique-board:98765";
    let text = format!("{PROSE} with the zebrafinch-unique-marker team");
    let f = Fixture::new(
        "no-text",
        &[line(
            "val",
            secret_key,
            &text,
            "Zebrafinch Engineer",
            "",
            true,
        )],
        &[line(
            "test_time",
            "gh:acme:5",
            &text,
            "Engineer",
            "known_employer",
            true,
        )],
        &[],
        &[line(
            "heldout_owner",
            "gh:acme:6",
            &text,
            "Engineer",
            "",
            false,
        )],
    );
    let (got, out) = f.run("heldout/hr", &f.pairs_pin, &f.held_pin);
    got.unwrap();
    let bytes = std::fs::read_to_string(out.join("report.json")).unwrap();
    for needle in [
        "zeta-unique-board",
        "98765",
        "zebrafinch",
        "Zebrafinch",
        "distributed storage",
    ] {
        assert!(!bytes.contains(needle), "the report carries {needle:?}");
    }
    assert!(
        std::fs::metadata(out.join("report.json"))
            .unwrap()
            .permissions()
            .readonly()
    );
}

#[test]
fn an_unpinned_report_an_edited_file_a_wrong_split_or_an_unmarked_output_is_refused() {
    let ok = [line("val", "gh:acme:1", PROSE, "Engineer", "", true)];
    let tt = [line(
        "test_time",
        "gh:acme:2",
        PROSE,
        "Engineer",
        "known_employer",
        true,
    )];
    let f = Fixture::new("refusals", &ok, &tt, &[], &[]);

    let (got, out) = f.run("heldout/a", &"0".repeat(64), &f.held_pin);
    assert!(got.unwrap_err().contains("pairs report hashes to"));
    assert!(!out.exists());
    let (got, out) = f.run("heldout/b", &f.pairs_pin, &"0".repeat(64));
    assert!(got.unwrap_err().contains("held-out pairs report hashes to"));
    assert!(!out.exists());
    let (got, out) = f.run("plain-out", &f.pairs_pin, &f.held_pin);
    assert!(got.unwrap_err().contains("--out-dir"));
    assert!(!out.exists());

    // An edited file no longer hashes to its report's record.
    let p = f.root.join("heldout").join("pairs").join("test_time.jsonl");
    let mut body = std::fs::read_to_string(&p).unwrap();
    body.push('\n');
    std::fs::write(&p, body).unwrap();
    let (got, out) = f.run("heldout/c", &f.pairs_pin, &f.held_pin);
    assert!(got.unwrap_err().contains("test_time.jsonl hashes to"));
    assert!(!out.exists());

    // A val file holding a test line is refused, not counted.
    let g = Fixture::new(
        "wrong-split",
        &[line(
            "test_time",
            "gh:acme:1",
            PROSE,
            "Engineer",
            "known_employer",
            true,
        )],
        &tt,
        &[],
        &[],
    );
    let (got, out) = g.run("heldout/d", &g.pairs_pin, &g.held_pin);
    assert!(got.unwrap_err().contains("not a career.jd_triage val line"));
    assert!(!out.exists());
}

#[test]
fn the_count_uses_the_same_text_screen_as_the_pool_gate() {
    // gate = door + text_screen + field screens: on a line the door passes, gate and text_screen
    // agree on the text verdict, so the held-out count is what the pool would have done.
    let held = "A held out posting about marine biology fieldwork, boat safety drills and weekly \
                sampling trips along the northern coast with a small research crew";
    let door =
        crate::posting_door::PostingDoor::build(20260919, &[("held".to_owned(), held.to_owned())])
            .unwrap();
    for (key, text) in [
        ("gh:acme:4012345678", PROSE.to_owned()),
        ("gh:acme:415-555-1234", PROSE.to_owned()),
        ("gh:acme:1", format!("{PROSE}. Mail jobs@acme.example")),
        // Eight words for the door's 8-gram, fewer than eight content words once redacted.
        (
            "gh:acme:1",
            "Call 415-555-1234 or 415-555-9876 or mail jobs@acme.example or hr@acme.example today please"
                .to_owned(),
        ),
    ] {
        // The comparison holds only where the door passes: assert that, so a case the door
        // refuses cannot stand in for a text-screen verdict.
        door.check(key, &text).unwrap_or_else(|e| panic!("{key}: the door refused {}", e.kind()));
        let g =crate::vani_pool::gate(key, "role_fit", &text, &["claude-sonnet-5-5"], "partial_fit", &door)
            .map(|r| r.text)
            .map_err(|e| e.kind());
        let t = text_screen(key, &text).map(|r| r.text).map_err(|e| e.kind());
        assert_eq!(g, t, "{key}");
    }
    // The four cases cover a pass, a key refusal, a change and an emptied refusal.
    let verdicts: Vec<_> = [
        ("gh:acme:4012345678", PROSE),
        ("gh:acme:415-555-1234", PROSE),
    ]
    .iter()
    .map(|(k, t)| text_screen(k, t).map(|_| ()).map_err(|e| e.kind()))
    .collect();
    assert_eq!(verdicts, vec![Ok(()), Err("residual_pii")]);
    assert_eq!(
        text_screen(
            "gh:acme:1",
            "Call 415-555-1234 or 415-555-9876 or mail jobs@acme.example or hr@acme.example today please"
        )
        .map(|_| ())
        .map_err(|e| e.kind()),
        Err("emptied_by_redaction")
    );
}

#[test]
fn url_spans_are_counted_alongside_emails_phones_and_names() {
    let with_url = format!("{PROSE}. Book at https://calendly.com/jane-doe/30min");
    let f = Fixture::new(
        "urls",
        &[line("val", "gh:acme:1", &with_url, "Engineer", "", true)],
        &[],
        &[],
        &[],
    );
    let (got, out) = f.run("heldout/urls", &f.pairs_pin, &f.held_pin);
    got.unwrap();
    let r = report(&out);
    assert_eq!(r["cells"]["val"]["redaction_changed"], 1);
    assert_eq!(r["cells"]["val"]["spans_removed"]["urls"], 1);
}
