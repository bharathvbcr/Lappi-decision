//! Tests for [`super`]: the config's key and bound refusals, r assignment by block, prefix
//! stability in R, the cross-class collision refusal, dedupe, fail-closed on an unreachable cell,
//! and a small build whose every cell reaches its minimum at R* and not at R*−1.

use super::*;

fn config_json(extra: &str) -> String {
    format!(
        r#"{{"format": "qd-job-floor-config.v1", "kind": "career", "generator": "g",
            "seed": 20261111, "min_distinct_per_cell": 200, "rows_per_template_min": 1,
            "rows_per_template_max": 10000, "max_rows": 400000, "distinct": "d",
            "output_format": "qd-job-floor.v1", "registered_by": "r"{extra}}}"#
    )
}

fn small(min: usize, max_r: usize) -> FloorConfig {
    FloorConfig {
        seed: 20261111,
        min_distinct_per_cell: min,
        rows_per_template_min: 1,
        rows_per_template_max: max_r,
        max_rows: synth::MAX_ROWS,
    }
}

#[test]
fn the_committed_config_parses_and_unknown_or_missing_keys_are_refused() {
    let c = parse_config(config_json("").as_bytes()).unwrap();
    assert_eq!(c.seed, 20261111);
    assert_eq!(c.min_distinct_per_cell, 200);
    assert_eq!(c.rows_per_template_max, 10_000);

    let e = parse_config(config_json(r#", "val_templates_per_class": 1"#).as_bytes()).unwrap_err();
    assert!(e.contains("unknown key"), "{e}");

    let missing = config_json("").replace(r#""max_rows": 400000, "#, "");
    assert!(
        parse_config(missing.as_bytes())
            .unwrap_err()
            .contains("missing key")
    );

    let past = config_json("").replace("10000", "10001");
    assert!(
        parse_config(past.as_bytes())
            .unwrap_err()
            .contains("rows_per_template_max")
    );

    let wrong = config_json("").replace("qd-job-floor.v1", "qd-job-pool.v2");
    assert!(
        parse_config(wrong.as_bytes())
            .unwrap_err()
            .contains("output_format")
    );
}

#[test]
fn the_committed_config_file_parses() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/synth/career-floor-j4-2026-11-14.json");
    let c = parse_config(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(c, small(200, 10_000));
}

#[test]
fn r_is_the_position_in_each_template_block() {
    let rows = rows_at(20261111, 3).unwrap();
    assert!(!rows.is_empty());
    assert_eq!(rows.len() % 3, 0);
    for block in rows.chunks(3) {
        assert_eq!(block.iter().map(|r| r.r).collect::<Vec<_>>(), vec![0, 1, 2]);
        assert!(
            block
                .iter()
                .all(|r| r.template == block[0].template && r.family == block[0].family)
        );
    }
}

#[test]
fn rows_are_prefix_stable_in_r() {
    let at2 = rows_at(20261111, 2).unwrap();
    let at3 = rows_at(20261111, 3).unwrap();
    let mut by_block: BTreeMap<(String, String), Vec<&FloorRow>> = BTreeMap::new();
    for r in &at3 {
        by_block
            .entry((r.family.clone(), r.template.clone()))
            .or_default()
            .push(r);
    }
    assert_eq!(at2.len() / 2, by_block.len());
    for r in &at2 {
        let block = &by_block[&(r.family.clone(), r.template.clone())];
        assert_eq!(
            block[r.r], r,
            "row r={} of {} moved between R=2 and R=3",
            r.r, r.template
        );
    }
}

fn row(slot: &str, class: &str, context: &str) -> FloorRow {
    FloorRow {
        family: "career.jd_work_mode".into(),
        slot: slot.into(),
        class_index: 0,
        class: class.into(),
        template: "t".into(),
        r: 0,
        context: context.into(),
        context_sha256: sha256_hex(context.as_bytes()),
    }
}

#[test]
fn one_context_under_two_classes_of_a_slot_refuses_the_build() {
    let rows = vec![
        row("work_mode", "remote", "same"),
        row("work_mode", "onsite", "same"),
    ];
    let e = tally(&rows).unwrap_err();
    assert!(
        e.contains("cross-class collision") && !e.contains("same\""),
        "{e}"
    );
    // The same context in two different slots is not a collision.
    let ok = vec![
        row("work_mode", "remote", "same"),
        row("seniority", "senior", "same"),
    ];
    tally(&ok).unwrap();
}

#[test]
fn exact_duplicates_are_removed_and_distinct_counts_headers() {
    let rows = vec![
        row("work_mode", "remote", "a"),
        row("work_mode", "remote", "a"),
        row("work_mode", "remote", "Target roles: x\n\na"),
    ];
    let cells = tally(&rows).unwrap();
    let c = &cells[&("work_mode".to_owned(), "remote".to_owned())];
    assert_eq!((c.rows, c.distinct, c.distinct_header_stripped), (3, 2, 1));
    let kept = dedupe(rows);
    assert_eq!(kept.len(), 2);
    assert_eq!(strip_header("Target roles: x\n\nbody"), "body");
    assert_eq!(strip_header("Title: y\n\nbody"), "Title: y\n\nbody");
}

fn unrelated_door() -> PostingDoor {
    let body = (0..40)
        .map(|i| format!("unrelatedheldoutword{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    PostingDoor::build(20260919, &[("held-secret-key-999".to_owned(), body)]).unwrap()
}

#[test]
fn an_unreachable_cell_fails_closed_with_counts_only() {
    let door = unrelated_door();
    let e = build(&small(1_000_000, 2), &door).err().unwrap();
    assert!(e.starts_with("unreachable"), "{e}");
    assert!(!e.contains("Title:"), "{e}");
    let mut capped = small(1_000_000, 50);
    capped.max_rows = 10;
    assert!(
        build(&capped, &door)
            .err()
            .unwrap()
            .contains("above max_rows")
    );
}

#[test]
fn a_small_floor_stops_at_the_first_r_where_every_cell_is_full() {
    let door = unrelated_door();
    let f = build(&small(5, 100), &door).unwrap();
    assert!(f.cells.values().all(|c| c.distinct >= 5));
    if let Some(before) = &f.cells_before {
        assert!(before.values().any(|c| c.distinct < 5));
        assert!(f.r_star > 1);
    } else {
        assert_eq!(f.r_star, 1);
    }
    // Every fixture cell is present, and the rows written are exactly the distinct ones.
    assert_eq!(f.cells.len(), empty_cells().unwrap().len());
    let distinct: usize = f.cells.values().map(|c| c.distinct).sum();
    assert_eq!(f.rows.len(), distinct);
    assert_eq!(f.decontamination.refused_rows, 0);
    assert_eq!(f.decontamination.screened_rows, f.generated_rows);
    let rep = report(&f, &small(5, 100), "cfg", "split-sha", "sig-sha", "rows");
    assert_eq!(rep["r_star"], f.r_star);
    assert_eq!(rep["leak_probe"]["state"], "ran");
    assert_eq!(rep["leak_probe"]["passed"], true);
    assert_eq!(rep["decontamination"]["state"], "ran");
    assert_eq!(rep["decontamination"]["passed"], true);
    assert_eq!(rep["decontamination"]["refused_rows"], 0);
    assert!(!rep.to_string().contains("Title:"));
    assert!(!rep.to_string().contains("held-secret-key-999"));
}

#[test]
fn floor_screening_blocks_both_full_and_header_stripped_collisions_without_leaking_keys() {
    let generated = rows_at(20261111, 1).unwrap();
    let with_hdr = generated
        .iter()
        .find(|r| r.context.starts_with(HEADER_PREFIX))
        .expect("a floor row with Target roles header");
    let stripped = strip_header(&with_hdr.context).to_owned();
    assert_ne!(stripped, with_hdr.context);

    // A held-out posting matching the header-stripped body must block the synthetic row.
    let door = PostingDoor::build(
        20260919,
        &[("secret-held-posting-key".to_owned(), stripped)],
    )
    .unwrap();
    assert!(screen_context(&door, &with_hdr.context).is_err());

    let f = build(&small(5, 100), &door).unwrap();
    assert!(
        f.decontamination.refused_rows > 0,
        "expected colliding floor row(s) to be blocked"
    );
    assert!(
        !f.rows
            .iter()
            .any(|r| r.context_sha256 == with_hdr.context_sha256),
        "colliding floor row entered rows.jsonl"
    );
    let rep = report(&f, &small(5, 100), "cfg", "split-sha", "sig-sha", "rows");
    assert_eq!(rep["decontamination"]["state"], "ran");
    assert_eq!(rep["decontamination"]["passed"], true);
    assert!(rep["decontamination"]["refused_rows"].as_u64().unwrap() > 0);
    assert!(!rep.to_string().contains("secret-held-posting-key"));
}

#[test]
fn run_fails_closed_without_a_valid_held_out_door_and_writes_0444_on_valid_run() {
    use std::os::unix::fs::PermissionsExt;

    let root = std::env::temp_dir().join(format!("qd-job-floor-run-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let cfg_str = config_json("")
        .replace(
            "\"min_distinct_per_cell\": 200",
            "\"min_distinct_per_cell\": 5",
        )
        .replace(
            "\"rows_per_template_max\": 10000",
            "\"rows_per_template_max\": 50",
        );
    let cfg_path = root.join("floor-config.json");
    std::fs::write(&cfg_path, &cfg_str).unwrap();
    let cfg_sha = sha256_hex(cfg_str.as_bytes());

    // 1. Missing split_dir fails closed with nothing written.
    let bad_out = root.join("out-missing");
    let err = run(&Inputs {
        config: &cfg_path,
        config_sha256: &cfg_sha,
        split_dir: &root.join("heldout/missing-split"),
        split_report_sha256: "0000",
        out_dir: &bad_out,
    })
    .unwrap_err();
    assert!(err.contains("split report"), "{err}");
    assert!(!bad_out.exists());

    // 2. Valid pinned split report + held-out signature door succeeds and writes 0444 files.
    let split_dir = root.join("heldout").join("split");
    let sig_path = split_dir.join("signatures.json");
    unrelated_door().write(&sig_path).unwrap();
    let sig_sha = sha256_hex(&std::fs::read(&sig_path).unwrap());
    let split_rep = json!({
        "format": "qd-job-split.v1",
        "inputs": {"signatures_sha256": sig_sha}
    })
    .to_string();
    std::fs::write(split_dir.join("report.json"), &split_rep).unwrap();
    let split_sha = sha256_hex(split_rep.as_bytes());

    // Wrong split report pin fails closed.
    let wrong_out = root.join("out-wrong-pin");
    let err = run(&Inputs {
        config: &cfg_path,
        config_sha256: &cfg_sha,
        split_dir: &split_dir,
        split_report_sha256: "deadbeef",
        out_dir: &wrong_out,
    })
    .unwrap_err();
    assert!(err.contains("hashes to"), "{err}");
    assert!(!wrong_out.exists());

    let ok_out = root.join("out-ok");
    let summary = run(&Inputs {
        config: &cfg_path,
        config_sha256: &cfg_sha,
        split_dir: &split_dir,
        split_report_sha256: &split_sha,
        out_dir: &ok_out,
    })
    .unwrap();
    assert!(summary.contains("job-floor:"), "{summary}");
    let rep: Value =
        serde_json::from_str(&std::fs::read_to_string(ok_out.join("report.json")).unwrap())
            .unwrap();
    assert_eq!(rep["decontamination"]["state"], "ran");
    assert_eq!(rep["decontamination"]["passed"], true);
    assert_eq!(rep["leak_probe"]["state"], "ran");
    assert_eq!(rep["leak_probe"]["passed"], true);
    assert_eq!(
        std::fs::metadata(ok_out.join("rows.jsonl"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o444
    );
    assert_eq!(
        std::fs::metadata(ok_out.join("report.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o444
    );

    // Clean up (make writable first).
    let _ = std::fs::set_permissions(
        ok_out.join("rows.jsonl"),
        std::fs::Permissions::from_mode(0o644),
    );
    let _ = std::fs::set_permissions(
        ok_out.join("report.json"),
        std::fs::Permissions::from_mode(0o644),
    );
    let _ = std::fs::remove_dir_all(&root);
}
