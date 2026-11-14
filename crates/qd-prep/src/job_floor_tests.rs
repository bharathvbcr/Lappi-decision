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

#[test]
fn an_unreachable_cell_fails_closed_with_counts_only() {
    let e = build(&small(1_000_000, 2)).err().unwrap();
    assert!(e.starts_with("unreachable"), "{e}");
    assert!(!e.contains("Title:"), "{e}");
    let mut capped = small(1_000_000, 50);
    capped.max_rows = 10;
    assert!(build(&capped).err().unwrap().contains("above max_rows"));
}

#[test]
fn a_small_floor_stops_at_the_first_r_where_every_cell_is_full() {
    let f = build(&small(5, 100)).unwrap();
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
    let rep = report(&f, &small(5, 100), "cfg", "rows");
    assert_eq!(rep["r_star"], f.r_star);
    assert_eq!(rep["leak_probe"], "not_run");
    assert!(!rep.to_string().contains("Title:"));
}
