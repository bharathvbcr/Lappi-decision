//! The J4 BINN arm's held-out path (`amendment_2026_11_16_j4_binn_arm`, as
//! `amendment_2026_11_16_j4_binn_arm_scorer` and Fable's ruling of 2026-11-16 amend its reader):
//!
//! * [`proof_row`]: the scorer binding. BINN's `dense-readout prove`, given each selected seed's
//!   raw val rows (`val.raw.f32`), must reproduce that cell's `val_logits.f32` byte for byte. The
//!   row names the scorer build, the BINN commit and this wrapper's build.
//! * [`heldout_pass`] (`qd-heads binn-score`): the only permitted entry to a BINN held-out read.
//!   It checks the supplement row, the base's BINN frozen row, the cells, a matching all-equal
//!   proof row and the held-out cache, then runs `dense-readout score` for the four slots of one
//!   sub-arm into a temporary directory and renames it into place once.
//! * [`records_pass`] (`qd-heads binn-records`): the metrics-side join. It reads arm c's records
//!   at the same base and set (row identity, cluster, reference), the cache's `index.jsonl` and
//!   BINN's logits, applies each seed's frozen temperature and writes records in the head arms'
//!   format under a kind of its own. It reads no held-out line or vector.
//! * [`report_row`] (`qd-heads binn-report`): the registered comparisons, printed as above or
//!   not shown, never worse.
//!
//! Every number this module writes to the ledger is an aggregate; records stay mode 0400 under
//! `heldout/`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use qd_export::safetensors::sha256_file;
use qd_prep::files;
use qd_prep::sha256::sha256_hex;
use serde_json::{Value, json};

use crate::binn::{
    CLAIM, EXCEPTION, Encoding, ExportMeta, LABEL, SLOTS, SUPPLEMENT_KIND, T_STEPS, frozen_kind,
    read_export, selection_kind,
};
use crate::heldout::{
    LedgerLine, MANIFEST_KIND, exactly_one, features_dir, features_kind, set_name,
};
use crate::run::append_row;
use crate::score::{RECORDS_FORMAT, SCORES_KIND, seed_entry};

/// The addendum that binds the scorer by proof row and moves the refusal into this wrapper.
pub const SCORER_ADDENDUM: &str = "amendment_2026_11_16_j4_binn_arm_scorer";
pub const LOGITS_KIND: &str = "job-model-j4-binn-heldout-logits";
pub const RECORDS_KIND: &str = "job-model-j4-binn-heldout-scores";
pub const REPORT_KIND: &str = "job-model-j4-binn-report";
pub const LOGITS_FORMAT: &str = "qd-j4-binn-heldout-logits.v1";
const MAX_RECORDS_BYTES: u64 = 1 << 30;
const MAX_SMALL_BYTES: u64 = 64 << 20;

pub fn proof_kind(base: &str) -> String {
    format!("job-model-j4-binn-scorer-proof-{base}")
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// sha256 of a file, streamed.
pub fn file_sha256(path: &Path) -> Result<String, String> {
    sha256_file(path)
        .map(hex)
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn encoding_of(sub_arm: &str) -> Result<Encoding, String> {
    Encoding::ALL
        .into_iter()
        .find(|e| e.sub_arm() == sub_arm)
        .ok_or_else(|| format!("--sub-arm {sub_arm:?}: binn_latency or binn_constant"))
}

/// One selected seed, its cell held to the frozen row.
#[derive(Clone, Debug)]
pub struct SeedPin {
    pub seed: u64,
    pub cell_dir: PathBuf,
    pub beta: f64,
}

/// One (sub-arm, slot) of a base's BINN frozen row.
#[derive(Debug)]
pub struct Selected {
    pub enc: Encoding,
    pub slot: String,
    pub seeds: Vec<SeedPin>,
    pub export: ExportMeta,
    pub report_path: PathBuf,
    pub report_sha256: String,
}

/// The base's BINN frozen row and its eight selections. Each selection row is found by the line
/// sha256 the frozen row records; each export is held to the selection row's meta sha256; each
/// selected seed's `cell.json`, `readout.shdwgt` and `val_logits.f32` to its recorded sha256.
pub fn frozen_selection<'l>(
    lines: &'l [LedgerLine],
    base: &str,
    export_root: &Path,
) -> Result<(&'l LedgerLine, Vec<Selected>), String> {
    let frozen = exactly_one(lines, &frozen_kind(base))?;
    let entries = frozen.row["entries"]
        .as_array()
        .ok_or("the BINN frozen row has no entries")?;
    let mut out = Vec::new();
    for e in entries {
        let enc = encoding_of(e["arm"].as_str().ok_or("a frozen entry has no arm")?)?;
        let slot = e["slot"].as_str().ok_or("a frozen entry has no slot")?;
        let sel = lines
            .iter()
            .find(|l| e["selection_line_sha256"] == l.sha256.as_str())
            .ok_or_else(|| {
                format!(
                    "{} {slot}: the selection row is not in the ledger",
                    enc.sub_arm()
                )
            })?;
        if sel.row["kind"] != selection_kind(base).as_str()
            || sel.row["arm"] != enc.sub_arm()
            || sel.row["slot"] != slot
        {
            return Err(format!(
                "{} {slot}: the frozen row's selection line is another row",
                enc.sub_arm()
            ));
        }
        if sel.row["per_seed"] != e["per_seed"] {
            return Err(format!(
                "{} {slot}: the frozen row's seeds differ from the selection row's",
                enc.sub_arm()
            ));
        }
        let export = read_export(&export_root.join(base).join("c").join(slot))?;
        if sel.row["export_meta_sha256"] != export.meta_sha256.as_str() {
            return Err(format!(
                "{slot}: the export differs from the selection row's"
            ));
        }
        let mut seeds = Vec::new();
        for s in sel.row["per_seed"]
            .as_array()
            .ok_or("a selection row has no per_seed")?
        {
            let dir = PathBuf::from(s["cell_dir"].as_str().ok_or("a seed has no cell_dir")?);
            for (name, key) in [
                ("cell.json", "cell_sha256"),
                ("readout.shdwgt", "readout_sha256"),
                ("val_logits.f32", "val_logits_sha256"),
            ] {
                if s[key] != file_sha256(&dir.join(name))?.as_str() {
                    return Err(format!(
                        "{}/{name} differs from the frozen row",
                        dir.display()
                    ));
                }
            }
            let beta = s["beta"]
                .as_f64()
                .filter(|b| b.is_finite() && *b > 0.0)
                .ok_or("a selected seed has no positive beta")?;
            seeds.push(SeedPin {
                seed: s["seed"].as_u64().ok_or("a seed that is not an integer")?,
                cell_dir: dir,
                beta,
            });
        }
        if seeds.is_empty() {
            return Err(format!("{} {slot}: no selected seed", enc.sub_arm()));
        }
        out.push(Selected {
            enc,
            slot: slot.to_owned(),
            seeds,
            export,
            report_path: PathBuf::from(
                sel.row["report_path"]
                    .as_str()
                    .ok_or("a selection row has no report_path")?,
            ),
            report_sha256: sel.row["report_sha256"]
                .as_str()
                .ok_or("a selection row has no report_sha256")?
                .to_owned(),
        });
    }
    for enc in Encoding::ALL {
        for slot in SLOTS {
            if !out.iter().any(|s| s.enc == enc && s.slot == slot) {
                return Err(format!(
                    "the BINN frozen row has no {} {slot} entry",
                    enc.sub_arm()
                ));
            }
        }
    }
    Ok((frozen, out))
}

/// BINN's `dense-readout prove` and `score`.
pub trait Scorer {
    /// Whether the read-out in `cell`, given the raw val rows, reproduces its `val_logits.f32`.
    fn prove(
        &self,
        cell: &Path,
        input: &Path,
        ex: &ExportMeta,
        enc: Encoding,
    ) -> Result<bool, String>;
    /// Write each read-out's logits over `input`'s raw rows under `out` (once).
    fn score(
        &self,
        cells: &[PathBuf],
        input: &Path,
        ex: &ExportMeta,
        enc: Encoding,
        out: &Path,
        supplement_line_sha256: &str,
    ) -> Result<(), String>;
}

/// The kept `dense-readout` binary.
pub struct BinaryScorer {
    pub exe: PathBuf,
}

impl BinaryScorer {
    fn base_args(&self, input: &Path, ex: &ExportMeta, enc: Encoding) -> Vec<String> {
        vec![
            "--exception".into(),
            EXCEPTION.into(),
            "--input".into(),
            input.display().to_string(),
            "--d".into(),
            ex.d.to_string(),
            "--k".into(),
            ex.k.to_string(),
            "--encoding".into(),
            enc.name().into(),
            "--t-steps".into(),
            T_STEPS.to_string(),
        ]
    }
}

impl Scorer for BinaryScorer {
    fn prove(
        &self,
        cell: &Path,
        input: &Path,
        ex: &ExportMeta,
        enc: Encoding,
    ) -> Result<bool, String> {
        let mut args = vec![
            "prove".to_owned(),
            "--cells".into(),
            cell.display().to_string(),
        ];
        args.extend(self.base_args(input, ex, enc));
        let out = Command::new(&self.exe)
            .args(&args)
            .output()
            .map_err(|e| format!("{}: {e}", self.exe.display()))?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.success() && stdout.starts_with("val proof: equal") {
            Ok(true)
        } else if !out.status.success() && stderr.contains("val proof: unequal") {
            Ok(false)
        } else {
            Err(format!("dense-readout prove failed: {}", stderr.trim()))
        }
    }

    fn score(
        &self,
        cells: &[PathBuf],
        input: &Path,
        ex: &ExportMeta,
        enc: Encoding,
        out: &Path,
        supplement_line_sha256: &str,
    ) -> Result<(), String> {
        let list: Vec<String> = cells.iter().map(|c| c.display().to_string()).collect();
        let mut args = vec!["score".to_owned(), "--cells".into(), list.join(",")];
        args.extend(self.base_args(input, ex, enc));
        args.extend([
            "--out".into(),
            out.display().to_string(),
            "--supplement-line-sha256".into(),
            supplement_line_sha256.to_owned(),
        ]);
        let o = Command::new(&self.exe)
            .args(&args)
            .output()
            .map_err(|e| format!("{}: {e}", self.exe.display()))?;
        if !o.status.success() {
            return Err(format!(
                "dense-readout score failed: {}",
                String::from_utf8_lossy(&o.stderr).trim()
            ));
        }
        Ok(())
    }
}

/// `job-model-j4-binn-scorer-proof-<base>`: every selected seed of the base proved by the scorer
/// build. Written whatever the outcome; a test read needs one that reads equal throughout.
#[allow(clippy::too_many_arguments)]
pub fn proof_row(
    lines: &[LedgerLine],
    base: &str,
    export_root: &Path,
    scorer: &dyn Scorer,
    scorer_sha256: &str,
    binn_commit: &str,
    exe: &str,
    code_commit: &str,
) -> Result<Value, String> {
    let (frozen, selected) = frozen_selection(lines, base, export_root)?;
    let mut entries = Vec::new();
    let mut all_equal = true;
    let mut proved = 0usize;
    for s in &selected {
        let input = s.export.dir.join("val.raw.f32");
        let mut seeds = Vec::new();
        for p in &s.seeds {
            let equal = scorer.prove(&p.cell_dir, &input, &s.export, s.enc)?;
            all_equal &= equal;
            proved += 1;
            seeds.push(json!({"seed": p.seed, "equal": equal}));
        }
        entries.push(json!({"arm": s.enc.sub_arm(), "slot": s.slot, "seeds": seeds}));
    }
    Ok(json!({"kind": proof_kind(base), "base": base,
        "scorer_dense_readout_sha256": scorer_sha256, "binn_commit": binn_commit,
        "qd_heads_sha256": exe, "frozen_line_sha256": frozen.sha256, "entries": entries,
        "seeds_proved": proved, "all_equal": all_equal, "label": LABEL, "code_commit": code_commit,
        "rule": "dense-readout prove standardises val.raw.f32 with each cell's mean.f64 and std.f64 as ((f64(v) - mean) / std) as f32 and must reproduce val_logits.f32 byte for byte",
        "note": "no held-out row read; val rows only"}))
}

/// The held-out cache of `base` and `set` as its features row and the manifest's build name it.
struct Cache {
    dir: PathBuf,
    features_line_sha256: String,
    hidden: usize,
    vectors: usize,
    /// The features row's `counts.rows`: the number of eval lines `index.jsonl` must map.
    rows: usize,
}

fn check_cache(
    lines: &[LedgerLine],
    build_root: &Path,
    base: &str,
    set: &str,
) -> Result<Cache, String> {
    let manifest = exactly_one(lines, MANIFEST_KIND)?;
    let kind = features_kind(base);
    let m: Vec<&LedgerLine> = lines
        .iter()
        .filter(|l| l.row["kind"] == kind.as_str() && l.row["set"] == set)
        .collect();
    let [feat] = m.as_slice() else {
        return Err(format!(
            "{} {kind} rows for {set}; exactly one is required",
            m.len()
        ));
    };
    // The step-3 build extracted it: the build that wrote the manifest.
    if feat.row["binary_sha256"] != manifest.row["binary_sha256"] {
        return Err("the held-out features row does not name the step-3 build".into());
    }
    let dir = features_dir(build_root, base, set);
    let report_bytes =
        files::read_bounded(&dir.join("report.json"), MAX_SMALL_BYTES, "features report")?;
    if feat.row["report_sha256"] != sha256_hex(&report_bytes).as_str() {
        return Err("the held-out features report differs from its row".into());
    }
    let vec_path = dir.join(qd_span_extract::posting::VEC);
    if feat.row["vec_sha256"] != file_sha256(&vec_path)?.as_str() {
        return Err("the held-out vectors differ from their row".into());
    }
    let report: Value =
        serde_json::from_slice(&report_bytes).map_err(|e| format!("features report: {e}"))?;
    let hidden = report["hidden"]
        .as_u64()
        .filter(|&h| h > 0)
        .ok_or("the features report has no hidden width")? as usize;
    let vectors = report["counts"]["distinct_texts"]
        .as_u64()
        .ok_or("the features report has no distinct_texts")? as usize;
    let size = std::fs::metadata(&vec_path)
        .map_err(|e| format!("{}: {e}", vec_path.display()))?
        .len();
    if size != (vectors * hidden * 4) as u64 {
        return Err(format!(
            "vec.f32 is {size} bytes, not {vectors} rows x {hidden} x 4"
        ));
    }
    let rows = feat.row["counts"]["rows"]
        .as_u64()
        .ok_or("the held-out features row has no counts.rows")? as usize;
    Ok(Cache {
        dir,
        features_line_sha256: feat.sha256.clone(),
        hidden,
        vectors,
        rows,
    })
}

pub fn logits_dir(build_root: &Path, base: &str, set: &str, sub_arm: &str) -> PathBuf {
    build_root
        .join("heldout")
        .join("binn")
        .join(base)
        .join(set)
        .join(sub_arm)
}

/// `qd-heads binn-score`: one sub-arm's held-out logits at one base and set, once. Returns the
/// ledger row (appended).
#[allow(clippy::too_many_arguments)]
pub fn heldout_pass(
    ledger: &Path,
    build_root: &Path,
    export_root: &Path,
    base: &str,
    set: &str,
    sub_arm: &str,
    scorer: &dyn Scorer,
    scorer_sha256: &str,
    exe: &str,
    code_commit: &str,
) -> Result<Value, String> {
    let set = set_name(set)?;
    let enc = encoding_of(sub_arm)?;
    let lines = crate::heldout::ledger_lines(ledger)?;
    let supplement = exactly_one(&lines, SUPPLEMENT_KIND)
        .map_err(|e| format!("a BINN held-out read needs the supplementary manifest row: {e}"))?;
    let (frozen, selected) = frozen_selection(&lines, base, export_root)?;
    let listed = supplement.row["frozen"].as_array().is_some_and(|f| {
        f.iter().any(|x| {
            x["base"] == base && x["arm"] == sub_arm && x["line_sha256"] == frozen.sha256.as_str()
        })
    });
    if !listed {
        return Err(format!(
            "the supplementary manifest row does not list this {base} BINN frozen row for {sub_arm}"
        ));
    }
    let proofs: Vec<&LedgerLine> = lines
        .iter()
        .filter(|l| {
            l.row["kind"] == proof_kind(base).as_str()
                && l.row["scorer_dense_readout_sha256"] == scorer_sha256
                && l.row["qd_heads_sha256"] == exe
                && l.row["frozen_line_sha256"] == frozen.sha256.as_str()
                && l.row["all_equal"] == true
        })
        .collect();
    let Some(proof) = proofs.last() else {
        return Err(format!(
            "no {} row names this scorer and this wrapper and reads equal for every selected seed",
            proof_kind(base)
        ));
    };
    if lines.iter().any(|l| {
        l.row["kind"] == LOGITS_KIND
            && l.row["base"] == base
            && l.row["set"] == set
            && l.row["arm"] == sub_arm
    }) {
        return Err(format!(
            "a {LOGITS_KIND} row for {sub_arm} {base} {set} exists: read once"
        ));
    }
    let cache = check_cache(&lines, build_root, base, set)?;
    let out = logits_dir(build_root, base, set, sub_arm);
    if out.exists() {
        return Err(format!(
            "{} exists: one read per sub-arm, base and set",
            out.display()
        ));
    }
    let partial = PathBuf::from(format!("{}.partial", out.display()));
    if partial.exists() {
        return Err(format!(
            "{} exists from an interrupted read; inspect and remove it by hand",
            partial.display()
        ));
    }
    let vec_path = cache.dir.join(qd_span_extract::posting::VEC);
    let mut slots_meta = Vec::new();
    for s in selected.iter().filter(|s| s.enc == enc) {
        if s.export.d != cache.hidden {
            return Err(format!(
                "{}: the read-out's width {} is not the cache's {}",
                s.slot, s.export.d, cache.hidden
            ));
        }
        let cells: Vec<PathBuf> = s.seeds.iter().map(|p| p.cell_dir.clone()).collect();
        let dir = partial.join(&s.slot);
        scorer.score(&cells, &vec_path, &s.export, enc, &dir, &supplement.sha256)?;
        let mut shas = serde_json::Map::new();
        for i in 0..cells.len() {
            let name = format!("cell{i}.logits.f32");
            let p = dir.join(&name);
            let len = std::fs::metadata(&p)
                .map_err(|e| format!("{}: {e}", p.display()))?
                .len();
            if len != (cache.vectors * s.export.k * 4) as u64 {
                return Err(format!("{}: {len} bytes, not rows x k x 4", p.display()));
            }
            shas.insert(name, json!(file_sha256(&p)?));
        }
        shas.insert(
            "score.json".into(),
            json!(file_sha256(&dir.join("score.json"))?),
        );
        slots_meta.push(
            json!({"slot": s.slot, "seeds": s.seeds.iter().map(|p| p.seed).collect::<Vec<_>>(),
            "k": s.export.k, "files": shas}),
        );
    }
    std::fs::rename(&partial, &out).map_err(|e| format!("{}: {e}", out.display()))?;
    let row = json!({"kind": LOGITS_KIND, "arm": sub_arm, "base": base, "set": set,
        "format": LOGITS_FORMAT, "dir": out, "rows": cache.vectors, "slots": slots_meta,
        "features_line_sha256": cache.features_line_sha256, "frozen_line_sha256": frozen.sha256,
        "supplement_line_sha256": supplement.sha256, "proof_line_sha256": proof.sha256,
        "scorer_dense_readout_sha256": scorer_sha256, "binary_sha256": exe,
        "code_commit": code_commit, "label": LABEL,
        "note": "counts and sha256 only; logits mode 0444 under heldout/binn/, never committed, printed or copied off the Mac"});
    let row = append_row(ledger, &row)?;
    Ok(row)
}

fn read_f32s(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

pub fn records_dir(build_root: &Path, base: &str, set: &str, sub_arm: &str) -> PathBuf {
    build_root
        .join("heldout")
        .join("scores")
        .join(format!("{base}-{sub_arm}"))
        .join(set)
}

/// sha256 of a record file's (row, slot) list, as `score::row_index_sha256` computes it.
fn index_sha(records: &[Value]) -> Result<String, String> {
    let mut s = String::new();
    for r in records {
        let row = r["row"].as_u64().ok_or("a record has no row")?;
        let slot = r["slot"].as_str().ok_or("a record has no slot")?;
        s.push_str(&format!("{row}\t{slot}\n"));
    }
    Ok(sha256_hex(s.as_bytes()))
}

/// `qd-heads binn-records`: the join, once per sub-arm, base and set. Returns the ledger row.
#[allow(clippy::too_many_arguments)]
pub fn records_pass(
    ledger: &Path,
    build_root: &Path,
    export_root: &Path,
    base: &str,
    set: &str,
    sub_arm: &str,
    exe: &str,
    code_commit: &str,
) -> Result<Value, String> {
    let set = set_name(set)?;
    let lines = crate::heldout::ledger_lines(ledger)?;
    if lines.iter().any(|l| {
        l.row["kind"] == RECORDS_KIND
            && l.row["base"] == base
            && l.row["set"] == set
            && l.row["arm"] == sub_arm
    }) {
        return Err(format!(
            "a {RECORDS_KIND} row for {sub_arm} {base} {set} exists: joined once"
        ));
    }
    let enc = encoding_of(sub_arm)?;
    let lg: Vec<&LedgerLine> = lines
        .iter()
        .filter(|l| {
            l.row["kind"] == LOGITS_KIND
                && l.row["base"] == base
                && l.row["set"] == set
                && l.row["arm"] == sub_arm
        })
        .collect();
    let [lg] = lg.as_slice() else {
        return Err(format!(
            "{} {LOGITS_KIND} rows for {sub_arm} {base} {set}; exactly one is required",
            lg.len()
        ));
    };
    let (frozen, selected) = frozen_selection(&lines, base, export_root)?;
    if lg.row["frozen_line_sha256"] != frozen.sha256.as_str() {
        return Err("the logits row names another BINN frozen row".into());
    }
    let cache = check_cache(&lines, build_root, base, set)?;
    if lg.row["features_line_sha256"] != cache.features_line_sha256.as_str() {
        return Err("the logits row names another features row".into());
    }
    // line -> feature row (no text, key or label). The row records no sha256 for index.jsonl, so
    // it is bound by its line count against the row's counts.rows, unique lines, features below
    // the cache's distinct texts, and (below) exactly arm c's record lines (Fable, 2026-11-17).
    let index_text = std::fs::read_to_string(cache.dir.join("index.jsonl"))
        .map_err(|e| format!("features index: {e}"))?;
    let index_lines = index_text.lines().count();
    if index_lines != cache.rows {
        return Err(format!(
            "the features index has {index_lines} lines, not the features row's {} rows",
            cache.rows
        ));
    }
    let mut feature_of: HashMap<usize, usize> = HashMap::new();
    for (i, l) in index_text.lines().enumerate() {
        let v: Value = serde_json::from_str(l).map_err(|_| format!("index line {}", i + 1))?;
        let (Some(line), Some(f)) = (v["line"].as_u64(), v["feature"].as_u64()) else {
            return Err(format!("index line {}: no line or feature", i + 1));
        };
        if f as usize >= cache.vectors {
            return Err(format!(
                "index line {}: feature {f} is past the cache",
                i + 1
            ));
        }
        if feature_of.insert(line as usize, f as usize).is_some() {
            return Err(format!("index line {}: eval line {line} repeats", i + 1));
        }
    }
    // Per slot: options, n_options, the seeds' betas and logits.
    let dir = logits_dir(build_root, base, set, sub_arm);
    struct SlotLogits<'a> {
        sel: &'a Selected,
        logits: Vec<Vec<f32>>,
    }
    let mut by_slot: BTreeMap<String, SlotLogits<'_>> = BTreeMap::new();
    for s in selected.iter().filter(|s| s.enc == enc) {
        let meta = lg.row["slots"]
            .as_array()
            .and_then(|a| a.iter().find(|m| m["slot"] == s.slot.as_str()))
            .ok_or_else(|| format!("the logits row has no {} entry", s.slot))?;
        let mut logits = Vec::new();
        for i in 0..s.seeds.len() {
            let name = format!("cell{i}.logits.f32");
            let p = dir.join(&s.slot).join(&name);
            if meta["files"][&name] != file_sha256(&p)?.as_str() {
                return Err(format!("{} differs from its logits row", p.display()));
            }
            let z = read_f32s(&p)?;
            if z.len() != cache.vectors * s.export.k {
                return Err(format!("{}: not rows x k values", p.display()));
            }
            logits.push(z);
        }
        by_slot.insert(s.slot.clone(), SlotLogits { sel: s, logits });
    }
    // Arm c's records at this base and set: row identity, cluster and reference.
    let c: Vec<&LedgerLine> = lines
        .iter()
        .filter(|l| {
            l.row["kind"] == SCORES_KIND
                && l.row["arm"] == "c"
                && l.row["base"] == base
                && l.row["set"] == set
        })
        .collect();
    let [c] = c.as_slice() else {
        return Err(format!(
            "{} arm c {SCORES_KIND} rows for {base} {set}; exactly one is required",
            c.len()
        ));
    };
    let c_path = PathBuf::from(
        c.row["records_path"]
            .as_str()
            .ok_or("arm c's row has no records_path")?,
    );
    let c_body = files::read_bounded(&c_path, MAX_RECORDS_BYTES, "arm c records")?;
    if c.row["records_sha256"] != sha256_hex(&c_body).as_str() {
        return Err("arm c's records differ from their scores row".into());
    }
    let c_text = String::from_utf8(c_body).map_err(|_| "arm c records: not UTF-8".to_owned())?;
    let c_records: Vec<Value> = c_text
        .lines()
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).map_err(|_| format!("arm c record {}: not JSON", i + 1))
        })
        .collect::<Result<_, _>>()?;
    let index_sha256 = index_sha(&c_records)?;
    if c.row["row_index_sha256"] != index_sha256.as_str() {
        return Err("arm c's record rows differ from its row_index_sha256".into());
    }
    let record_lines = c_records
        .iter()
        .map(|r| {
            r["line"]
                .as_u64()
                .map(|l| l as usize)
                .ok_or("a record has no line")
        })
        .collect::<Result<BTreeSet<usize>, _>>()?;
    if record_lines != feature_of.keys().copied().collect::<BTreeSet<usize>>() {
        return Err(
            "the features index does not map exactly the eval lines of arm c's records".into(),
        );
    }
    let mut body = String::new();
    let mut ties = 0usize;
    let mut per_slot: BTreeMap<String, usize> = BTreeMap::new();
    let mut clusters: BTreeSet<String> = BTreeSet::new();
    for r in &c_records {
        let slot = r["slot"].as_str().ok_or("a record has no slot")?;
        let line = r["line"].as_u64().ok_or("a record has no line")? as usize;
        let s = by_slot
            .get(slot)
            .ok_or_else(|| format!("no BINN read-out for slot {slot}"))?;
        let f = *feature_of
            .get(&line)
            .ok_or_else(|| format!("line {line} has no held-out feature"))?;
        let k = s.sel.export.k;
        let mut seeds = Vec::new();
        for (p, z) in s.sel.seeds.iter().zip(&s.logits) {
            let zr: Vec<f64> = z[f * k..(f + 1) * k]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let e = seed_entry(
                p.seed,
                &zr,
                &s.sel.export.options,
                s.sel.export.n_options,
                p.beta,
            );
            if e["tie"] == true {
                ties += 1;
            }
            seeds.push(e);
        }
        let mut m = r
            .as_object()
            .ok_or("a record that is not an object")?
            .clone();
        m.insert("seeds".into(), json!(seeds));
        body.push_str(&Value::Object(m).to_string());
        body.push('\n');
        *per_slot.entry(slot.to_owned()).or_default() += 1;
        if let Some(cl) = r["cluster_id"].as_str() {
            clusters.insert(cl.to_owned());
        }
    }
    let out_dir = records_dir(build_root, base, set, sub_arm);
    let final_path = out_dir.join("records.jsonl");
    let partial = out_dir.join("records.jsonl.partial");
    if final_path.exists() {
        return Err(format!("{} exists: joined once", final_path.display()));
    }
    if partial.exists() {
        std::fs::remove_file(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    }
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    {
        let mut fh = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial)
            .map_err(|e| format!("{}: {e}", partial.display()))?;
        fh.write_all(body.as_bytes())
            .and_then(|()| fh.sync_all())
            .map_err(|e| format!("{}: {e}", partial.display()))?;
    }
    std::fs::set_permissions(&partial, std::fs::Permissions::from_mode(0o400))
        .map_err(|e| format!("{}: {e}", partial.display()))?;
    std::fs::rename(&partial, &final_path).map_err(|e| format!("{}: {e}", final_path.display()))?;
    let row = json!({"kind": RECORDS_KIND, "arm": sub_arm, "base": base, "set": set,
        "format": RECORDS_FORMAT, "records_path": final_path,
        "records_sha256": sha256_hex(body.as_bytes()), "row_index_sha256": index_sha256,
        "eval_lines": c.row["eval_lines"], "records": c_records.len(), "records_by_slot": per_slot,
        "clusters": clusters.len(), "top1_ties": ties,
        "meta": {"arm_c_scores_line_sha256": c.sha256, "logits_line_sha256": lg.sha256,
                 "frozen_line_sha256": frozen.sha256, "features_line_sha256": cache.features_line_sha256},
        "binary_sha256": exe, "code_commit": code_commit, "label": LABEL, "claim": CLAIM,
        "note": "counts only; records mode 0400 under heldout/scores/, never committed, printed or copied off the Mac"});
    let row = append_row(ledger, &row)?;
    Ok(row)
}

/// The amendment's one-way reading of a primary comparison: `above` only when it is evaluated and
/// the BINN side is better beyond the floor; anything else is `not shown`, never worse.
pub fn one_way(c: &Value) -> &'static str {
    if c["status"] == "evaluated" && c["a_better_beyond_floor"] == true {
        "above"
    } else {
        "not shown"
    }
}

/// Seed-mean firing statistics of a selected configuration, from its cells' `cell.json`.
fn firing(s: &Selected) -> Result<Value, String> {
    let mut acc: BTreeMap<&str, f64> = BTreeMap::new();
    for p in &s.seeds {
        let cell: Value = serde_json::from_slice(&files::read_bounded(
            &p.cell_dir.join("cell.json"),
            MAX_SMALL_BYTES,
            "cell.json",
        )?)
        .map_err(|e| format!("{}: {e}", p.cell_dir.display()))?;
        for key in ["mean_firing_rate", "silent_fraction", "saturated_fraction"] {
            let v = cell["spikes"][key]
                .as_f64()
                .ok_or_else(|| format!("{}: no spikes.{key}", p.cell_dir.display()))?;
            *acc.entry(key).or_default() += v;
        }
    }
    let n = s.seeds.len() as f64;
    Ok(json!(
        acc.into_iter()
            .map(|(k, v)| (k, v / n))
            .collect::<BTreeMap<_, _>>()
    ))
}

/// `qd-heads binn-report`: the registered comparisons on both test cells, from the J4 world and
/// the BINN records. Returns the ledger row (appended).
pub fn report_row(
    ledger: &Path,
    build_root: &Path,
    export_root: &Path,
    exe: &str,
    code_commit: &str,
) -> Result<Value, String> {
    use crate::decisions::{Engine, Metric, Restrict, SETS, Side, compare, load, test_cells};
    let lines = crate::heldout::ledger_lines(ledger)?;
    if lines.iter().any(|l| l.row["kind"] == REPORT_KIND) {
        return Err(format!("a {REPORT_KIND} row exists: it is written once"));
    }
    let mut w = load(ledger, build_root)?;
    let mut prov = serde_json::Map::new();
    let mut fire = Vec::new();
    for base in crate::heldout::BASES {
        let (frozen, selected) = frozen_selection(&lines, base, export_root)?;
        prov.insert(format!("binn_frozen/{base}"), json!(frozen.sha256));
        for enc in Encoding::ALL {
            let label = format!("{base}/{}", enc.sub_arm());
            let mut per = BTreeMap::new();
            for spec in &w.specs {
                let s = selected
                    .iter()
                    .find(|s| s.enc == enc && s.slot == spec.slot)
                    .ok_or_else(|| format!("no BINN {label} {} selection", spec.slot))?;
                let rep = crate::decisions::report_json(&s.report_path, &json!(s.report_sha256))?;
                let seeds: Vec<&Value> = s
                    .seeds
                    .iter()
                    .map(|sd| {
                        rep["per_seed"]
                            .as_array()
                            .and_then(|p| p.iter().find(|p| p["seed"] == sd.seed))
                            .map(|p| &p["thresholds"])
                            .ok_or_else(|| "a BINN seed has no thresholds".to_owned())
                    })
                    .collect::<Result<_, _>>()?;
                per.insert(
                    spec.slot.clone(),
                    crate::decisions::slot_thresholds(&seeds, spec)?,
                );
                fire.push(
                    json!({"arm": enc.sub_arm(), "base": base, "slot": spec.slot,
                    "firing": firing(s)?}),
                );
            }
            w.thresholds.insert(label.clone(), per);
            for set in SETS {
                let m: Vec<&LedgerLine> = lines
                    .iter()
                    .filter(|l| {
                        l.row["kind"] == RECORDS_KIND
                            && l.row["arm"] == enc.sub_arm()
                            && l.row["base"] == base
                            && l.row["set"] == set
                    })
                    .collect();
                let [l] = m.as_slice() else {
                    return Err(format!(
                        "{} {RECORDS_KIND} rows for {label} {set}; exactly one is required",
                        m.len()
                    ));
                };
                let path = PathBuf::from(l.row["records_path"].as_str().ok_or("no records_path")?);
                let body = files::read_bounded(&path, MAX_RECORDS_BYTES, "BINN records")?;
                if l.row["records_sha256"] != sha256_hex(&body).as_str() {
                    return Err(format!("{} differs from its row", path.display()));
                }
                let text =
                    String::from_utf8(body).map_err(|_| "BINN records: not UTF-8".to_owned())?;
                let (rows, seeds) = crate::metrics::parse_arm(&text, &label)?;
                let sd = w
                    .sets
                    .get_mut(set)
                    .ok_or_else(|| format!("no J4 records for {set}"))?;
                if rows != sd.rows {
                    return Err(format!(
                        "{label} {set}: its record rows differ from the comparators'"
                    ));
                }
                sd.arms.insert(label.clone(), seeds);
                prov.insert(format!("{label}/{set}"), json!(l.sha256));
            }
        }
    }
    let specs = w.specs.clone();
    let mut e = Engine::new(&w)?;
    let mut primary = Vec::new();
    let mut control = Vec::new();
    for base in crate::heldout::BASES {
        let lat = Side::Arm(format!("{base}/binn_latency"));
        let con = Side::Arm(format!("{base}/binn_constant"));
        let mut against = vec![Side::Arm(format!("{base}/c"))];
        if base == "2b" {
            against.push(Side::Arm("2b/d".into()));
        }
        for spec in &specs {
            for (cell, set) in test_cells() {
                for metric in [Metric::MacroF1, Metric::EceCal] {
                    for b in &against {
                        let c = compare(&mut e, &lat, b, spec, cell, Restrict::All, false, metric)?;
                        primary.push(json!({"base": base, "slot": spec.slot, "set": set,
                            "reading": one_way(&c), "comparison": c}));
                    }
                    let c = compare(&mut e, &lat, &con, spec, cell, Restrict::All, false, metric)?;
                    control.push(
                        json!({"base": base, "slot": spec.slot, "set": set, "comparison": c}),
                    );
                }
            }
        }
    }
    let row = json!({"kind": REPORT_KIND, "label": LABEL, "claim": CLAIM, "exception": EXCEPTION,
        "primary": primary, "control": control, "firing": fire,
        "one_way": "above beyond the registered floor stands; within or below reads \"not shown\", never worse (amendment_2026_11_16_j4_binn_arm.instrument.one_way)",
        "secondary": "report-only; read by no J4 decision", "provenance": prov,
        "j4_provenance": w.provenance, "binary_sha256": exe, "code_commit": code_commit,
        "note": "seed-mean macro-F1 and ECE per slot and cell with intervals; no per-class number"});
    let row = append_row(ledger, &row)?;
    Ok(row)
}
