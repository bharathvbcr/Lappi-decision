//! The J4 BINN read-out arm, Lappi side (`amendment_2026_11_16_j4_binn_arm`): run BINN's
//! `dense-readout cell` over the registered grid in order, read every cell back and recompute its
//! val macro-F1 from its logits (refusing a mismatch), select, order the hidden-only edge
//! extensions, calibrate the selected seeds by the heads' own procedure, and write the BINN
//! rows: fits, extensions, selection, reproducibility, frozen and the supplementary manifest.
//!
//! The arm is secondary and report-only: nothing here is read by the decisions row. Every row
//! carries [`LABEL`] and [`CLAIM`]. BINN's binary is reached through [`CellRunner`], so the logic
//! is tested without BINN.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_prep::sha256::sha256_hex;
use qd_train::posting_head::metrics::{argmax, macro_f1};
use serde_json::{Value, json};

use crate::heldout::{LedgerLine, MANIFEST_KIND, exactly_one};
use crate::run::{SEEDS, calibrate};

pub const EXCEPTION: &str = "EXC-2026-11-15-J4-DENSE-READOUT";
pub const LABEL: &str = "BINN SHD instrument UNCALIBRATED; run under the owner's exception \
                         EXC-2026-11-15-J4-DENSE-READOUT";
pub const CLAIM: &str = "BINN attention readout trained by backprop on frozen Qwen features";
pub const CELL_SCHEMA: &str = "binn-dense-cell.v1";
pub const EXPORT_FORMAT: &str = "qd-j4-binn-export.v1";
pub const EPOCHS: u64 = 150;
pub const T_STEPS: u64 = 16;
pub const SLOTS: [&str; 4] = ["role_fit", "sponsorship", "work_mode", "seniority"];
pub const HIDDEN: [usize; 2] = [64, 128];
pub const HIDDEN_BELOW: [usize; 2] = [32, 16];
pub const HIDDEN_ABOVE: [usize; 2] = [256, 512];
pub const SUPPLEMENT_KIND: &str = "job-model-j4-freeze-manifest-supplement";
/// The configuration the reproducibility rerun repeats (the amendment's `reproducibility`).
pub const REPRO_BASE: &str = "2b";
pub const REPRO_SLOT: &str = "role_fit";

pub fn fits_kind(base: &str) -> String {
    format!("job-model-j4-binn-fits-{base}")
}
pub fn extension_kind(base: &str) -> String {
    format!("job-model-j4-binn-extension-{base}")
}
pub fn selection_kind(base: &str) -> String {
    format!("job-model-j4-binn-selection-{base}")
}
pub fn repro_kind(base: &str) -> String {
    format!("job-model-j4-binn-repro-{base}")
}
pub fn frozen_kind(base: &str) -> String {
    format!("job-model-j4-binn-frozen-{base}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Latency,
    Constant,
}

impl Encoding {
    pub const ALL: [Encoding; 2] = [Encoding::Latency, Encoding::Constant];
    pub fn name(self) -> &'static str {
        match self {
            Encoding::Latency => "latency",
            Encoding::Constant => "constant",
        }
    }
    pub fn sub_arm(self) -> &'static str {
        match self {
            Encoding::Latency => "binn_latency",
            Encoding::Constant => "binn_constant",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinnWeighting {
    None,
    InverseFrequency,
}

impl BinnWeighting {
    pub fn name(self) -> &'static str {
        match self {
            BinnWeighting::None => "none",
            BinnWeighting::InverseFrequency => "inverse_frequency",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinnConfig {
    pub hidden: usize,
    pub weighting: BinnWeighting,
}

impl BinnConfig {
    pub fn label(&self) -> String {
        format!("h{}-{}", self.hidden, self.weighting.name())
    }
    pub fn json(&self) -> Value {
        json!({"hidden": self.hidden, "weighting": self.weighting.name()})
    }
}

/// The registered grid, in run order: hidden {64, 128} x weighting {none, inverse_frequency}.
pub fn binn_grid() -> Vec<BinnConfig> {
    let mut g = Vec::new();
    for hidden in HIDDEN {
        for weighting in [BinnWeighting::None, BinnWeighting::InverseFrequency] {
            g.push(BinnConfig { hidden, weighting });
        }
    }
    g
}

/// One slot's export, its file hashes verified against its own meta.
#[derive(Debug)]
pub struct ExportMeta {
    pub dir: PathBuf,
    pub slot: String,
    pub d: usize,
    pub k: usize,
    pub n_train: usize,
    pub n_val: usize,
    pub n_options: usize,
    pub options: Vec<usize>,
    pub val_refs: Vec<usize>,
    pub meta_sha256: String,
    pub files: Value,
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn usize_of(v: &Value, what: &str) -> Result<usize, String> {
    v.as_u64()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| format!("{what} is not a count"))
}

/// Read an arm c export (`binn-export --arm c`): format, every file's sha256, and val present.
pub fn read_export(dir: &Path) -> Result<ExportMeta, String> {
    let meta_bytes = read(&dir.join("meta.json"))?;
    let meta: Value = serde_json::from_slice(&meta_bytes).map_err(|e| format!("meta.json: {e}"))?;
    if meta["format"] != EXPORT_FORMAT || meta["arm"] != "c" {
        return Err(format!(
            "{}: not an arm c {EXPORT_FORMAT} export",
            dir.display()
        ));
    }
    let files = meta["files"].as_object().ok_or("meta.json has no files")?;
    for (name, want) in files {
        if sha256_hex(&read(&dir.join(name))?) != want.as_str().unwrap_or("") {
            return Err(format!(
                "{}: {name} differs from its meta sha256",
                dir.display()
            ));
        }
    }
    for name in [
        "val.f32",
        "val.raw.f32",
        "val.refs.u32",
        "mean.f64",
        "std.f64",
    ] {
        if !files.contains_key(name) {
            return Err(format!("{}: the export has no {name}", dir.display()));
        }
    }
    let refs: Vec<usize> = read(&dir.join("val.refs.u32"))?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c) as usize)
        .collect();
    let options: Vec<usize> = meta["options"]
        .as_array()
        .ok_or("meta.json has no options")?
        .iter()
        .map(|o| usize_of(o, "an option"))
        .collect::<Result<_, _>>()?;
    let ex = ExportMeta {
        dir: dir.to_owned(),
        slot: meta["slot"]
            .as_str()
            .ok_or("meta.json has no slot")?
            .to_owned(),
        d: usize_of(&meta["d"], "d")?,
        k: usize_of(&meta["k"], "k")?,
        n_train: usize_of(&meta["n_train"], "n_train")?,
        n_val: usize_of(&meta["n_val"], "n_val")?,
        n_options: usize_of(&meta["n_options"], "n_options")?,
        options,
        val_refs: refs,
        meta_sha256: sha256_hex(&meta_bytes),
        files: meta["files"].clone(),
    };
    if ex.n_val == 0 || ex.val_refs.len() != ex.n_val || ex.options.len() != ex.k {
        return Err(format!(
            "{}: val rows or options disagree with meta",
            dir.display()
        ));
    }
    Ok(ex)
}

/// How a cell is produced. The binary runner spawns BINN's kept `dense-readout`.
pub trait CellRunner {
    fn run(
        &self,
        ex: &ExportMeta,
        enc: Encoding,
        c: BinnConfig,
        seed: u64,
        out: &Path,
    ) -> Result<(), String>;
}

pub struct BinaryRunner {
    pub exe: PathBuf,
}

impl CellRunner for BinaryRunner {
    fn run(
        &self,
        ex: &ExportMeta,
        enc: Encoding,
        c: BinnConfig,
        seed: u64,
        out: &Path,
    ) -> Result<(), String> {
        let options: Vec<String> = ex.options.iter().map(usize::to_string).collect();
        let output = std::process::Command::new(&self.exe)
            .arg("cell")
            .args(["--exception", EXCEPTION])
            .arg("--export")
            .arg(&ex.dir)
            .args(["--n-train", &ex.n_train.to_string()])
            .args(["--n-val", &ex.n_val.to_string()])
            .args(["--d", &ex.d.to_string()])
            .args(["--k", &ex.k.to_string()])
            .args(["--options", &options.join(",")])
            .args(["--n-options", &ex.n_options.to_string()])
            .args(["--encoding", enc.name()])
            .args(["--t-steps", &T_STEPS.to_string()])
            .args(["--hidden", &c.hidden.to_string()])
            .args(["--weighting", c.weighting.name()])
            .args(["--seed", &seed.to_string()])
            .args(["--epochs", &EPOCHS.to_string()])
            .arg("--out")
            .arg(out)
            .output()
            .map_err(|e| format!("{}: {e}", self.exe.display()))?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            let tail: String = err
                .chars()
                .rev()
                .take(400)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            return Err(format!("dense-readout cell {}: {tail}", out.display()));
        }
        Ok(())
    }
}

/// One cell, read back and checked.
pub struct Cell {
    pub seed: u64,
    pub dir: PathBuf,
    pub diverged: bool,
    pub val_macro_f1: f64,
    pub kept_epoch: Option<u64>,
    pub kept_epoch_is_last: bool,
    pub logits: Vec<Vec<f64>>,
    pub cell_sha256: String,
    pub readout_sha256: Option<String>,
    pub logits_sha256: Option<String>,
}

/// Read a cell, hold it to the configuration and export it claims, and recompute its val
/// macro-F1 from `val_logits.f32` with the heads' formula; any mismatch refuses.
pub fn read_cell(
    dir: &Path,
    ex: &ExportMeta,
    enc: Encoding,
    c: BinnConfig,
    seed: u64,
) -> Result<Cell, String> {
    let cell_bytes = read(&dir.join("cell.json"))?;
    let cell: Value = serde_json::from_slice(&cell_bytes)
        .map_err(|e| format!("{}/cell.json: {e}", dir.display()))?;
    let want = [
        ("schema", json!(CELL_SCHEMA)),
        ("exception", json!(EXCEPTION)),
        ("label", json!(LABEL)),
        ("encoding", json!(enc.name())),
        ("hidden", json!(c.hidden)),
        ("weighting", json!(c.weighting.name())),
        ("seed", json!(seed)),
        ("epochs", json!(EPOCHS)),
        ("t_steps", json!(T_STEPS)),
        ("n_train", json!(ex.n_train)),
        ("n_val", json!(ex.n_val)),
        ("d", json!(ex.d)),
        ("k", json!(ex.k)),
        ("n_options", json!(ex.n_options)),
        ("options", json!(ex.options)),
    ];
    for (field, value) in want {
        if cell[field] != value {
            return Err(format!(
                "{}: cell.json {field} is {}, expected {value}",
                dir.display(),
                cell[field]
            ));
        }
    }
    let cell_sha256 = sha256_hex(&cell_bytes);
    if cell["diverged"] == true {
        return Ok(Cell {
            seed,
            dir: dir.to_owned(),
            diverged: true,
            val_macro_f1: f64::NAN,
            kept_epoch: None,
            kept_epoch_is_last: false,
            logits: Vec::new(),
            cell_sha256,
            readout_sha256: None,
            logits_sha256: None,
        });
    }
    let bytes = read(&dir.join("val_logits.f32"))?;
    if bytes.len() != ex.n_val * ex.k * 4 {
        return Err(format!(
            "{}: val_logits.f32 has the wrong size",
            dir.display()
        ));
    }
    let logits: Vec<Vec<f64>> = bytes
        .chunks_exact(ex.k * 4)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect()
        })
        .collect();
    let preds: Vec<usize> = logits.iter().map(|z| ex.options[argmax(z)]).collect();
    let ours = macro_f1(&preds, &ex.val_refs, ex.n_options).value;
    let theirs = cell["val_macro_f1"].as_f64().unwrap_or(f64::NAN);
    if !(ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan())) {
        return Err(format!(
            "{}: val macro-F1 recomputed from val_logits.f32 ({ours}) differs from cell.json ({theirs})",
            dir.display()
        ));
    }
    for name in ["mean.f64", "std.f64"] {
        if sha256_hex(&read(&dir.join(name))?) != ex.files[name].as_str().unwrap_or("") {
            return Err(format!("{}: {name} is not the export's", dir.display()));
        }
    }
    Ok(Cell {
        seed,
        dir: dir.to_owned(),
        diverged: false,
        val_macro_f1: ours,
        kept_epoch: cell["kept_epoch"].as_u64(),
        kept_epoch_is_last: cell["kept_epoch_is_last"] == true,
        logits,
        cell_sha256,
        readout_sha256: Some(sha256_hex(&read(&dir.join("readout.shdwgt"))?)),
        logits_sha256: Some(sha256_hex(&bytes)),
    })
}

pub struct BinnFitted {
    pub config: BinnConfig,
    pub cells: Vec<Cell>,
    /// Mean val macro-F1 over the seeds; `None` when any seed diverged.
    pub score: Option<f64>,
}

impl BinnFitted {
    fn json(&self) -> Value {
        json!({"config": self.config.json(), "val_macro_f1_mean": self.score,
            "diverged": self.score.is_none(),
            "seeds": self.cells.iter().map(|c| json!({"seed": c.seed, "diverged": c.diverged,
                "val_macro_f1": if c.diverged { Value::Null } else { json!(c.val_macro_f1) },
                "kept_epoch": c.kept_epoch, "kept_epoch_is_last": c.kept_epoch_is_last,
                "cell_sha256": c.cell_sha256})).collect::<Vec<_>>()})
    }
}

/// Highest mean val macro-F1; ties to the smaller hidden, then to no class weights.
pub fn binn_select(fits: &[BinnFitted]) -> Result<usize, String> {
    let key = |f: &BinnFitted| -> (f64, i64, u8) {
        (
            f.score.unwrap_or(f64::NEG_INFINITY),
            -(f.config.hidden as i64),
            u8::from(f.config.weighting == BinnWeighting::None),
        )
    };
    let mut best: Option<usize> = None;
    for (i, f) in fits.iter().enumerate() {
        if f.score.is_none() {
            continue;
        }
        best = match best {
            None => Some(i),
            Some(b) => match key(f).partial_cmp(&key(&fits[b])) {
                Some(std::cmp::Ordering::Greater) => Some(i),
                Some(std::cmp::Ordering::Less) => Some(b),
                _ => {
                    return Err(format!(
                        "{} and {} tie on every registered key",
                        fits[b].config.label(),
                        f.config.label()
                    ));
                }
            },
        };
    }
    best.ok_or_else(|| "no configuration was selectable (every one diverged)".into())
}

/// The hidden edges `best` sits on among the widths tried: `hidden_above`, `hidden_below`.
pub fn binn_edges(best: &BinnConfig, tried: &[BinnConfig]) -> Vec<&'static str> {
    let mut out = Vec::new();
    if tried.iter().all(|c| c.hidden <= best.hidden) {
        out.push("hidden_above");
    }
    if tried.iter().all(|c| c.hidden >= best.hidden) {
        out.push("hidden_below");
    }
    out
}

/// The next extension step, if one is owed: hidden only, the weighting at `best`'s, at most two
/// steps per direction. A second step is owed only when the first extension became the best,
/// since only then is the best again at that edge.
pub fn binn_next_extension(
    best: &BinnConfig,
    tried: &[BinnConfig],
    steps: &BTreeMap<String, usize>,
) -> Option<(String, BinnConfig)> {
    for axis in binn_edges(best, tried) {
        let n = *steps.get(axis).unwrap_or(&0);
        if n >= 2 {
            continue;
        }
        let hidden = if axis == "hidden_above" {
            HIDDEN_ABOVE[n]
        } else {
            HIDDEN_BELOW[n]
        };
        let c = BinnConfig { hidden, ..*best };
        if tried.contains(&c) {
            continue;
        }
        return Some((axis.to_owned(), c));
    }
    None
}

pub struct BinnCtx<'a> {
    pub base: &'a str,
    pub out_root: &'a Path,
    pub code_commit: String,
    pub trainer_sha256: String,
    pub dense_readout_sha256: String,
    pub runner: &'a dyn CellRunner,
}

fn cell_dir(ctx: &BinnCtx<'_>, enc: Encoding, slot: &str, c: BinnConfig, seed: u64) -> PathBuf {
    ctx.out_root
        .join(ctx.base)
        .join(enc.sub_arm())
        .join(slot)
        .join(format!("{}-s{seed}", c.label()))
}

fn fit(
    ctx: &BinnCtx<'_>,
    ex: &ExportMeta,
    enc: Encoding,
    c: BinnConfig,
) -> Result<BinnFitted, String> {
    let mut cells = Vec::new();
    for seed in SEEDS {
        let dir = cell_dir(ctx, enc, &ex.slot, c, seed);
        // A complete cell is written once by BINN and is deterministic; one already present
        // from an interrupted run is read, not re-run.
        if !dir.join("cell.json").exists() {
            ctx.runner.run(ex, enc, c, seed, &dir)?;
        }
        cells.push(read_cell(&dir, ex, enc, c, seed)?);
    }
    let score = if cells.iter().any(|c| c.diverged) {
        None
    } else {
        Some(cells.iter().map(|c| c.val_macro_f1).sum::<f64>() / cells.len() as f64)
    };
    Ok(BinnFitted {
        config: c,
        cells,
        score,
    })
}

fn common(ctx: &BinnCtx<'_>, enc: Encoding, ex: &ExportMeta) -> Value {
    json!({"arm": enc.sub_arm(), "base": ctx.base, "slot": ex.slot, "label": LABEL,
        "claim": CLAIM, "exception": EXCEPTION, "code_commit": ctx.code_commit,
        "trainer_sha256": ctx.trainer_sha256, "dense_readout_sha256": ctx.dense_readout_sha256,
        "export_meta_sha256": ex.meta_sha256, "rows_train": ex.n_train, "val_rows": ex.n_val,
        "secondary": "report-only; read by no J4 decision (amendment_2026_11_16_j4_binn_arm)"})
}

/// One sub-arm and slot at one base: the grid, the extensions it orders, the selection and the
/// selected seeds' calibration. Returns the rows in order; per-class numbers go to a 0444 report
/// under `out_root` that the selection row cites by sha256.
pub fn run_binn_slot(
    ctx: &BinnCtx<'_>,
    enc: Encoding,
    ex: &ExportMeta,
) -> Result<Vec<Value>, String> {
    let report_path = ctx
        .out_root
        .join(ctx.base)
        .join(enc.sub_arm())
        .join(&ex.slot)
        .join("report.json");
    if report_path.exists() {
        return Err(format!(
            "{} exists: a slot is selected once",
            report_path.display()
        ));
    }
    let mut fits = Vec::new();
    for c in binn_grid() {
        fits.push(fit(ctx, ex, enc, c)?);
    }
    let base_row = common(ctx, enc, ex);
    let mut rows = Vec::new();
    let mut steps: BTreeMap<String, usize> = BTreeMap::new();
    loop {
        let best = fits[binn_select(&fits)?].config;
        let tried: Vec<BinnConfig> = fits.iter().map(|f| f.config).collect();
        let Some((axis, c)) = binn_next_extension(&best, &tried, &steps) else {
            break;
        };
        *steps.entry(axis.clone()).or_insert(0) += 1;
        let f = fit(ctx, ex, enc, c)?;
        let mut row = base_row.clone();
        row["kind"] = json!(extension_kind(ctx.base));
        row["axis"] = json!(axis);
        row["step"] = json!(steps[&axis]);
        row["from"] = best.json();
        row["fit"] = f.json();
        rows.push(row);
        fits.push(f);
    }
    let chosen = binn_select(&fits)?;
    let best = &fits[chosen];
    let tried: Vec<BinnConfig> = fits.iter().map(|f| f.config).collect();
    let edge_best = binn_edges(&best.config, &tried);
    let mut per_seed = Vec::new();
    let mut per_class = Vec::new();
    for cell in &best.cells {
        let cal = calibrate(&cell.logits, &ex.options, &ex.val_refs, ex.n_options)?;
        per_class.push(
            json!({"seed": cell.seed, "per_option_f1": cal.per_option_f1,
            "thresholds": cal.classes}),
        );
        per_seed.push(json!({"seed": cell.seed, "cell_dir": cell.dir,
            "cell_sha256": cell.cell_sha256, "readout_sha256": cell.readout_sha256,
            "val_logits_sha256": cell.logits_sha256, "kept_epoch": cell.kept_epoch,
            "kept_epoch_is_last": cell.kept_epoch_is_last, "temperature": cal.temperature.t,
            "beta": cal.temperature.beta, "temperature_at_bound": cal.temperature.at_bound,
            "temperature_rows": cal.temperature.rows,
            "temperature_excluded": cal.temperature.excluded}));
    }
    let report = json!({"format": "qd-j4-binn-report.v1", "arm": enc.sub_arm(),
        "base": ctx.base, "slot": ex.slot, "selected": best.config.json(),
        "outputs": ex.options, "per_seed": per_class, "label": LABEL,
        "note": "aggregates only: no per-row prediction, label or row id; classes by option index in fixture order"});
    if let Some(parent) = report_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let report_text = format!("{report}\n");
    std::fs::write(&report_path, &report_text).map_err(|e| e.to_string())?;
    std::fs::set_permissions(&report_path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| e.to_string())?;
    let mut fits_row = base_row.clone();
    fits_row["kind"] = json!(fits_kind(ctx.base));
    fits_row["fits"] = json!(
        fits.iter()
            .take(binn_grid().len())
            .map(BinnFitted::json)
            .collect::<Vec<_>>()
    );
    let mut sel = base_row;
    sel["kind"] = json!(selection_kind(ctx.base));
    sel["selected"] = best.config.json();
    sel["val_macro_f1_mean"] = json!(best.score);
    sel["edge_best"] = json!(edge_best);
    sel["per_seed"] = json!(per_seed);
    sel["report_path"] = json!(report_path);
    sel["report_sha256"] = json!(sha256_hex(report_text.as_bytes()));
    let mut out = vec![fits_row];
    out.extend(rows);
    out.push(sel);
    Ok(out)
}

/// The reproducibility rerun: the registered configuration run a second time into its own
/// directory and compared byte for byte with the grid's cell.
pub fn binn_repro(ctx: &BinnCtx<'_>, ex: &ExportMeta) -> Result<Value, String> {
    let c = BinnConfig {
        hidden: 128,
        weighting: BinnWeighting::None,
    };
    let enc = Encoding::Latency;
    let first = cell_dir(ctx, enc, &ex.slot, c, 0);
    if !first.join("cell.json").exists() {
        return Err(format!(
            "{} is not there yet: run the grid first",
            first.display()
        ));
    }
    let again = ctx
        .out_root
        .join(ctx.base)
        .join("repro")
        .join(&ex.slot)
        .join(format!("{}-s0", c.label()));
    if again.exists() {
        return Err(format!(
            "{} exists: the rerun is made once",
            again.display()
        ));
    }
    ctx.runner.run(ex, enc, c, 0, &again)?;
    let a = read_cell(&first, ex, enc, c, 0)?;
    let b = read_cell(&again, ex, enc, c, 0)?;
    let same = |name: &str| -> Result<bool, String> {
        Ok(read(&first.join(name))? == read(&again.join(name))?)
    };
    let mut row = common(ctx, enc, ex);
    row["kind"] = json!(repro_kind(ctx.base));
    row["config"] = c.json();
    row["seed"] = json!(0);
    row["val_logits_equal"] = json!(same("val_logits.f32")?);
    row["readout_equal"] = json!(same("readout.shdwgt")?);
    row["val_macro_f1_equal"] = json!(a.val_macro_f1.to_bits() == b.val_macro_f1.to_bits());
    row["dirs"] = json!([first, again]);
    Ok(row)
}

/// `job-model-j4-binn-frozen-<base>`, once: every sub-arm and slot's selection row by line sha256,
/// with its selected configuration and per-seed temperatures; at 2B the reproducibility row too.
pub fn binn_frozen_row(
    lines: &[LedgerLine],
    base: &str,
    dense_readout_sha256: &str,
    binn_commit: &str,
) -> Result<Value, String> {
    let kind = frozen_kind(base);
    if lines.iter().any(|l| l.row["kind"] == kind.as_str()) {
        return Err(format!("a {kind} row exists: it is written once"));
    }
    let mut entries = Vec::new();
    for enc in Encoding::ALL {
        for slot in SLOTS {
            let m: Vec<&LedgerLine> = lines
                .iter()
                .filter(|l| {
                    l.row["kind"] == selection_kind(base).as_str()
                        && l.row["arm"] == enc.sub_arm()
                        && l.row["slot"] == slot
                })
                .collect();
            let [l] = m.as_slice() else {
                return Err(format!(
                    "{} {} selection rows for {} {slot}; exactly one is required",
                    m.len(),
                    selection_kind(base),
                    enc.sub_arm()
                ));
            };
            if l.row["dense_readout_sha256"] != dense_readout_sha256 {
                return Err(format!(
                    "the {} {slot} selection row names another dense-readout binary",
                    enc.sub_arm()
                ));
            }
            entries.push(json!({"arm": enc.sub_arm(), "slot": slot,
                "selection_line_sha256": l.sha256, "selected": l.row["selected"],
                "per_seed": l.row["per_seed"], "edge_best": l.row["edge_best"],
                "report_sha256": l.row["report_sha256"]}));
        }
    }
    let mut row = json!({"kind": kind, "base": base, "entries": entries,
        "dense_readout_sha256": dense_readout_sha256, "binn_commit": binn_commit,
        "label": LABEL, "claim": CLAIM, "exception": EXCEPTION,
        "after_step_8": lines.iter().any(|l| l.row["kind"] == crate::decisions::DECISIONS_KIND)});
    if base == REPRO_BASE {
        let r = exactly_one(lines, &repro_kind(base))?;
        row["repro_line_sha256"] = json!(r.sha256);
        row["repro_equal"] =
            json!(r.row["val_logits_equal"] == true && r.row["readout_equal"] == true);
    }
    if row["after_step_8"] == true {
        row["note"] = json!(
            "frozen after J4 test metrics were read; configuration fixed by the amendment and val only"
        );
    }
    Ok(row)
}

/// The supplementary manifest row, once, after both bases' BINN frozen rows: it admits
/// binn_latency and binn_constant, and nothing else, to the BINN held-out reads. J4's own
/// manifest is held, not rewritten.
pub fn binn_supplement_row(lines: &[LedgerLine]) -> Result<Value, String> {
    if lines.iter().any(|l| l.row["kind"] == SUPPLEMENT_KIND) {
        return Err(format!(
            "a {SUPPLEMENT_KIND} row exists: it is written once"
        ));
    }
    let manifest = exactly_one(lines, MANIFEST_KIND)?;
    let mut frozen = Vec::new();
    for base in crate::heldout::BASES {
        let l = exactly_one(lines, &frozen_kind(base))?;
        for enc in Encoding::ALL {
            frozen.push(
                json!({"kind": frozen_kind(base), "arm": enc.sub_arm(), "base": base,
                "line_sha256": l.sha256}),
            );
        }
    }
    Ok(
        json!({"kind": SUPPLEMENT_KIND, "manifest_line_sha256": manifest.sha256,
        "frozen": frozen, "admits": ["binn_latency", "binn_constant"], "label": LABEL,
        "note": "extends amendment_2026_11_15_j4_step_11.freeze.manifest for the BINN sub-arms only; read by no J4 decision"}),
    )
}
