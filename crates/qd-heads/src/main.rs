//! `qd-heads fit --base 0.8b --arm c --build-root … --ledger … --prereg … --out …`
//!
//! Flags are the registered six only: no per-cache path, tolerance, cap, history, batch or seed
//! flag. Stdout names finished slots and the ledger row kinds written; no head number is printed
//! (numbers live in ledger rows with their caveats).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "qd-heads", about = "J4 head trainer")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Export the quick scipy cross-check (arm c, role_fit, L2 1e-2, no class weights, train plus
    /// floor; never val) through the same gate. Prints the export directory only.
    CrosscheckExport {
        #[arg(long)]
        base: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Export standardised feature matrices for the BINN readout arm through the same gate, every
    /// slot: `--arm c_synth` (floor only, no val; development) or `--arm c` (train and val; refused
    /// until amendment_2026_11_16_j4_binn_arm is in the pre-registration). Never a held-out row.
    /// Prints the export directories only.
    BinnExport {
        #[arg(long)]
        base: String,
        #[arg(long)]
        arm: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// BINN arm: every sub-arm and slot at one base through BINN's kept dense-readout, the grid,
    /// the edge extensions it orders and the selection; appends the BINN rows. Refused until
    /// amendment_2026_11_16_j4_binn_arm is in the pre-registration and names this dense-readout.
    BinnFit {
        #[arg(long)]
        base: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        export_root: PathBuf,
        #[arg(long)]
        out_root: PathBuf,
        #[arg(long)]
        dense_readout: PathBuf,
    },
    /// BINN arm: the registered reproducibility rerun (2B, role_fit), once, and its row.
    BinnRepro {
        #[arg(long)]
        base: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        export_root: PathBuf,
        #[arg(long)]
        out_root: PathBuf,
        #[arg(long)]
        dense_readout: PathBuf,
    },
    /// BINN arm: one base's frozen row, once, from its selection rows.
    BinnFreeze {
        #[arg(long)]
        base: String,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        dense_readout: PathBuf,
        /// The BINN commit the kept dense-readout was built from, recorded as given.
        #[arg(long)]
        binn_commit: String,
    },
    /// BINN arm: the supplementary manifest row, once, after both bases' BINN frozen rows.
    BinnSupplement {
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
    /// BINN arm: the scorer proof row at one base (amendment_2026_11_16_j4_binn_arm_scorer):
    /// every selected seed's read-out, given its raw val rows, must reproduce its val logits.
    /// Reads no held-out row. Prints the outcome only.
    BinnProve {
        #[arg(long)]
        base: String,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        export_root: PathBuf,
        /// The scorer build of BINN's dense-readout (with `prove` and `score`).
        #[arg(long)]
        dense_readout: PathBuf,
        /// The BINN commit that scorer build was made from, recorded as given.
        #[arg(long)]
        binn_commit: String,
    },
    /// BINN arm: one sub-arm's held-out logits at one base and test set, once; the only
    /// permitted entry to a BINN held-out read. Prints counts only.
    BinnScore {
        #[arg(long)]
        base: String,
        #[arg(long)]
        set: String,
        #[arg(long)]
        sub_arm: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        export_root: PathBuf,
        #[arg(long)]
        dense_readout: PathBuf,
    },
    /// BINN arm: join one sub-arm's held-out logits to arm c's records, once. Prints counts only.
    BinnRecords {
        #[arg(long)]
        base: String,
        #[arg(long)]
        set: String,
        #[arg(long)]
        sub_arm: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        export_root: PathBuf,
    },
    /// BINN arm: the report row, once. Prints each primary comparison's reading (above or not
    /// shown) only.
    BinnReport {
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        export_root: PathBuf,
    },
    /// The job-model-lora-quick2 arm's Mac-side scorer wrapper: val rows, selection and freeze,
    /// the supplement row, the held-out door, the join and the report (the forward is
    /// tools/job_lora_score.py).
    #[cfg(target_os = "macos")]
    Quick2 {
        #[command(subcommand)]
        cmd: qd_heads::quick2_score::Cmd,
    },
    /// Offline aggregate d1-ultra comparator reporter: reads existing local mode-0400 comparator
    /// records via parse_comparators and appends aggregate macro-F1 and ECE rows to a new
    /// chain-verified ledger with zero paid API calls.
    #[cfg(target_os = "macos")]
    D1ComparatorReport {
        #[arg(long)]
        test_time_comparators: Option<PathBuf>,
        #[arg(long)]
        test_employer_comparators: Option<PathBuf>,
        #[arg(long)]
        ledger: PathBuf,
    },
    /// Run the gate only (layouts, reports, ledgers, pre-registration): no vector, row or label
    /// is read and no number is printed. Prints the admitted roles and binaries, or the refusal.
    Check {
        #[arg(long)]
        base: String,
        #[arg(long)]
        arm: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
    /// Fit one arm's heads at one base, every slot, the full registered grid.
    Fit {
        #[arg(long)]
        base: String,
        #[arg(long)]
        arm: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Arm d: zero-shot first-letter option logits on Qwen3.5-2B-Base for one split, once.
    /// `--split test` is refused until the frozen row names this binary. Prints counts only.
    ZeroShot {
        #[arg(long)]
        split: String,
        /// vani_header_verified or bare_unverified; held to the files under <build-root>/arm-d.
        #[arg(long)]
        context_branch: String,
        /// The 2B snapshot directory (config.json, tokenizer.json, the one weights file).
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
    /// J5 quick LoRA arm: export the redacted agreed TRAIN rows (and the synthetic floor) as the
    /// `qd-j5-colab-rows.v1` projection, the one entry through which train rows leave the Mac
    /// (EXC-2026-11-19-J5-COLAB-TRAIN-ROWS). Pins come from the registration and are held against
    /// the bytes; the manifest must pass the cloud-train-rows door before anything is written.
    /// `<out>.mac-index.jsonl` (beside `<out>`, never uploaded) maps ordinals back to rows. Prints
    /// counts only.
    J5Export {
        /// campaign/job-model-j5-lora-quick-preregistered.json, inside the repo whose clean HEAD
        /// the manifest names.
        #[arg(long)]
        registration: PathBuf,
        /// The base's tokenizer.json.
        #[arg(long)]
        tokenizer: PathBuf,
        /// The synthetic floor's rows.jsonl.
        #[arg(long)]
        floor_rows: PathBuf,
        /// The pool-v2 report.json (a full export).
        #[arg(long)]
        pool_report: Option<PathBuf>,
        /// The pool-v2 agreed/rows.jsonl (a full export).
        #[arg(long)]
        agreed_rows: Option<PathBuf>,
        /// Floor rows only, as slot prompts (the CUDA 50-step smoke): no pool file is opened.
        #[arg(long)]
        synthetic_only: bool,
        /// Floor rows only, as their bare contexts cut exactly as for features/2b/floor/vec.f32
        /// (the CUDA parity smoke; never trained on): no pool file is opened.
        #[arg(long)]
        parity_floor: bool,
        /// The successor's gate rows (`qd-prep job-floor`'s rows.jsonl under the gate config),
        /// filtered against --floor-rows, as slot prompts (job-model-lora-quick2 only): no pool
        /// file is opened.
        #[arg(long)]
        gate_rows: Option<PathBuf>,
        /// A new directory: rows.jsonl and manifest.json.
        #[arg(long)]
        out: PathBuf,
    },
    /// Registration 1's training rows as text for `qd-window-rows` (ruling DC-2): the agreed
    /// train rows and the floor, less the exclusion list, as `row_id` + wire `request` lines; or,
    /// with --synthetic-only, the floor alone (lead ruling R10, the synthetic kit). Mac-local: no
    /// exception, no cloud or other off-Mac target. Prints counts only.
    R1Export {
        /// A lappi-job-preregistration.v1 file whose row pins hold the pool and floor and whose
        /// rows.train_export.exclusions.sha256 pins the exclusion list, inside the repo whose
        /// clean HEAD the manifest names.
        #[arg(long)]
        registration: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        /// The pool-v2 report.json (a train export).
        #[arg(long)]
        pool_report: Option<PathBuf>,
        /// The pool-v2 agreed/rows.jsonl (a train export).
        #[arg(long)]
        agreed_rows: Option<PathBuf>,
        #[arg(long)]
        floor_rows: PathBuf,
        /// JSONL: id, posting_key, slot, ruling_item, reason per line; an empty file is no row (a
        /// train export; its sha256 is held to the registration's pin).
        #[arg(long)]
        exclusions: Option<PathBuf>,
        /// The floor rows alone: no pool file and no exclusion list is opened.
        #[arg(long)]
        synthetic_only: bool,
        /// The generated gate floor (qd-job-floor.v1), held to the registration's
        /// device_and_trainer.gate_rows.source_rows_sha256: its rows less the J4 floor's contexts
        /// (--floor-rows), as label-free eval rows for qd-window-rows --path eval. No pool file,
        /// exclusion list, held-out or val file is opened.
        #[arg(long)]
        gate_rows: Option<PathBuf>,
        /// A new directory: rows.jsonl and manifest.json.
        #[arg(long)]
        out: PathBuf,
    },
    /// Hold registration 1's pins amendment to the export and the train pre-pass it was filled
    /// from (lead ruling R10, "Binding order"). Compared: both files recorded the pre-amendment
    /// sha256 at rows.train_export.pre_amendment_registration_sha256 (and the amendment hashes
    /// differently); the manifest's bytes hash to rows.train_export.manifest_sha256 and the
    /// summary's to rows.train_prepass.summary_sha256 (a re-serialised copy is refused); the
    /// manifest's rows.jsonl sha256, counts, exclusions, code_commit and format equal
    /// rows.train_export's; the summary's window and rows-out sha256 and cut counts equal
    /// rows.train_prepass's, and its rows_in_sha256 equals rows.train_export.rows_sha256; the
    /// manifest's five input pins equal rows.train_real.{rows_sha256, pool_report_sha256},
    /// rows.train_synthetic.rows_sha256 and base.{safetensors_sha256, tokenizer_json_sha256}. A
    /// pin absent, PENDING or malformed is refused by name. Not compared: any row file, values
    /// only one side records, and the shard set (data.train_shard: qd-prereg-bind binds
    /// shard_hash to a run; nothing reads manifest_sha256). Reads the three JSON files only;
    /// prints that sha256.
    R1AmendmentCheck {
        /// The amended registration.
        #[arg(long)]
        registration: PathBuf,
        /// The export's manifest.json.
        #[arg(long)]
        export_manifest: PathBuf,
        /// The train pre-pass's summary.json.
        #[arg(long)]
        prepass_summary: PathBuf,
    },
    /// One eval split (val, test_employer, test_time) as label-free text rows for
    /// `qd-window-rows --path eval`: the same wire request as r1-export, Mac-local, never off the
    /// Mac, written under a held-out path segment. No exclusion list applies. Prints counts only.
    R1EvalExport {
        /// The registration the scoring step runs under, inside the repo whose clean HEAD the
        /// manifest names.
        #[arg(long)]
        registration: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        j2_ledger: PathBuf,
        #[arg(long)]
        split: String,
        /// Refused when given: no exclusion list applies to an eval split.
        #[arg(long)]
        exclusions: Option<PathBuf>,
        /// A new directory under a held-out path segment.
        #[arg(long)]
        out: PathBuf,
    },
    /// Row-for-row parity of an r1 export with a j5 rows.jsonl (counts only), or, with --window,
    /// how many window ids differ from the segment-wise ids of the pre-pass rows.
    R1Check {
        /// The r1 rows.jsonl, or qd-window-rows' rows.jsonl with --window.
        #[arg(long)]
        rows: PathBuf,
        /// A qd-j5-colab-rows.v1 rows.jsonl to compare with.
        #[arg(long)]
        j5_rows: Option<PathBuf>,
        /// qd-window-rows' window.jsonl.
        #[arg(long)]
        window: Option<PathBuf>,
        #[arg(long)]
        tokenizer: PathBuf,
    },
    /// Arm a on val, once: the agreed pool's majority floor per slot (the regex floor is
    /// not_run). Reads no feature cache. Prints the ledger row kinds only.
    Floors {
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
    /// Arm a's frozen row (step 11), from this binary's four val rows.
    FloorsFreeze {
        #[arg(long)]
        ledger: PathBuf,
    },
    /// Arm d's frozen row (step 11), from this binary's four val rows.
    ZeroShotFreeze {
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
    },
    /// Arm d's bridge: posting-features in this binary on the cap-rows fixture and the 2B val
    /// lines, compared by vec.f32 sha256 with B2's caches; writes the arm-d bridge row.
    BridgeFeatures {
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        ojas_checkout: PathBuf,
        #[arg(long)]
        tessl_checkout: PathBuf,
    },
    /// The 17 letter ids and their tied embedding rows (f32, little-endian) for the torch
    /// oracle check. Model weights only: nothing private.
    LetterRows {
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Step 11: this build's bridge at one base (posting-features on the cap-rows fixture and the
    /// base's val lines, compared by vec.f32 sha256); writes job-model-j4-heldout-bridge-<base>.
    HeldoutBridge {
        #[arg(long)]
        base: String,
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        ojas_checkout: PathBuf,
        #[arg(long)]
        tessl_checkout: PathBuf,
    },
    /// Step 11: one head arm's frozen row at one base, after re-applying every selected seed
    /// head to the base's val cache through the scorer's path (val only).
    HeadFreeze {
        #[arg(long)]
        base: String,
        #[arg(long)]
        arm: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        /// Run the val proof and print its result; write no row.
        #[arg(long)]
        prove_only: bool,
    },
    /// Step 11: arm a's val proof alone (Fable's Q3 ruling): the val macro-F1 of each slot from
    /// the pinned pool and val lines, bit-equal to its val row. Reads no held-out line, writes
    /// nothing, prints `equal` or `unequal` only.
    FloorsProof {
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
    /// Step 11: the freeze manifest, once, after every frozen row.
    FreezeManifest {
        #[arg(long)]
        ledger: PathBuf,
    },
    /// Step 11: held-out features for one base and one test set, once. Prints counts only.
    HeldoutFeatures {
        #[arg(long)]
        base: String,
        #[arg(long)]
        set: String,
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        ojas_checkout: PathBuf,
        #[arg(long)]
        tessl_checkout: PathBuf,
    },
    /// Step 11 order step 8: metrics, bootstrap, noise floors and the decisions row, from the
    /// records only. A rerun names its defect. Prints the verdicts only.
    Decisions {
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        defect: Option<String>,
    },
    /// Step 11: one read-once scoring pass (a head arm with --base, arm d with --base 2b, arm a
    /// or comparators with no --base) over one test set. Prints counts only.
    Score {
        #[arg(long)]
        arm: String,
        #[arg(long)]
        base: Option<String>,
        #[arg(long)]
        set: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
}

#[cfg(target_os = "macos")]
fn repo_commit(prereg: &std::path::Path) -> Result<String, String> {
    let repo = prereg
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("--prereg is not campaign/<file> in a repo")?;
    qd_heads::clean_head(repo)
}

#[cfg(target_os = "macos")]
fn j2_ledger(ledger: &std::path::Path) -> PathBuf {
    ledger.with_file_name("job-model-j2-2026-11-11.jsonl")
}

#[cfg(target_os = "macos")]
fn heldout_bridge(
    base: &str,
    snapshot: &std::path::Path,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
    ojas: &std::path::Path,
    tessl: &std::path::Path,
) -> Result<(), String> {
    use std::collections::BTreeMap;

    use qd_heads::heldout::{
        bridge_kind, check_snapshot, ledger_lines, model_name, val_features_row,
    };
    use qd_span_extract::posting_features::{FeaturesArgs, Split, TextSource, run};
    model_name(base)?;
    let snap = qd_heads::arm_d::Snapshot::in_dir(snapshot);
    let lines = ledger_lines(ledger)?;
    let kind = bridge_kind(base);
    if lines.iter().any(|l| l.row["kind"] == kind.as_str()) {
        return Err(format!("a {kind} row exists"));
    }
    let feat = val_features_row(&lines, base)?.clone();
    check_snapshot(&feat["identity"], &snap)?;
    let reference = feat["build"]["binary_sha256"]
        .as_str()
        .ok_or("the val features row names no binary")?
        .to_owned();
    let prereg_v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(prereg).map_err(|e| format!("--prereg: {e}"))?)
            .map_err(|e| format!("--prereg: {e}"))?;
    let cap_report =
        prereg_v["amendment_2026_11_14_j4_cap_parity"]["rows"]["pins"]["report_json_sha256"]
            .as_str()
            .ok_or("no cap-rows report pin")?
            .to_owned();
    let pairs_report = feat["identity"]["report_sha256"]
        .as_str()
        .ok_or("the val features row names no report")?
        .to_owned();
    let code_commit = repo_commit(prereg)?;
    let exe = qd_heads::run::current_exe_sha256()?;
    let feats = build_root.join("features").join(base);
    let out = feats.join("step11-bridge");
    if out.exists() {
        return Err(format!("{} exists; look at it first", out.display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut ours = BTreeMap::new();
    let mut theirs = BTreeMap::new();
    for (name, split, input, report) in [
        (
            "cap-parity",
            Split::Train,
            build_root.join("cap-rows"),
            cap_report.as_str(),
        ),
        (
            "val",
            Split::Val,
            build_root.join("pairs"),
            pairs_report.as_str(),
        ),
    ] {
        let dir = out.join(name);
        let summary = run(&FeaturesArgs {
            split,
            source: TextSource::Real,
            input_dir: &input,
            report_sha256: report,
            tokenizer: &snap.tokenizer,
            tower: tower_args(&snap),
            ojas_checkout: ojas,
            tessl_checkout: tessl,
            out_dir: &dir,
        })?;
        println!("bridge {base} {name}: {summary}");
        ours.insert(name.to_owned(), dir);
        theirs.insert(name.to_owned(), feats.join(name));
    }
    let note = if base == "0.8b" {
        let p = feats.join("bridge-b2").join("bridge-summary.json");
        let sha = qd_prep::sha256::sha256_hex(
            &std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?,
        );
        format!(
            "features/0.8b/{{cap-parity,val}}, written by {reference}; B2 reproduced them byte for \
             byte (features/0.8b/bridge-b2/bridge-summary.json sha256 {sha})"
        )
    } else {
        format!("features/2b/{{cap-parity,val}}, written by {reference} (B2)")
    };
    let mut row = qd_heads::heldout::bridge_row(base, &ours, &theirs, &exe, &reference, &note)?;
    row["code_commit"] = serde_json::json!(code_commit);
    qd_heads::run::append_row(ledger, &row)?;
    println!(
        "bridge {base} verdict {}",
        row["verdict"].as_str().unwrap_or("")
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn head_freeze(
    base: &str,
    arm: &str,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
    prove_only: bool,
) -> Result<(), String> {
    use qd_heads::gate::{Arm, Inputs, admit};
    use qd_heads::heldout::{ValSlot, head_freeze};
    let arm = Arm::parse(arm)?;
    let exe = qd_heads::run::current_exe_sha256()?;
    let adm = admit(&Inputs {
        build_root,
        ledger,
        prereg,
        base,
        arm,
    })
    .map_err(|r| format!("refused: {r}"))?;
    let loaded = qd_heads::load::load(&adm)?;
    let slots: Vec<ValSlot<'_>> = loaded
        .slots
        .iter()
        .map(|s| ValSlot {
            slot: &s.slot,
            n_options: s.n_options,
            x: &s.val_x,
            refs: &s.val_refs,
        })
        .collect();
    if head_freeze(ledger, base, arm, &slots, &exe, prove_only)?.is_none() {
        println!(
            "{} {base}: val proof equal on every seed (prove only: no row written)",
            arm.name()
        );
        return Ok(());
    }
    println!(
        "{} {base}: frozen (val proof equal on every seed)",
        arm.name()
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn heldout_features(
    base: &str,
    set: &str,
    snapshot: &std::path::Path,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
    ojas: &std::path::Path,
    tessl: &std::path::Path,
) -> Result<(), String> {
    use qd_heads::heldout::{FeatureInputs, extract};
    let snap = qd_heads::arm_d::Snapshot::in_dir(snapshot);
    let code_commit = repo_commit(prereg)?;
    let exe = qd_heads::run::current_exe_sha256()?;
    let t = tower_args(&snap);
    let forward = |rows: &[&[u32]]| qd_span_extract::posting_forward::forward_last(&t, rows);
    let row = extract(
        &FeatureInputs {
            build_root,
            ledger,
            j2_ledger: &j2_ledger(ledger),
            base,
            set,
            snapshot: &snap,
            ojas_checkout: ojas,
            tessl_checkout: tessl,
        },
        &forward,
        &exe,
        &code_commit,
    )?;
    println!("heldout features {base} {set}: {}", row["counts"]);
    Ok(())
}

#[cfg(target_os = "macos")]
fn score(
    arm: &str,
    base: Option<&str>,
    set: &str,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
) -> Result<(), String> {
    use qd_heads::score::{ScoreInputs, Target, score};
    let target = Target::parse(arm, base)?;
    let code_commit = repo_commit(prereg)?;
    let exe = qd_heads::run::current_exe_sha256()?;
    let row = score(
        &ScoreInputs {
            build_root,
            ledger,
            j2_ledger: &j2_ledger(ledger),
            prereg,
            target,
            base,
            set,
        },
        &exe,
        &code_commit,
    )?;
    println!(
        "scored {arm} {} {set}: {} records over {} eval lines, {} clusters",
        base.unwrap_or("-"),
        row["records"],
        row["eval_lines"],
        row["clusters"]
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn tower_args(snap: &qd_heads::arm_d::Snapshot) -> qd_span_extract::posting_forward::TowerArgs<'_> {
    use qd_heads::zero_shot::{BATCH_TOKENS, DEVICE_GIB, HOST_GIB, MAX_ROWS};
    qd_span_extract::posting_forward::TowerArgs {
        config: &snap.config,
        weights: &snap.weights,
        batch_tokens: BATCH_TOKENS,
        max_rows: MAX_ROWS,
        device_bytes: DEVICE_GIB << 30,
        host_bytes: HOST_GIB << 30,
    }
}

#[cfg(target_os = "macos")]
fn features_row(ledger: &std::path::Path) -> Result<serde_json::Value, String> {
    let rows = qd_heads::gate::read_ledger(ledger).map_err(|r| r.to_string())?;
    let val: Vec<&serde_json::Value> = rows
        .iter()
        .filter(|r| r["kind"] == "job-model-j4-features-2b" && r["split"] == "val")
        .collect();
    match val.as_slice() {
        [r] => Ok((*r).clone()),
        other => Err(format!(
            "{} 2B val features rows; exactly one is required",
            other.len()
        )),
    }
}

#[cfg(target_os = "macos")]
fn zero_shot(
    split: &str,
    context_branch: &str,
    snapshot: &std::path::Path,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
) -> Result<(), String> {
    use qd_heads::arm_d::{Inputs, Model, Snapshot, Split, run};
    let snap = Snapshot::in_dir(snapshot);
    let split = Split::parse(split)?;
    let repo = prereg
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("--prereg is not campaign/<file> in a repo")?;
    let code_commit = qd_heads::clean_head(repo)?;
    let exe = qd_heads::run::current_exe_sha256()?;
    let t = tower_args(&snap);
    let forward = |rows: &[&[u32]]| qd_span_extract::posting_forward::forward_last(&t, rows);
    let letter = |prefix: &str, ids: &[u32], hidden: usize| {
        qd_heads::zero_shot::letter_rows(&snap.weights, prefix, ids, hidden)
    };
    let rows = run(
        &Inputs {
            build_root,
            ledger,
            prereg,
            snapshot: &snap,
            split,
            context_branch,
        },
        &Model {
            forward: &forward,
            rows: &letter,
        },
        &exe,
        &code_commit,
    )?;
    let kinds: Vec<&str> = rows.iter().filter_map(|r| r["kind"].as_str()).collect();
    println!("arm d {}: wrote {}", split.name(), kinds.join(", "));
    Ok(())
}

#[cfg(target_os = "macos")]
fn bridge_features(
    snapshot: &std::path::Path,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
    ojas: &std::path::Path,
    tessl: &std::path::Path,
) -> Result<(), String> {
    use std::collections::BTreeMap;

    use qd_span_extract::posting_features::{FeaturesArgs, Split, TextSource, run};
    let snap = qd_heads::arm_d::Snapshot::in_dir(snapshot);
    let rows = qd_heads::gate::read_ledger(ledger).map_err(|r| r.to_string())?;
    if rows
        .iter()
        .any(|r| r["kind"] == qd_heads::zero_shot::BRIDGE_KIND)
    {
        return Err("an arm d bridge row exists".into());
    }
    let feat = features_row(ledger)?;
    let b2 = feat["build"]["binary_sha256"]
        .as_str()
        .ok_or("the 2B val features row names no binary")?
        .to_owned();
    let prereg_v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(prereg).map_err(|e| format!("--prereg: {e}"))?)
            .map_err(|e| format!("--prereg: {e}"))?;
    let cap_report =
        prereg_v["amendment_2026_11_14_j4_cap_parity"]["rows"]["pins"]["report_json_sha256"]
            .as_str()
            .ok_or("no cap-rows report pin")?
            .to_owned();
    let pairs_report = feat["identity"]["report_sha256"]
        .as_str()
        .ok_or("the 2B val features row names no report")?
        .to_owned();
    let repo = prereg
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("--prereg is not campaign/<file> in a repo")?;
    let code_commit = qd_heads::clean_head(repo)?;
    let exe = qd_heads::run::current_exe_sha256()?;
    let feats = build_root.join("features").join("2b");
    let out = feats.join("arm-d-bridge");
    if out.exists() {
        return Err(format!("{} exists; look at it first", out.display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut ours = BTreeMap::new();
    let mut theirs = BTreeMap::new();
    for (name, split, input, report) in [
        (
            "cap-parity",
            Split::Train,
            build_root.join("cap-rows"),
            cap_report.as_str(),
        ),
        (
            "val",
            Split::Val,
            build_root.join("pairs"),
            pairs_report.as_str(),
        ),
    ] {
        let dir = out.join(name);
        let summary = run(&FeaturesArgs {
            split,
            source: TextSource::Real,
            input_dir: &input,
            report_sha256: report,
            tokenizer: &snap.tokenizer,
            tower: tower_args(&snap),
            ojas_checkout: ojas,
            tessl_checkout: tessl,
            out_dir: &dir,
        })?;
        println!("bridge {name}: {summary}");
        ours.insert(name.to_owned(), dir);
        theirs.insert(name.to_owned(), feats.join(name));
    }
    let mut row = qd_heads::arm_d::bridge_row(&ours, &theirs, &exe, &b2)?;
    row["code_commit"] = serde_json::json!(code_commit);
    qd_heads::run::append_row(ledger, &row)?;
    println!("bridge verdict {}", row["verdict"].as_str().unwrap_or(""));
    Ok(())
}

#[cfg(target_os = "macos")]
fn letter_rows_export(
    snapshot: &std::path::Path,
    ledger: &std::path::Path,
    out: &std::path::Path,
) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let snap = qd_heads::arm_d::Snapshot::in_dir(snapshot);
    if out.exists() {
        return Err(format!("{} exists", out.display()));
    }
    let feat = features_row(ledger)?;
    let prefix = feat["identity"]["tower_prefix"]
        .as_str()
        .ok_or("the 2B val features row names no tower prefix")?;
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&snap.config).map_err(|e| format!("config: {e}"))?)
            .map_err(|e| format!("config: {e}"))?;
    let hidden = config["text_config"]["hidden_size"]
        .as_u64()
        .or_else(|| config["hidden_size"].as_u64())
        .ok_or("the config states no hidden_size")? as usize;
    let tok = tokenizers::Tokenizer::from_file(&snap.tokenizer)
        .map_err(|_| "the tokenizer does not load".to_owned())?;
    let ids = qd_heads::zero_shot::letter_ids(&tok)?;
    let rows = qd_heads::zero_shot::letter_rows(&snap.weights, prefix, &ids, hidden)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut bytes = Vec::with_capacity(rows.len() * hidden * 4);
    for r in &rows {
        for x in r {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    let meta = serde_json::json!({"format": "qd-j4-arm-d-letter-rows.v1", "letters": "ABCDEFGHIJKLMNOPZ",
        "ids": ids, "hidden": hidden, "tensor": format!("{prefix}embed_tokens.weight"),
        "weights_sha256": feat["identity"]["weights_sha256"],
        "binary_sha256": qd_heads::run::current_exe_sha256()?});
    for (name, body) in [
        ("rows.f32", bytes),
        ("meta.json", format!("{meta}\n").into_bytes()),
    ] {
        let p = out.join(name);
        std::fs::write(&p, body).map_err(|e| format!("{}: {e}", p.display()))?;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o444))
            .map_err(|e| format!("{}: {e}", p.display()))?;
    }
    println!("letter rows: {} ids, hidden {hidden}", ids.len());
    Ok(())
}

/// The BINN amendment section, or a refusal naming it.
#[cfg(target_os = "macos")]
fn binn_amendment(prereg: &std::path::Path) -> Result<serde_json::Value, String> {
    let text = std::fs::read_to_string(prereg).map_err(|e| format!("{}: {e}", prereg.display()))?;
    let pre: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", prereg.display()))?;
    let a = pre[qd_heads::run::BINN_AMENDMENT].clone();
    if !a.is_object() {
        return Err(format!(
            "refused: {} is not in the pre-registration",
            qd_heads::run::BINN_AMENDMENT
        ));
    }
    Ok(a)
}

/// The kept dense-readout's sha256, refused unless it is the binary the amendment names.
#[cfg(target_os = "macos")]
fn binn_amendment_binary(
    prereg: &std::path::Path,
    dense_readout: &std::path::Path,
) -> Result<String, String> {
    let a = binn_amendment(prereg)?;
    let bytes =
        std::fs::read(dense_readout).map_err(|e| format!("{}: {e}", dense_readout.display()))?;
    let sha = qd_prep::sha256::sha256_hex(&bytes);
    if a["readout"]["dense_readout_sha256"] != sha.as_str() {
        return Err(format!(
            "refused: {} is not the dense-readout the amendment names",
            dense_readout.display()
        ));
    }
    Ok(sha)
}

/// Refused unless the BINN amendment and its scorer addendum are both in the pre-registration.
#[cfg(target_os = "macos")]
fn binn_scorer_addendum(prereg: &std::path::Path) -> Result<(), String> {
    binn_amendment(prereg)?;
    let text = std::fs::read_to_string(prereg).map_err(|e| format!("{}: {e}", prereg.display()))?;
    let pre: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", prereg.display()))?;
    if !pre[qd_heads::binn_heldout::SCORER_ADDENDUM].is_object() {
        return Err(format!(
            "refused: {} is not in the pre-registration",
            qd_heads::binn_heldout::SCORER_ADDENDUM
        ));
    }
    Ok(())
}

/// `<repo>/ledger/<file>` -> `<repo>`.
#[cfg(target_os = "macos")]
fn repo_of(ledger: &std::path::Path) -> Result<std::path::PathBuf, String> {
    ledger
        .parent()
        .and_then(std::path::Path::parent)
        .map(std::path::Path::to_path_buf)
        .ok_or_else(|| format!("{}: not under <repo>/ledger", ledger.display()))
}

/// `binn-fit` (every sub-arm and slot not yet selected) or `binn-repro` (the registered rerun).
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn binn_run(
    repro: bool,
    base: &str,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
    export_root: &std::path::Path,
    out_root: &std::path::Path,
    dense_readout: &std::path::Path,
) -> Result<(), String> {
    use qd_heads::binn::{
        BinaryRunner, BinnCtx, Encoding, REPRO_BASE, REPRO_SLOT, SLOTS, read_export, run_binn_slot,
        selection_kind,
    };
    use qd_heads::gate::{Arm, Inputs, admit};
    use qd_prep::heldout::refuse_training_input;

    refuse_training_input(export_root, "--export-root")?;
    refuse_training_input(out_root, "--out-root")?;
    let dense = binn_amendment_binary(prereg, dense_readout)?;
    let adm = admit(&Inputs {
        build_root,
        ledger,
        prereg,
        base,
        arm: Arm::C,
    })
    .map_err(|r| format!("refused: {r}"))?;
    let code_commit = qd_heads::clean_head(&adm.repo_root)?;
    let runner = BinaryRunner {
        exe: dense_readout.to_path_buf(),
    };
    let ctx = BinnCtx {
        base,
        out_root,
        code_commit,
        trainer_sha256: qd_heads::run::current_exe_sha256()?,
        dense_readout_sha256: dense,
        runner: &runner,
    };
    let export = |slot: &str| read_export(&export_root.join(base).join("c").join(slot));
    if repro {
        if base != REPRO_BASE {
            return Err(format!(
                "the reproducibility rerun is registered at {REPRO_BASE} only"
            ));
        }
        let row = qd_heads::binn::binn_repro(&ctx, &export(REPRO_SLOT)?)?;
        qd_heads::run::append_row(ledger, &row)?;
        println!(
            "wrote {}: logits equal {}, read-out equal {}",
            row["kind"].as_str().unwrap_or(""),
            row["val_logits_equal"],
            row["readout_equal"]
        );
        return Ok(());
    }
    for enc in Encoding::ALL {
        for slot in SLOTS {
            let done = qd_heads::heldout::ledger_lines(ledger)?.iter().any(|l| {
                l.row["kind"] == selection_kind(base).as_str()
                    && l.row["arm"] == enc.sub_arm()
                    && l.row["slot"] == slot
            });
            if done {
                println!("{} {slot}: selected already", enc.sub_arm());
                continue;
            }
            let rows = run_binn_slot(&ctx, enc, &export(slot)?)?;
            for r in &rows {
                qd_heads::run::append_row(ledger, r)?;
            }
            let kinds: Vec<&str> = rows.iter().filter_map(|r| r["kind"].as_str()).collect();
            println!("{} {slot}: wrote {}", enc.sub_arm(), kinds.join(", "));
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn fit(
    base: &str,
    arm: &str,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
    out: &std::path::Path,
) -> Result<(), String> {
    use qd_heads::gate::{Arm, Inputs, admit, read_ledger};
    use qd_heads::{load, run};
    use qd_prep::heldout::refuse_training_input;
    use qd_prep::sha256::sha256_hex;

    refuse_training_input(out, "--out")?;
    let arm = Arm::parse(arm)?;
    let adm = admit(&Inputs {
        build_root,
        ledger,
        prereg,
        base,
        arm,
    })
    .map_err(|r| format!("refused: {r}"))?;
    let code_commit = qd_heads::clean_head(&adm.repo_root)?;
    let trainer_sha256 = run::current_exe_sha256()?;
    let loaded = load::load(&adm)?;
    let pool_report = match arm.pool() {
        Some(_) => {
            let p = build_root.join("pool-v2").join("report.json");
            let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            if sha256_hex(&bytes) != adm.pool_report_sha256 {
                return Err("the pool report differs from its pin".into());
            }
            serde_json::from_slice(&bytes).map_err(|e| format!("pool report: {e}"))?
        }
        None => serde_json::Value::Null,
    };
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).clamp(1, 8))
        .unwrap_or(1);
    let ctx = run::Ctx {
        adm: &adm,
        ledger,
        out,
        trainer_sha256,
        code_commit,
        threads,
    };
    let pool_name = arm.pool().unwrap_or("");
    for slot in &loaded.slots {
        let done = out.join(base).join(arm.name()).join(&slot.slot);
        if done.exists() {
            let sha =
                sha256_hex(&std::fs::read(done.join("report.json")).map_err(|e| e.to_string())?);
            let have = read_ledger(ledger)
                .map_err(|r| r.to_string())?
                .iter()
                .any(|r| {
                    r["kind"] == format!("job-model-j4-head-selection-{base}")
                        && r["arm"] == arm.name()
                        && r["slot"] == slot.slot.as_str()
                        && r["report_sha256"] == sha.as_str()
                });
            if !have {
                return Err(format!(
                    "{} is finished but has no selection row; refusing to guess",
                    done.display()
                ));
            }
            println!("{} {}: already done", arm.name(), slot.slot);
            continue;
        }
        let pool_slot = &pool_report["pools"][pool_name]["slots"][&slot.slot];
        let rows = run::run_slot(&ctx, slot, loaded.hidden, pool_slot)?;
        for r in &rows {
            run::append_row(ledger, r)?;
        }
        let kinds: Vec<&str> = rows.iter().filter_map(|r| r["kind"].as_str()).collect();
        println!("{} {}: wrote {}", arm.name(), slot.slot, kinds.join(", "));
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let r: Result<(), String> = match cli.cmd {
        #[cfg(target_os = "macos")]
        Cmd::CrosscheckExport {
            base,
            build_root,
            ledger,
            prereg,
            out,
        } => (|| {
            use qd_heads::gate::{Arm, Inputs, admit};
            qd_prep::heldout::refuse_training_input(&out, "--out")?;
            let adm = admit(&Inputs {
                build_root: &build_root,
                ledger: &ledger,
                prereg: &prereg,
                base: &base,
                arm: Arm::C,
            })
            .map_err(|r| format!("refused: {r}"))?;
            let loaded = qd_heads::load::load(&adm)?;
            let slot = loaded
                .slots
                .iter()
                .find(|s| s.slot == qd_heads::run::CROSSCHECK_SLOT)
                .ok_or("no role_fit slot")?;
            let threads = std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(1).clamp(1, 8))
                .unwrap_or(1);
            let dir = qd_heads::run::crosscheck_export(&adm, slot, loaded.hidden, &out, threads)?;
            println!("exported {}", dir.display());
            Ok(())
        })(),
        #[cfg(not(target_os = "macos"))]
        Cmd::CrosscheckExport { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(target_os = "macos")]
        Cmd::BinnExport {
            base,
            arm,
            build_root,
            ledger,
            prereg,
            out,
        } => (|| {
            use qd_heads::gate::{Arm, Inputs, admit};
            qd_prep::heldout::refuse_training_input(&out, "--out")?;
            let arm = Arm::parse(&arm)?;
            if arm == Arm::C {
                let text = std::fs::read_to_string(&prereg)
                    .map_err(|e| format!("{}: {e}", prereg.display()))?;
                let pre: serde_json::Value = serde_json::from_str(&text)
                    .map_err(|e| format!("{}: {e}", prereg.display()))?;
                if !pre[qd_heads::run::BINN_AMENDMENT].is_object() {
                    return Err(format!(
                        "refused: arm c's BINN export carries val rows and waits for {} in the pre-registration",
                        qd_heads::run::BINN_AMENDMENT
                    ));
                }
            }
            let adm = admit(&Inputs {
                build_root: &build_root,
                ledger: &ledger,
                prereg: &prereg,
                base: &base,
                arm,
            })
            .map_err(|r| format!("refused: {r}"))?;
            let loaded = qd_heads::load::load(&adm)?;
            for slot in &loaded.slots {
                let dir = qd_heads::run::binn_export(&adm, slot, loaded.hidden, &out)?;
                println!("exported {}", dir.display());
            }
            Ok(())
        })(),
        #[cfg(not(target_os = "macos"))]
        Cmd::BinnExport { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(target_os = "macos")]
        Cmd::BinnFit {
            base,
            build_root,
            ledger,
            prereg,
            export_root,
            out_root,
            dense_readout,
        } => binn_run(
            false,
            &base,
            &build_root,
            &ledger,
            &prereg,
            &export_root,
            &out_root,
            &dense_readout,
        ),
        #[cfg(target_os = "macos")]
        Cmd::BinnRepro {
            base,
            build_root,
            ledger,
            prereg,
            export_root,
            out_root,
            dense_readout,
        } => binn_run(
            true,
            &base,
            &build_root,
            &ledger,
            &prereg,
            &export_root,
            &out_root,
            &dense_readout,
        ),
        #[cfg(target_os = "macos")]
        Cmd::BinnFreeze {
            base,
            ledger,
            prereg,
            dense_readout,
            binn_commit,
        } => (|| {
            let dense = binn_amendment_binary(&prereg, &dense_readout)?;
            let lines = qd_heads::heldout::ledger_lines(&ledger)?;
            let mut row = qd_heads::binn::binn_frozen_row(&lines, &base, &dense, &binn_commit)?;
            row["code_commit"] = serde_json::json!(qd_heads::clean_head(&repo_of(&ledger)?)?);
            row["binary_sha256"] = serde_json::json!(qd_heads::run::current_exe_sha256()?);
            qd_heads::run::append_row(&ledger, &row)?;
            println!("wrote {}", row["kind"].as_str().unwrap_or(""));
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::BinnSupplement { ledger, prereg } => (|| {
            binn_amendment(&prereg)?;
            let lines = qd_heads::heldout::ledger_lines(&ledger)?;
            let mut row = qd_heads::binn::binn_supplement_row(&lines)?;
            row["code_commit"] = serde_json::json!(qd_heads::clean_head(&repo_of(&ledger)?)?);
            row["binary_sha256"] = serde_json::json!(qd_heads::run::current_exe_sha256()?);
            qd_heads::run::append_row(&ledger, &row)?;
            println!("wrote {}", row["kind"].as_str().unwrap_or(""));
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::BinnProve {
            base,
            ledger,
            prereg,
            export_root,
            dense_readout,
            binn_commit,
        } => (|| {
            binn_scorer_addendum(&prereg)?;
            let lines = qd_heads::heldout::ledger_lines(&ledger)?;
            let scorer = qd_heads::binn_heldout::BinaryScorer {
                exe: dense_readout.clone(),
            };
            let row = qd_heads::binn_heldout::proof_row(
                &lines,
                &base,
                &export_root,
                &scorer,
                &qd_heads::binn_heldout::file_sha256(&dense_readout)?,
                &binn_commit,
                &qd_heads::run::current_exe_sha256()?,
                &qd_heads::clean_head(&repo_of(&ledger)?)?,
            )?;
            qd_heads::run::append_row(&ledger, &row)?;
            println!(
                "wrote {}: {} seeds proved, all equal {}",
                row["kind"].as_str().unwrap_or(""),
                row["seeds_proved"],
                row["all_equal"]
            );
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::BinnScore {
            base,
            set,
            sub_arm,
            build_root,
            ledger,
            prereg,
            export_root,
            dense_readout,
        } => (|| {
            binn_scorer_addendum(&prereg)?;
            let code_commit = qd_heads::clean_head(&repo_of(&ledger)?)?;
            // Hash the binary before running it; the proof row must name this sha256.
            let sha = qd_heads::binn_heldout::file_sha256(&dense_readout)?;
            let scorer = qd_heads::binn_heldout::BinaryScorer {
                exe: dense_readout.clone(),
            };
            let row = qd_heads::binn_heldout::heldout_pass(
                &ledger,
                &build_root,
                &export_root,
                &base,
                &set,
                &sub_arm,
                &scorer,
                &sha,
                &qd_heads::run::current_exe_sha256()?,
                &code_commit,
            )?;
            println!(
                "read {sub_arm} {base} {}: {} feature rows, {} slots",
                row["set"].as_str().unwrap_or(""),
                row["rows"],
                row["slots"].as_array().map_or(0, Vec::len)
            );
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::BinnRecords {
            base,
            set,
            sub_arm,
            build_root,
            ledger,
            prereg,
            export_root,
        } => (|| {
            binn_scorer_addendum(&prereg)?;
            let row = qd_heads::binn_heldout::records_pass(
                &ledger,
                &build_root,
                &export_root,
                &base,
                &set,
                &sub_arm,
                &qd_heads::run::current_exe_sha256()?,
                &qd_heads::clean_head(&repo_of(&ledger)?)?,
            )?;
            println!(
                "joined {sub_arm} {base} {}: {} records over {} clusters",
                row["set"].as_str().unwrap_or(""),
                row["records"],
                row["clusters"]
            );
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::BinnReport {
            build_root,
            ledger,
            prereg,
            export_root,
        } => (|| {
            binn_scorer_addendum(&prereg)?;
            let row = qd_heads::binn_heldout::report_row(
                &ledger,
                &build_root,
                &export_root,
                &qd_heads::run::current_exe_sha256()?,
                &qd_heads::clean_head(&repo_of(&ledger)?)?,
            )?;
            for p in row["primary"].as_array().into_iter().flatten() {
                println!(
                    "{} {} {} {} vs {}: {}",
                    p["base"].as_str().unwrap_or(""),
                    p["slot"].as_str().unwrap_or(""),
                    p["set"].as_str().unwrap_or(""),
                    p["comparison"]["metric"].as_str().unwrap_or(""),
                    p["comparison"]["b"].as_str().unwrap_or(""),
                    p["reading"].as_str().unwrap_or("")
                );
            }
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::Quick2 { cmd } => qd_heads::quick2_score::run(cmd),
        #[cfg(target_os = "macos")]
        Cmd::D1ComparatorReport {
            test_time_comparators,
            test_employer_comparators,
            ledger,
        } => (|| {
            let mut inputs: Vec<(&str, &std::path::Path)> = Vec::new();
            if let Some(ref p) = test_time_comparators {
                inputs.push(("test_time", p.as_path()));
            }
            if let Some(ref p) = test_employer_comparators {
                inputs.push(("test_employer", p.as_path()));
            }
            if inputs.is_empty() {
                return Err(
                    "pass at least one of --test-time-comparators or --test-employer-comparators"
                        .to_owned(),
                );
            }
            let repo = ledger
                .parent()
                .and_then(std::path::Path::parent)
                .ok_or_else(|| format!("{}: not under <repo>/ledger", ledger.display()))?;
            let exe = qd_heads::run::current_exe_sha256()?;
            let commit = qd_heads::clean_head(repo)?;
            let written =
                qd_heads::decisions::report_d1_ultra_offline(&inputs, &ledger, &exe, &commit)?;
            println!(
                "wrote {} {} rows (paid_api_calls=0)",
                written.len(),
                qd_heads::decisions::COMPARATOR_AGGREGATE_KIND
            );
            Ok(())
        })(),
        #[cfg(not(target_os = "macos"))]
        Cmd::BinnFit { .. }
        | Cmd::BinnRepro { .. }
        | Cmd::BinnFreeze { .. }
        | Cmd::BinnSupplement { .. }
        | Cmd::BinnProve { .. }
        | Cmd::BinnScore { .. }
        | Cmd::BinnRecords { .. }
        | Cmd::BinnReport { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(target_os = "macos")]
        Cmd::Check {
            base,
            arm,
            build_root,
            ledger,
            prereg,
        } => qd_heads::gate::Arm::parse(&arm).and_then(|arm| {
            let a = qd_heads::gate::admit(&qd_heads::gate::Inputs {
                build_root: &build_root,
                ledger: &ledger,
                prereg: &prereg,
                base: &base,
                arm,
            })
            .map_err(|r| format!("refused: {r}"))?;
            let roles: Vec<String> = a
                .caches
                .iter()
                .map(|c| format!("{}={}", c.role.dir(), &c.binary_sha256[..8]))
                .collect();
            println!("admitted {} {}: {}", base, arm.name(), roles.join(" "));
            Ok(())
        }),
        #[cfg(not(target_os = "macos"))]
        Cmd::Check { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(target_os = "macos")]
        Cmd::Fit {
            base,
            arm,
            build_root,
            ledger,
            prereg,
            out,
        } => fit(&base, &arm, &build_root, &ledger, &prereg, &out),
        #[cfg(not(target_os = "macos"))]
        Cmd::Fit { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(target_os = "macos")]
        Cmd::ZeroShot {
            split,
            context_branch,
            snapshot,
            build_root,
            ledger,
            prereg,
        } => zero_shot(
            &split,
            &context_branch,
            &snapshot,
            &build_root,
            &ledger,
            &prereg,
        ),
        #[cfg(target_os = "macos")]
        Cmd::J5Export {
            registration,
            tokenizer,
            floor_rows,
            pool_report,
            agreed_rows,
            synthetic_only,
            parity_floor,
            gate_rows,
            out,
        } => {
            use qd_heads::j5_export::{PoolPaths, Rows};
            let no_pool = pool_report.is_none() && agreed_rows.is_none();
            let rows = match (synthetic_only, parity_floor, &pool_report, &agreed_rows) {
                _ if gate_rows.is_some() && (synthetic_only || parity_floor) => Err("--gate-rows is its own scope: drop --synthetic-only and --parity-floor".to_owned()),
                _ if gate_rows.is_some() && !no_pool => Err("--gate-rows never opens a pool file: drop --pool-report and --agreed-rows".to_owned()),
                _ if gate_rows.is_some() => Ok(Rows::GateRows(gate_rows.as_deref().expect("checked"))),
                (true, true, _, _) => Err("--synthetic-only and --parity-floor are two scopes: pass one".to_owned()),
                (true, false, _, _) if no_pool => Ok(Rows::SyntheticOnly),
                (true, false, _, _) => Err("--synthetic-only never opens a pool file: drop --pool-report and --agreed-rows".to_owned()),
                (false, true, _, _) if no_pool => Ok(Rows::ParityFloor),
                (false, true, _, _) => Err("--parity-floor never opens a pool file: drop --pool-report and --agreed-rows".to_owned()),
                (false, false, Some(report), Some(agreed_rows)) => Ok(Rows::Train(PoolPaths { report, agreed_rows })),
                (false, false, _, _) => Err("a full export needs --pool-report and --agreed-rows (or --synthetic-only or --parity-floor)".to_owned()),
            };
            rows.and_then(|rows| {
                let scope = rows.scope();
                let code_commit = repo_commit(&registration)?;
                let s = qd_heads::j5_export::run(&qd_heads::j5_export::Inputs {
                    registration: &registration,
                    tokenizer: &tokenizer,
                    floor_rows: &floor_rows,
                    rows,
                    out: &out,
                    code_commit: &code_commit,
                    door_pool_pin: qd_preflight::pool_policy::J5_AGREED_ROWS_SHA256,
                    door_stopped: qd_preflight::pool_policy::STOPPED_EXCEPTIONS,
                })?;
                println!(
                    "j5-export ({scope}): {} rows ({} real, {} synthetic), longest {} tokens; rows.jsonl sha256 {}; {} (index {}, Mac only)",
                    s.rows, s.real, s.synthetic, s.max_len, s.rows_sha256, s.out.display(), s.index.display()
                );
                Ok(())
            })
        }
        #[cfg(target_os = "macos")]
        Cmd::R1Export {
            registration,
            tokenizer,
            pool_report,
            agreed_rows,
            floor_rows,
            exclusions,
            synthetic_only,
            gate_rows,
            out,
        } => 'r1: {
            use qd_heads::j5_export::PoolPaths;
            use qd_heads::r1_export::Rows;
            if let Some(gate_rows) = gate_rows {
                let given: Vec<&str> = [
                    ("--pool-report", pool_report.is_some()),
                    ("--agreed-rows", agreed_rows.is_some()),
                    ("--exclusions", exclusions.is_some()),
                    ("--synthetic-only", synthetic_only),
                ]
                .into_iter()
                .filter_map(|(flag, given)| given.then_some(flag))
                .collect();
                if !given.is_empty() {
                    break 'r1 Err(format!(
                        "--gate-rows renders the pinned gate floor alone and opens no pool file \
                         or exclusion list: drop {}",
                        given.join(" and ")
                    ));
                }
                break 'r1 repo_commit(&registration).and_then(|code_commit| {
                    let s = qd_heads::r1_export::run_gate_rows(&qd_heads::r1_export::GateInputs {
                        registration: &registration,
                        tokenizer: &tokenizer,
                        gate_rows: &gate_rows,
                        floor_rows: &floor_rows,
                        out: &out,
                        code_commit: &code_commit,
                    })?;
                    // "synthetic" here is the manifest's count: synthetic by the source pin's
                    // provenance, not measured per row (run_gate_rows's doc).
                    println!(
                        "r1-export (gate-rows): {} rows (0 real, {} synthetic, {} dropped as J4 \
                         floor); rows.jsonl sha256 {}",
                        s.rows, s.rows, s.dropped, s.rows_sha256
                    );
                    Ok(())
                });
            }
            let rows = if synthetic_only {
                let given: Vec<&str> = [
                    ("--pool-report", pool_report.is_some()),
                    ("--agreed-rows", agreed_rows.is_some()),
                    ("--exclusions", exclusions.is_some()),
                ]
                .into_iter()
                .filter_map(|(flag, given)| given.then_some(flag))
                .collect();
                if given.is_empty() {
                    Ok(Rows::SyntheticOnly)
                } else {
                    Err(format!(
                        "--synthetic-only opens no pool file and reads no exclusion list: drop {}",
                        given.join(" and ")
                    ))
                }
            } else {
                match (&pool_report, &agreed_rows, &exclusions) {
                    (Some(report), Some(agreed_rows), Some(exclusions)) => Ok(Rows::Train {
                        pool: PoolPaths {
                            report,
                            agreed_rows,
                        },
                        exclusions,
                    }),
                    _ => Err(
                        "a train export needs --pool-report, --agreed-rows and --exclusions \
                              (or --synthetic-only)"
                            .to_owned(),
                    ),
                }
            };
            rows.and_then(|rows| {
                let scope = rows.scope();
                let code_commit = repo_commit(&registration)?;
                let s = qd_heads::r1_export::run(&qd_heads::r1_export::Inputs {
                    registration: &registration,
                    tokenizer: &tokenizer,
                    rows,
                    floor_rows: &floor_rows,
                    out: &out,
                    code_commit: &code_commit,
                })?;
                println!(
                    "r1-export ({scope}): {} rows ({} real, {} synthetic, {} excluded); rows.jsonl sha256 {}",
                    s.rows, s.real, s.synthetic, s.excluded, s.rows_sha256
                );
                Ok(())
            })
        }
        #[cfg(target_os = "macos")]
        Cmd::R1AmendmentCheck {
            registration,
            export_manifest,
            prepass_summary,
        } => qd_heads::r1_export::check_amendment_files(
            &registration,
            &export_manifest,
            &prepass_summary,
        )
        .map(|pre| {
            println!(
                "r1-amendment-check: the export and the train pre-pass ran on the pre-amendment \
                 registration {pre}"
            );
        }),
        #[cfg(target_os = "macos")]
        Cmd::R1EvalExport {
            registration,
            tokenizer,
            build_root,
            j2_ledger,
            split,
            exclusions,
            out,
        } => repo_commit(&registration).and_then(|code_commit| {
            let s = qd_heads::r1_export::run_eval(&qd_heads::r1_export::EvalInputs {
                registration: &registration,
                tokenizer: &tokenizer,
                build_root: &build_root,
                j2_ledger: &j2_ledger,
                split: &split,
                exclusions: exclusions.as_deref(),
                out: &out,
                code_commit: &code_commit,
            })?;
            println!(
                "r1-eval-export: {split}: {} rows {:?}; rows.jsonl sha256 {}",
                s.rows, s.by_slot, s.rows_sha256
            );
            Ok(())
        }),
        #[cfg(target_os = "macos")]
        Cmd::R1Check {
            rows,
            j5_rows,
            window,
            tokenizer,
        } => match (j5_rows, window) {
            (Some(j5), None) => qd_heads::r1_export::parity(&rows, &j5, &tokenizer),
            (None, Some(w)) => qd_heads::r1_export::window_divergence(&rows, &w, &tokenizer),
            _ => Err("pass exactly one of --j5-rows and --window".to_owned()),
        }
        .map(|v| println!("{v:#}")),
        #[cfg(target_os = "macos")]
        Cmd::ZeroShotFreeze { build_root, ledger } => qd_heads::run::current_exe_sha256()
            .and_then(|exe| qd_heads::arm_d::freeze(&ledger, &build_root, &exe))
            .map(|_| println!("arm d frozen row written")),
        #[cfg(target_os = "macos")]
        Cmd::BridgeFeatures {
            snapshot,
            build_root,
            ledger,
            prereg,
            ojas_checkout,
            tessl_checkout,
        } => bridge_features(
            &snapshot,
            &build_root,
            &ledger,
            &prereg,
            &ojas_checkout,
            &tessl_checkout,
        ),
        #[cfg(target_os = "macos")]
        Cmd::LetterRows {
            snapshot,
            ledger,
            out,
        } => letter_rows_export(&snapshot, &ledger, &out),
        #[cfg(target_os = "macos")]
        Cmd::Floors {
            build_root,
            ledger,
            prereg,
        } => (|| {
            let repo = prereg
                .parent()
                .and_then(std::path::Path::parent)
                .ok_or("--prereg is not campaign/<file> in a repo")?;
            let code_commit = qd_heads::clean_head(repo)?;
            let exe = qd_heads::run::current_exe_sha256()?;
            let rows = qd_heads::floors::run_val(
                &qd_heads::floors::Inputs {
                    build_root: &build_root,
                    ledger: &ledger,
                    prereg: &prereg,
                },
                &exe,
                &code_commit,
            )?;
            println!(
                "arm a val: wrote {} {} rows; {}",
                rows.len(),
                qd_heads::floors::VAL_KIND,
                qd_heads::floors::REGEX_FLOOR
            );
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::FloorsFreeze { ledger } => qd_heads::run::current_exe_sha256()
            .and_then(|exe| qd_heads::floors::freeze(&ledger, &exe))
            .map(|_| println!("arm a frozen row written")),
        #[cfg(not(target_os = "macos"))]
        Cmd::Floors { .. } | Cmd::FloorsFreeze { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(target_os = "macos")]
        Cmd::HeldoutBridge {
            base,
            snapshot,
            build_root,
            ledger,
            prereg,
            ojas_checkout,
            tessl_checkout,
        } => heldout_bridge(
            &base,
            &snapshot,
            &build_root,
            &ledger,
            &prereg,
            &ojas_checkout,
            &tessl_checkout,
        ),
        #[cfg(target_os = "macos")]
        Cmd::HeadFreeze {
            base,
            arm,
            build_root,
            ledger,
            prereg,
            prove_only,
        } => head_freeze(&base, &arm, &build_root, &ledger, &prereg, prove_only),
        #[cfg(target_os = "macos")]
        Cmd::FloorsProof {
            build_root,
            ledger,
            prereg,
        } => (|| {
            let lines = qd_heads::heldout::ledger_lines(&ledger)?;
            let specs = qd_prep::synth_career::fixture()?;
            let (_, n) = qd_heads::score::arm_a_proof(
                &build_root,
                &prereg,
                &j2_ledger(&ledger),
                &lines,
                &specs,
            )?;
            println!("arm a val proof: {n} slots proved");
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::FreezeManifest { ledger } => (|| {
            let exe = qd_heads::run::current_exe_sha256()?;
            let lines = qd_heads::heldout::ledger_lines(&ledger)?;
            let row = qd_heads::heldout::manifest_row(&lines, &exe)?;
            qd_heads::run::append_row(&ledger, &row)?;
            println!(
                "manifest written: {} frozen rows",
                row["frozen"].as_array().map_or(0, Vec::len)
            );
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::HeldoutFeatures {
            base,
            set,
            snapshot,
            build_root,
            ledger,
            prereg,
            ojas_checkout,
            tessl_checkout,
        } => heldout_features(
            &base,
            &set,
            &snapshot,
            &build_root,
            &ledger,
            &prereg,
            &ojas_checkout,
            &tessl_checkout,
        ),
        #[cfg(target_os = "macos")]
        Cmd::Score {
            arm,
            base,
            set,
            build_root,
            ledger,
            prereg,
        } => score(&arm, base.as_deref(), &set, &build_root, &ledger, &prereg),
        #[cfg(target_os = "macos")]
        Cmd::Decisions {
            build_root,
            ledger,
            prereg,
            defect,
        } => (|| {
            let code_commit = repo_commit(&prereg)?;
            let exe = qd_heads::run::current_exe_sha256()?;
            let row = qd_heads::decisions::run(
                &ledger,
                &build_root,
                &exe,
                &code_commit,
                defect.as_deref(),
            )?;
            println!("decisions: {}", row["verdicts"]);
            println!("size pick overall: {}", row["size_pick_overall"]);
            println!("flags for the owner: {}", row["flags_for_owner"]);
            Ok(())
        })(),
        #[cfg(not(target_os = "macos"))]
        Cmd::ZeroShot { .. }
        | Cmd::J5Export { .. }
        | Cmd::R1Export { .. }
        | Cmd::R1AmendmentCheck { .. }
        | Cmd::R1EvalExport { .. }
        | Cmd::R1Check { .. }
        | Cmd::ZeroShotFreeze { .. }
        | Cmd::BridgeFeatures { .. }
        | Cmd::LetterRows { .. }
        | Cmd::HeldoutBridge { .. }
        | Cmd::HeadFreeze { .. }
        | Cmd::FloorsProof { .. }
        | Cmd::FreezeManifest { .. }
        | Cmd::HeldoutFeatures { .. }
        | Cmd::Decisions { .. }
        | Cmd::Score { .. } => Err("qd-heads runs on macOS only".into()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("qd-heads: {e}");
            ExitCode::from(2)
        }
    }
}
