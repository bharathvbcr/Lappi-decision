//! `qd-mutate` — the command line over [`qd_mutate`].
//!
//! Three subcommands, and each one answers a question the lane actually asks:
//!
//! * `generate` — the pipeline. Reads a JSONL pool, writes a JSONL of labelled examples and a
//!   manifest describing exactly how they came about.
//! * `formatters` — what this machine can actually verify. `cosmetic` labels are only as good as
//!   the formatter that proved them, and on a machine with no `prettier` the TypeScript cosmetic
//!   set is smaller. That is a fact to print before a run, not to discover in a manifest after one.
//! * `one` — mutate a single file and print the result. For looking at what the generator does
//!   without building a pool first.
//!
//! Exit codes are meaningful: `0` for a run that completed, `2` for a usage or I/O failure. A run
//! that completed with zero examples is still `0` — it did what it was asked and the manifest says
//! what it found. A run that could not read its pool is not.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use qd_mutate::generate::{DiffShape, Generator, Options};
use qd_mutate::lang::LangId;
use qd_mutate::manifest::{PoolReport, sha256_hex};
use qd_mutate::pool::{self, PoolRecord};

#[derive(Parser, Debug)]
#[command(
    name = "qd-mutate",
    version,
    about = "Mutation engine: labelled diffs with exact line spans",
    long_about = None
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Mutate a JSONL pool into labelled examples plus a manifest.
    Generate(GenerateArgs),
    /// Report which language formatters resolve on this machine.
    Formatters,
    /// Mutate one source file and print the examples as JSONL.
    One(OneArgs),
    /// Compose a corpus's examples into PR-shaped multi-file rows (`qd_mutate::compose`).
    Compose(ComposeArgs),
}

#[derive(clap::Args, Debug)]
struct ComposeArgs {
    /// The corpus the needles and clean examples come from: a directory holding `examples.jsonl`
    /// and the `manifest.json` `generate` wrote.
    #[arg(long)]
    corpus: PathBuf,
    /// The pool that corpus was generated from; its sha256 must match the corpus manifest's.
    #[arg(long)]
    pool: PathBuf,
    /// Every pool repo's split, written by `tools/compose_split_map.py`.
    #[arg(long)]
    split_map: PathBuf,
    /// The auxiliary corpus: `generate --clean-permille 0` over the pool `--aux-pool-out` wrote.
    #[arg(long)]
    aux: Option<PathBuf>,
    /// Write the pool the auxiliary corpus is generated from (train and val records the corpus
    /// never mutated) to this path, and stop.
    #[arg(long, conflicts_with_all = ["aux", "census"])]
    aux_pool_out: Option<PathBuf>,
    /// The output directory: `examples.jsonl` and `manifest.json` (or `census.json` alone).
    #[arg(long, required_unless_present = "aux_pool_out")]
    out: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 25_000)]
    train_rows: usize,
    #[arg(long, default_value_t = 1_250)]
    val_rows: usize,
    /// A row's target estimated tokens is uniform over `[min_tokens, max_tokens]`.
    #[arg(long, default_value_t = 850)]
    min_tokens: u32,
    #[arg(long, default_value_t = 7_300)]
    max_tokens: u32,
    /// No row's estimate may exceed this.
    #[arg(long, default_value_t = 7_450)]
    hard_max_tokens: u32,
    #[arg(long, default_value_t = 3)]
    min_files: usize,
    #[arg(long, default_value_t = 48)]
    max_files: usize,
    /// Rows in a thousand composed clean. v3's clean share is 8,449 of 49,953.
    #[arg(long, default_value_t = 169, value_parser = clap::value_parser!(u32).range(0..=1000))]
    clean_permille: u32,
    /// No constituent may carry more than this share of its row's estimate.
    #[arg(long, default_value_t = 400)]
    max_share_permille: u32,
    /// A row's estimate must land within this many permille of its target.
    #[arg(long, default_value_t = 100)]
    tolerance_permille: u32,
    /// The row bound `qd_data.config.DataConfig.max_row_bytes` enforces.
    #[arg(long, default_value_t = 1_048_576)]
    max_row_bytes: usize,
    /// Until every file has this many appearances, no file passes `--soft-max-uses`.
    #[arg(long, default_value_t = 10)]
    floor_uses: u64,
    #[arg(long, default_value_t = 30)]
    soft_max_uses: u64,
    /// No file appears in more rows than this, needle appearance included.
    #[arg(long, default_value_t = 40)]
    max_filler_uses: u64,
    /// Report-only diag rows: half whose needle is a train file seen as a filler in
    /// `--diag-train-corpus`, half whose needle no row holds; fillers from val repos. Refused
    /// with `--train-rows`.
    #[arg(long, default_value_t = 0)]
    diag_rows: usize,
    /// The train composed corpus whose filler counts the diag rows probe.
    #[arg(long, requires = "diag_rows")]
    diag_train_corpus: Option<PathBuf>,
    /// Write only the supply census (`census.json`): no rows are composed.
    #[arg(long)]
    census: bool,
    /// The pool holds single-version records (`qd-prep own-swift`): none carries a
    /// `prior_source`, and each file's own `source` is its pristine rendering, as a whole-file
    /// block. Refused when any record has a `prior_source`, and with `--aux`.
    #[arg(long)]
    single_version_records: bool,
    /// Prepended to every composed row's id, so two composed corpora never share an id. Empty
    /// by default, which writes exactly the ids and manifest it always wrote.
    #[arg(long, default_value = "")]
    id_prefix: String,
}

#[derive(clap::Args, Debug)]
struct GenerateArgs {
    /// JSONL pool. One record per line: id, repo, path, source, and optionally hunks.
    #[arg(long)]
    pool: PathBuf,
    /// Where to write the examples, as JSONL.
    #[arg(long)]
    out: PathBuf,
    /// Where to write the manifest, as JSON.
    #[arg(long)]
    manifest: PathBuf,
    /// The seed every choice in the run comes from. Recorded in the manifest; the same seed over
    /// the same pool produces byte-identical output.
    #[arg(long)]
    seed: u64,
    /// Records in a thousand emitted `clean` rather than mutated.
    #[arg(long, default_value_t = 200, value_parser = clap::value_parser!(u32).range(0..=1000))]
    clean_permille: u32,
    /// Restrict to these languages. Repeatable; the default is all five.
    #[arg(long, value_parser = parse_language)]
    language: Vec<LangId>,
    /// Stop after this many examples.
    #[arg(long)]
    limit: Option<usize>,
    /// Examples one file may contribute.
    #[arg(long, default_value_t = qd_mutate::generate::MAX_EXAMPLES_PER_FILE)]
    max_per_file: usize,
    /// Rows one function (one `cluster_key`) may contribute per label class; the clean twin is its
    /// own class. Required, no default. The v6 build passes 2 (Fable Q3, 2026-10-18; recorded in
    /// `data/decisions/v6-allocation.json`). The manifest's `function_cap` carries the rows per
    /// key before and after, and the rows dropped per class.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    max_per_function: u64,
    /// Print the coverage table to stderr when the run finishes.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    report: bool,
    /// Emit the v2 diff shape: every diff one hunk, and a mutated example diffed from the
    /// post-image rather than the pre-image. Without it, diffs come from the pre-image and split
    /// into one hunk per cluster of changes. Recorded in the manifest as `diff.renderer`.
    #[arg(long)]
    single_hunk: bool,
    /// Prepended to every example's id (`pool_id` is untouched), so two corpora generated from
    /// one pool never share an id. Empty by default, which writes exactly the ids it always wrote.
    #[arg(long, default_value = "")]
    id_prefix: String,
}

#[derive(clap::Args, Debug)]
struct OneArgs {
    /// The source file to mutate.
    #[arg(long)]
    path: PathBuf,
    /// Override the language the extension implies.
    #[arg(long, value_parser = parse_language)]
    language: Option<LangId>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Examples to emit from this file.
    #[arg(long, default_value_t = 8)]
    limit: usize,
}

fn parse_language(raw: &str) -> Result<LangId, String> {
    LangId::parse(raw).ok_or_else(|| {
        let known: Vec<&str> = LangId::ALL.iter().map(|l| l.as_str()).collect();
        format!("unknown language {raw:?}; known: {}", known.join(", "))
    })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Generate(args) => generate(args),
        Command::Formatters => formatters(),
        Command::One(args) => one(args),
        Command::Compose(args) => compose(args),
    }
}

fn compose(args: ComposeArgs) -> Result<()> {
    use qd_mutate::compose;
    if args.single_version_records && args.aux_pool_out.is_some() {
        bail!(
            "--single-version-records does not combine with --aux-pool-out: the auxiliary pool \
             is built from records that have a prior_source, and a single-version pool has none"
        );
    }
    let inputs = compose::load(
        &args.corpus,
        &args.pool,
        &args.split_map,
        args.aux.as_deref(),
    )?;
    if let Some(path) = &args.aux_pool_out {
        if path.exists() {
            bail!(
                "{} already exists; refusing to overwrite it",
                path.display()
            );
        }
        let (jsonl, records) = compose::aux_pool(&inputs)?;
        write_atomically(path, jsonl.as_bytes())?;
        println!(
            "aux pool {}: {} records sha256 {}",
            path.display(),
            records.len(),
            sha256_hex(jsonl.as_bytes())
        );
        return Ok(());
    }
    let out = args.out.context("--out is required to compose")?;
    let record_mode = if args.single_version_records {
        compose::RecordMode::SingleVersion
    } else {
        compose::RecordMode::Commit
    };
    let prepared = compose::prepare_with(&inputs, record_mode)?;
    drop(inputs);
    if args.census {
        let report = serde_json::json!({
            "schema": "qd-compose-census/v1",
            "base_corpus": prepared.base,
            "aux_corpus": prepared.aux,
            "pool": prepared.pool_ref,
            "split_map": prepared.split_map_ref,
            "prepare_refusals": prepared.refusals,
            "heldout_skipped": prepared.heldout_skipped,
            "clean_diff_parity_checked": prepared.parity_checked,
            "token_estimate_tokens_per_piece": compose::TOKENS_PER_PIECE,
            "splits": compose::census(&prepared),
        });
        let text = serde_json::to_string_pretty(&report).context("serialising the census")?;
        write_atomically(&out.join("census.json"), text.as_bytes())?;
        println!("{text}");
        return Ok(());
    }
    let options = compose::Options {
        seed: args.seed,
        train_rows: args.train_rows,
        val_rows: args.val_rows,
        min_tokens: args.min_tokens,
        max_tokens: args.max_tokens,
        hard_max_tokens: args.hard_max_tokens,
        min_files: args.min_files,
        max_files: args.max_files,
        clean_permille: args.clean_permille,
        max_share_permille: args.max_share_permille,
        tolerance_permille: args.tolerance_permille,
        max_row_bytes: args.max_row_bytes,
        floor_uses: args.floor_uses,
        soft_max_uses: args.soft_max_uses,
        max_filler_uses: args.max_filler_uses,
        diag_rows: args.diag_rows,
        id_prefix: args.id_prefix.clone(),
    };
    let diag_train = args
        .diag_train_corpus
        .as_deref()
        .map(compose::load_composed)
        .transpose()?;
    let composed = compose::compose(&prepared, &options, diag_train.as_ref())?;
    let (jsonl, digest) = composed.to_jsonl().context("serialising the rows")?;
    if digest != composed.manifest.examples_sha256 {
        bail!(
            "the rows serialised to {digest}, the manifest recorded {}",
            composed.manifest.examples_sha256
        );
    }
    write_atomically(&out.join("examples.jsonl"), jsonl.as_bytes())?;
    let manifest =
        serde_json::to_string_pretty(&composed.manifest).context("serialising the manifest")?;
    write_atomically(&out.join("manifest.json"), manifest.as_bytes())?;
    println!("examples {} sha256 {digest}", composed.rows.len());
    Ok(())
}

fn generate(args: GenerateArgs) -> Result<()> {
    let bytes = std::fs::read(&args.pool)
        .with_context(|| format!("reading the pool at {}", args.pool.display()))?;
    let (records, screened_refused) = pool::read_jsonl_screened(bytes.as_slice())
        .with_context(|| format!("parsing the pool at {}", args.pool.display()))?;
    if !screened_refused.is_empty() {
        eprintln!("code_screen: refused pool records before mutation: {screened_refused:?}");
    }

    let report = PoolReport {
        path: args.pool.display().to_string(),
        sha256: sha256_hex(&bytes),
        records: records.len() as u64,
        by_language: pool::language_census(&records),
    };

    let generator = Generator::new(Options {
        seed: args.seed,
        clean_permille: args.clean_permille,
        languages: args.language,
        limit: args.limit,
        max_examples_per_file: args.max_per_file,
        max_per_function: usize::try_from(args.max_per_function)
            .context("--max-per-function does not fit this platform's usize")?,
        diff_shape: if args.single_hunk {
            DiffShape::SingleHunk
        } else {
            DiffShape::MultiHunk
        },
    });
    let mut run = generator.run(&records, report);
    if args.id_prefix.len() > 64
        || args
            .id_prefix
            .chars()
            .any(|c| c.is_control() || c.is_whitespace())
    {
        bail!(
            "id prefix {:?} is longer than 64 bytes or holds whitespace or a control character",
            args.id_prefix
        );
    }
    for example in &mut run.examples {
        example.id.insert_str(0, &args.id_prefix);
    }

    let (jsonl, digest) = run.to_jsonl().context("serialising the examples")?;
    run.manifest.examples_sha256 = digest.clone();
    write_atomically(&args.out, jsonl.as_bytes())
        .with_context(|| format!("writing {}", args.out.display()))?;

    let manifest_json =
        serde_json::to_string_pretty(&run.manifest).context("serialising the manifest")?;
    write_atomically(&args.manifest, manifest_json.as_bytes())
        .with_context(|| format!("writing {}", args.manifest.display()))?;

    if args.report {
        eprint!("{}", run.manifest.coverage_table());
    }
    // The two numbers a caller most needs, on stdout, where a script can read them.
    println!("examples {} sha256 {}", run.examples.len(), digest);
    // Not a failure — a run that found nothing still ran — but it must not pass unremarked.
    if run.examples.is_empty() {
        eprintln!(
            "warning: no examples were emitted; see the refusal histogram in {}",
            args.manifest.display()
        );
    }
    if run.manifest.totals.span_disagreements > 0 {
        eprintln!(
            "warning: {} example(s) dropped on span disagreement — the mutator's bookkeeping and \
             the textual differ have drifted apart",
            run.manifest.totals.span_disagreements
        );
    }
    Ok(())
}

fn formatters() -> Result<()> {
    for (id, availability) in qd_mutate::fmt::probe_all() {
        let language = qd_mutate::lang::for_id(id);
        let declared = language
            .formatter()
            .map(|f| {
                let via = if f.via_xcrun { " (via xcrun)" } else { "" };
                format!("{}{via}", f.program)
            })
            .unwrap_or_else(|| "none declared".to_string());
        let resolved = match &availability {
            qd_mutate::fmt::Availability::Found { path, .. } => path.clone(),
            qd_mutate::fmt::Availability::NotFound { detail, .. } => format!("NOT FOUND: {detail}"),
            qd_mutate::fmt::Availability::Unusable { path, detail, .. } => {
                format!("UNUSABLE at {path}: {detail}")
            }
            qd_mutate::fmt::Availability::NotDeclared => "-".to_string(),
        };
        let mut restricted: Vec<&str> = if availability.is_usable() {
            Vec::new()
        } else {
            qd_mutate::ops::OpId::ALL
                .into_iter()
                .filter(|o| o.requires_formatter())
                .map(|o| o.as_str())
                .collect()
        };
        // The language axis belongs here too. This command is the one a human runs to ask "what
        // can this machine verify", and answering only about formatters would let a reader take
        // `cosmetic.reorder_imports`'s absence from the list as "available" when it is refused for
        // the language on every machine.
        let language_restriction = language.import_order_is_semantic();
        if language_restriction.is_some() {
            restricted.push(qd_mutate::ops::OpId::CosmeticReorderImports.as_str());
        }
        println!(
            "{:<11} {:<24} {:<10} {}",
            id.as_str(),
            declared,
            availability.key(),
            resolved
        );
        if !restricted.is_empty() {
            println!("{:<11} restricted: {}", "", restricted.join(", "));
        }
        if let Some(why) = language_restriction {
            println!("{:<11}   cosmetic.reorder_imports: {why}", "");
        }
    }
    Ok(())
}

fn one(args: OneArgs) -> Result<()> {
    let source = std::fs::read_to_string(&args.path)
        .with_context(|| format!("reading {}", args.path.display()))?;
    let path = args.path.display().to_string();
    let language = match args.language.or_else(|| pool::language_from_path(&path)) {
        Some(l) => l,
        None => bail!(
            "cannot tell what language {path} is; pass --language (one of {})",
            LangId::ALL
                .iter()
                .map(|l| l.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };

    let record = PoolRecord {
        id: path.clone(),
        repo: "local".to_string(),
        path: path.clone(),
        language: Some(language),
        source,
        hunks: None,
        // A single file handed to `inspect` has no prior version, exactly as it has no hunks.
        prior_source: None,
    };
    let generator = Generator::new(Options {
        seed: args.seed,
        // Never clean: the point of this subcommand is to look at a mutation.
        clean_permille: 0,
        languages: vec![language],
        limit: Some(args.limit),
        max_examples_per_file: args.limit,
        // One lone file, never capped: `inspect` is for looking at mutations.
        max_per_function: usize::MAX,
        // A lone file has no pre-image, so either shape diffs it against its own post-image.
        diff_shape: DiffShape::default(),
    });
    let run = generator.run(
        std::slice::from_ref(&record),
        PoolReport {
            path,
            sha256: String::new(),
            records: 1,
            by_language: std::collections::BTreeMap::new(),
        },
    );
    let (jsonl, _) = run.to_jsonl().context("serialising the examples")?;
    print!("{jsonl}");
    eprint!("{}", run.manifest.coverage_table());
    Ok(())
}

/// Write via a sibling temporary and rename.
///
/// A half-written examples file that a later stage reads as complete is a data snapshot whose hash
/// nobody can reproduce. The rename is atomic within a filesystem, and the temporary is a sibling
/// so it is on the same one.
fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".qd-mutate.partial");
    let temporary = PathBuf::from(temporary);
    {
        let mut file = std::fs::File::create(&temporary)
            .with_context(|| format!("creating {}", temporary.display()))?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&temporary, path)
        .with_context(|| format!("renaming {} into place", temporary.display()))?;
    Ok(())
}
