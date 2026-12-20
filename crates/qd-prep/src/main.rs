//! `qd-prep` -- data-preparation loops the Python pipeline hands to Rust.
//!
//! Every subcommand reads one request file and writes one reply file, atomically: the reply
//! appears whole or not at all. Any refusal exits non-zero with the reason on stderr and writes
//! nothing.
//!
//! - `qd-prep minhash --input IN --output OUT`: a `QDPMHIN1` request (see `qd_prep::wire`) ->
//!   `QDPMHOK1` signatures.
//! - `qd-prep ngrams --input IN --output OUT`: a `QDPNGIN1` request (see `qd_prep::linwire`) ->
//!   the `QDPNGOK1` hashed n-gram rows, as `CharNGramHasher.transform` builds them.
//! - `qd-prep linfit --input IN --output OUT`: a `QDPLFIN1` request -> the `QDPLFOK1` fit, as
//!   `LinearBaseline.fit` makes it, with the evaluation rows' logits.
//! - `qd-prep lsh --input IN --output OUT`: a `QDPLSIN1` request (see `qd_prep::lsh`) -> the
//!   `QDPLSOK1` banded-LSH candidate pairs, as `qd_data.minhash.candidate_pairs` finds them; a
//!   `QDPLSIN3` request -> the `QDPLSOK2` candidate count and crossing pairs only.
//! - `qd-prep containment --input IN --out-dir DIR`: a `QDPCTIN1` request (see
//!   `qd_prep::containment`) -> `DIR/{pairs.tsv, exclusions.txt, attestation.json}`, the
//!   complete word n-gram containment pair list `qd_train.replay.decontaminate` defines.
//! - `qd-prep decisions --config C --fetch-record R --decider-dir D --target NAME=FILE ...
//!   --out-dir DIR [--survey]`: the v5 general-decision pool (see `qd_prep::decisions`) ->
//!   `DIR/{examples.jsonl, manifest.json, containment/}`, or `texts.jsonl` with `--survey`.
//! - `qd-prep dedupe --input IN --output OUT`: a `QDPDDIN2` request (see `qd_prep::dedupe`) ->
//!   `QDPDDOK2`, the near-duplicate clusters and survivors `qd_data.dedupe.dedupe` finds.
//! - `qd-prep own-repos --code-root ROOT --out FILE`: the human's own repositories, admitted
//!   and split by the v6 holdout rule (see `qd_prep::own_repos`), written before any commit is
//!   read.
//! - `qd-prep own-swift --manifest M --out-dir DIR`: the Swift files of the manifest's train
//!   repositories at their pinned heads (see `qd_prep::own_swift`) -> `DIR/{pool.jsonl,
//!   manifest.json}`, the pool `qd-mutate generate` reads.
//! - `qd-prep natural-bugs --manifest M --cutoff YYYY-MM-DD --cutoff-basis TEXT --v5-files F
//!   --out-dir DIR`: single-statement fix commits from the manifest's held-out repositories
//!   (see `qd_prep::natural_bugs`) -> `DIR/{natural-bugs.jsonl, report.json}`; `DIR` must carry
//!   a held-out path marker.
//! - `qd-prep spancheck --input IN --output OUT`: a `QDPSCIN1` request (see
//!   `qd_prep::spancheck`) -> `QDPSCOK1`, each span sequence's line-start candidates, gold
//!   positions or the refusal, as `qd_train.shards._span_token_positions` finds them before it
//!   decodes.
//! - `qd-prep screen --input IN --output OUT`: a `QDPSRN01` request (see `qd_prep::code_screen`)
//!   -> `QDPSOK01`, deterministic per-record secret and PII refusal verdicts for Python pipelines.
//! - `qd-prep synth --config C [--target NAME=FILE ...] --out-dir DIR`: decision rows
//!   synthesised by rule for the email sorter, Jarvis, tool selection or Vani's job-posting triage
//!   (see `qd_prep::synth`) ->
//!   `DIR/{examples.jsonl, manifest.json, containment/}`, the pool shape `decisions` writes.
//! - `qd-prep commit-type --manifest M --out-dir DIR`: `gitpulse.commit_type` rows from the
//!   manifest's train repositories' commit history (see `qd_prep::commit_type`) ->
//!   `DIR/{examples.jsonl, manifest.json}`, the pool shape `decisions` writes.
//! - `qd-prep posting-door-build --postings P --out SIGNATURES`: Vani's owner-labelled postings
//!   signed into the held-out content door's file (see `qd_prep::posting_door`); `--out` must
//!   carry a held-out path marker.
//! - `qd-prep vani-pool --pairs P --signatures SIGNATURES --out-dir DIR`: real Vani teacher
//!   readings as `vani-agreed` rows (see `qd_prep::vani_pool`) ->
//!   `DIR/{rows.jsonl, refusals.jsonl, report.json}`.
//! - `qd-prep job-split --snapshot S --freeze F --labels L --out-dir HDIR`: the job model's
//!   placements before any reading is joined: the held-out door built from the owner's labels,
//!   every posting placed through `admit_train`, the version door, and the closure report with
//!   its stop conditions (see `qd_prep::job_pairs`) -> `HDIR/{signatures.json,
//!   placements.jsonl, report.json}`; `HDIR` must carry a held-out marker.
//! - `qd-prep job-pairs --snapshot S --freeze F --prereg J1 --jd-fixture FX --teacher-store T
//!   --retriage-store R --split-dir HDIR --batches B --b1-keys K --out-dir DIR
//!   --heldout-out-dir HDIR2`: one line per key, readings admitted and paired by J1 and its J2
//!   amendment, refused while the split report names a stop no owner ruling in the
//!   pre-registration accepts -> `DIR/{train,val}.jsonl`,
//!   `HDIR2/{test_time,test_employer,heldout_owner}.jsonl`, each with a `kb_match/` beside.
//! - `qd-prep job-pool --pairs-dir DIR --pairs-report-sha256 H --split-dir HDIR
//!   --split-report-sha256 H2 --out-dir OUT`: the
//!   job model's train lines (jd only) as per-(posting, slot) rows through the vani-pool gates
//!   (see `qd_prep::job_pool`) -> `OUT/{agreed,sonnet_single,d1_single}/{rows.jsonl,
//!   refusals.jsonl}` and `OUT/report.json`, counts only.
//! - `qd-prep job-decidability --heldout-pairs-dir HDIR --heldout-report-sha256 H --out-dir HDIR2`:
//!   Sonnet-reference counts per cell, slot and option on the held-out lines, and each headline
//!   class declared decidable or not (see `qd_prep::job_decidability`) -> `HDIR2/report.json`;
//!   `HDIR2` must carry a held-out marker.
//! - `qd-prep job-heldout-redaction --pairs-dir DIR --pairs-report-sha256 H --heldout-pairs-dir
//!   HDIR --heldout-report-sha256 H2 --out-dir HDIR2`: per cell, the val and held-out jd lines
//!   the pools' own screens would have changed or refused, counts only (see
//!   `qd_prep::job_heldout_redaction`) -> `HDIR2/report.json`; `HDIR2` must carry a held-out
//!   marker.
//! - `qd-prep job-dedupe-audit --snapshot S --freeze F --split-dir HDIR --out-dir HDIR2`: the
//!   frozen split's repost closure re-run (it must reproduce the placements) beside exact and
//!   boilerplate-free variants, and the pre-registered blind audit draw (see
//!   `qd_prep::job_dedupe_audit`) -> `HDIR2/{report.json, audit_*_pairs.jsonl,
//!   audit_*_key.jsonl}`; `HDIR2` must carry a held-out marker.
//! - `qd-prep convert --config C --view-record VR --pool NAME [--licence-cache F] --out-dir DIR`:
//!   one downloaded v6 dataset as a decision pool (see `qd_prep::convert`), the same pool shape
//!   `decisions` writes; `swe-rebench-filter` and `injections` write a view and a corpus.
//! - `qd-prep shards --prepass DIR --manifest M --repo-root R --answer-ids ID,...x17
//!   --vocab-size N --out DIR --corpus-rev REV --exclusions-sha256 HEX --qd-data DIR`: a
//!   `qd-window-rows` pre-pass written as a choice shard set through `qd_train::shard_writer` (see
//!   `qd_prep::window_shards`); `DIR` must not exist, and appears whole or not at all. The
//!   manifest's `content_hash` must be each row's `rows.jsonl` line digest.
//! - `qd-prep shards-manifest --prepass DIR --rows-manifest F --repo-root R --out M`: the
//!   door-format training manifest for a registration-1 pre-pass and the rows export it read
//!   (see `qd_prep::window_manifest`); `M` must not exist, and is written only once the door
//!   opens it.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use qd_prep::{code_screen, containment, decisions, dedupe, linwire, lsh, spancheck, wire};
use qd_prep::{natural_bugs, own_repos, own_swift};

/// Threads are bounded whatever the host reports.
const MAX_THREADS: usize = 256;

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Data-preparation loops ported out of the Python pipeline"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

/// The arguments every subcommand takes.
#[derive(clap::Args, Debug)]
struct Io {
    /// The request file.
    #[arg(long)]
    input: PathBuf,
    /// Where to write the reply; refused if it exists.
    #[arg(long)]
    output: PathBuf,
    /// Worker threads; default every core the host reports, at most 256. The result does not
    /// depend on it.
    #[arg(long)]
    threads: Option<usize>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// MinHash signatures of shingle sets, as qd_data.minhash.MinHasher.signature computes them.
    Minhash(Io),
    /// Hashed char n-gram rows, as qd_train.baseline.CharNGramHasher.transform builds them.
    Ngrams(Io),
    /// The FT linear control's fit, as qd_train.baseline.LinearBaseline.fit makes it.
    Linfit(Io),
    /// Banded-LSH candidate pairs, as qd_data.minhash.candidate_pairs finds them.
    Lsh(Io),
    /// Word n-gram containment with the complete pair list, as qd_train.replay.decontaminate
    /// defines it; writes pairs.tsv, exclusions.txt and attestation.json into --out-dir.
    Containment(DirIo),
    /// The v5 general-decision pool: six typed-decision sources, decontaminated against the
    /// external targets, split by group and capped by one table.
    Decisions(DecisionsIo),
    /// The decision pool's cap refresh between two surveys: every all-admitted stratum's cap
    /// becomes its new train availability, the rest are kept (`decisions::refresh_train_caps`).
    DecisionCaps(DecisionCapsIo),
    /// Near-duplicate clusters and survivors (MinHash + exact-content) with optional external
    /// conflict quarantine JSONL output (`qd_prep::dedupe`).
    Dedupe(DedupeIo),
    /// The human's own repositories under a code root, admitted and split by the v6 holdout
    /// rule; the manifest every own-repo family reads before it reads a commit.
    OwnRepos(OwnReposIo),
    /// The Swift files of an own-repos manifest's train repositories at their pinned heads,
    /// as the pool `qd-mutate generate` reads (R3 of the v6 data-design ruling); held-out
    /// repositories are never read.
    OwnSwift(OwnSwiftIo),
    /// Single-statement bug-fix commits from an own-repos manifest's held-out repositories:
    /// a held-out evaluation set, never training data.
    NaturalBugs(NaturalBugsIo),
    /// Span sequences' line starts and gold projected onto token positions, as
    /// qd_train.shards._span_token_positions does before its decode check.
    Spancheck(Io),
    /// Batched reject-on-match secret and PII screening (`QDPSRN01` -> `QDPSOK01`), the single
    /// Rust screening boundary for Python ingestion and shard pipelines (`qd_prep::code_screen`).
    Screen(Io),
    /// Decision rows synthesised by rule for callers with no usable real data (the email
    /// sorter, Jarvis, tool selection), split by template, leak-checked and decontaminated
    /// (`qd_prep::synth`).
    Synth(SynthIo),
    /// A downloaded v6 dataset made into a decision pool, licence-filtered and decontaminated
    /// (`qd_prep::convert`), or SWE-rebench's filtered view, or the injection-text corpus.
    Convert(ConvertIo),
    /// `gitpulse.commit_type` rows from the own-repos manifest's train repositories' commit
    /// history (`qd_prep::commit_type`); GitPulse itself is refused as a producer.
    CommitType(CommitTypeIo),
    /// The one v6 cap table: every candidate pool (`convert`, `synth`) and v5's as-built pool
    /// in, one applied pool out (`qd_prep::allocate`).
    Allocate(AllocateIo),
    /// Sign the owner-labelled postings Vani exports into the held-out content door's signature
    /// file (`qd_prep::posting_door`).
    PostingDoorBuild(PostingDoorBuildIo),
    /// Real Vani teacher readings as training rows: two teachers agree, no row near a held-out
    /// posting, no email, phone number or name left (`qd_prep::vani_pool`).
    VaniPool(VaniPoolIo),
    /// The job model's placements, before any reading is joined: the held-out door, every
    /// posting through `admit_train`, the version door and the closure report
    /// (`qd_prep::job_pairs::run_split`).
    JobSplit(JobSplitIo),
    /// Held-out repost cluster ids for the step 11 bootstrap
    /// (`amendment_2026_11_15_j4_step_11.clusters`): re-runs `job-split`'s closure and writes ids
    /// only if the frozen placements are reproduced byte for byte (`qd_prep::job_pairs::run_clusters`).
    JobClusters(JobClustersIo),
    /// The job model's lines: Vani readings admitted and paired by J1 and its J2 amendment,
    /// placed by `job-split` (`qd_prep::job_pairs::run`).
    JobPairs(JobPairsIo),
    /// The job model's train lines as per-(posting, slot) rows through the vani-pool gates:
    /// the agreed pool and the Sonnet- and d1-single pools (`qd_prep::job_pool::run`).
    JobPool(JobPoolIo),
    /// The job model's decidability step: Sonnet-reference counts per cell and each headline
    /// class declared decidable or not (`qd_prep::job_decidability::run`).
    JobDecidability(JobDecidabilityIo),
    /// The held-out redaction count: per cell, the val and held-out jd lines the pools' own
    /// screens would have changed or refused (`qd_prep::job_heldout_redaction::run`).
    JobHeldoutRedaction(JobHeldoutRedactionIo),
    /// The J4 synthetic floor: the career generator at the smallest rows_per_template where
    /// every (slot, class) cell holds the config's distinct minimum (`qd_prep::job_floor::run`).
    JobFloor(JobFloorIo),
    /// Why the job split's repost closure emptied train: the frozen rule re-run beside exact
    /// and boilerplate-free variants (`qd_prep::job_dedupe_audit::run`).
    JobDedupeAudit(JobDedupeAuditIo),
    /// A shard set from lane T's context-window pre-pass (`qd_prep::window_shards`): the
    /// pre-pass ids plus each gold letter's id, written through `qd_train::shard_writer`.
    Shards(ShardsIo),
    /// The door-format training manifest for a registration-1 pre-pass
    /// (`qd_prep::window_manifest`), which `shards` binds by row id and content.
    ShardsManifest(ShardsManifestIo),
    /// Deterministic TSSB-3M natural-bug held-out builder with fixed scoring protocol
    /// (`tssb-scoring/v1`) and deterministic SHA-256 verification (`qd_prep::tssb_heldout`).
    TssbHeldout(TssbHeldoutIo),
    /// Pre-registered Zenodo TSSB-3M natural-bug held-out builder (`qd_prep::tssb3m`).
    #[command(name = "tssb-3m")]
    Tssb3m(Tssb3mIo),
}

/// `qd-prep tssb-heldout`'s inputs.
#[derive(clap::Args, Debug)]
struct TssbHeldoutIo {
    /// Input TSSB-3M archive (`.zip`, `.jsonl.gz`, or `.jsonl`).
    #[arg(long)]
    input: PathBuf,
    /// Required 64-char SHA-256 hex digest of `--input` (all-zero placeholders are refused).
    #[arg(long)]
    input_sha256: String,
    /// GitHub repository licence cache JSONL (`csn_licences.py` format).
    #[arg(long)]
    licence_cache: PathBuf,
    /// Required 64-char SHA-256 hex digest of `--licence-cache`.
    #[arg(long)]
    licence_cache_sha256: String,
    /// Optional newline-delimited list of training repositories to exclude in step 4.
    #[arg(long)]
    train_repos: Option<PathBuf>,
    /// Optional JSONL of `{"id", "text"}` training rows for step 4 word 8-gram decontamination.
    #[arg(long)]
    train_texts: Option<PathBuf>,
    /// Deterministic selection seed (default 20261006).
    #[arg(long, default_value_t = qd_prep::tssb_heldout::DEFAULT_SEED)]
    seed: u64,
    /// Maximum surviving projects to emit (default 500; filters are never relaxed).
    #[arg(long, default_value_t = qd_prep::tssb_heldout::DEFAULT_MAX_ROWS)]
    max_rows: usize,
    /// Output directory; must carry a held-out path marker (`heldout`, `held_out`, `held-out`).
    #[arg(long)]
    out_dir: PathBuf,
}

/// `qd-prep tssb-3m`'s inputs.
#[derive(clap::Args, Debug)]
struct Tssb3mIo {
    /// Path to `tssb_data_3M.zip`, a directory of `.jsonl`/`.jsonl.gz` files, or a single file.
    #[arg(long)]
    input: PathBuf,
    /// `csn_licences.py`-style licence cache JSON.
    #[arg(long)]
    licence_cache: PathBuf,
    /// Train repository list file(s) for step-4 repo decontamination; repeatable.
    #[arg(long = "train-repos")]
    train_repos: Vec<PathBuf>,
    /// Train text JSONL file(s) for step-4 word 8-gram decontamination; repeatable.
    #[arg(long = "train-texts")]
    train_texts: Vec<PathBuf>,
    /// Output directory; MUST carry a held-out path marker (`heldout`, `held_out`, or `held-out`).
    #[arg(long)]
    out_dir: PathBuf,
    /// Selection hash seed (default 20261006).
    #[arg(long, default_value_t = qd_prep::tssb3m::DEFAULT_SEED)]
    seed: u64,
    /// Maximum surviving projects (default 500).
    #[arg(long, default_value_t = qd_prep::tssb3m::DEFAULT_MAX_PROJECTS)]
    max_projects: usize,
}

/// `qd-prep shards-manifest`' inputs. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct ShardsManifestIo {
    /// The pre-pass output directory (`rows.jsonl`, `window.jsonl`, `summary.json`).
    #[arg(long)]
    prepass: PathBuf,
    /// The rows export's `manifest.json` (`qd-heads r1-export`), whose `rows.jsonl` the
    /// pre-pass read.
    #[arg(long)]
    rows_manifest: PathBuf,
    /// Anchor for the door's relative held-out roots (the repository root).
    #[arg(long)]
    repo_root: PathBuf,
    /// The manifest file to create.
    #[arg(long)]
    out: PathBuf,
}

/// `qd-prep job-floor`'s inputs. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct JobFloorIo {
    /// The floor config (`data/synth/career-floor-j4-2026-11-14.json`).
    #[arg(long)]
    config: PathBuf,
    /// The sha256 the config must hash to (the floor amendment's).
    #[arg(long)]
    config_sha256: String,
    /// `job-split`'s output directory; its `signatures.json` is the held-out posting door.
    #[arg(long)]
    split_dir: PathBuf,
    /// The sha256 the split `report.json` must hash to.
    #[arg(long)]
    split_report_sha256: String,
    /// The directory to create.
    #[arg(long)]
    out_dir: PathBuf,
}

/// `qd-prep shards`' inputs. Every pin the writer cannot derive is named here; none is guessed.
#[derive(clap::Args, Debug)]
struct ShardsIo {
    /// The pre-pass output directory (`rows.jsonl`, `window.jsonl`, `summary.json`).
    #[arg(long)]
    prepass: PathBuf,
    /// The training manifest the set is bound to; opened through the rule-3 door.
    #[arg(long)]
    manifest: PathBuf,
    /// Anchor for the door's relative held-out roots (the repository root).
    #[arg(long)]
    repo_root: PathBuf,
    /// The 17 D17 answer ids, comma-separated: sixteen letters then noul.
    #[arg(long)]
    answer_ids: String,
    /// The tokenizer's vocabulary size: the identity remap covers it.
    #[arg(long)]
    vocab_size: u64,
    /// The shard directory to create.
    #[arg(long)]
    out: PathBuf,
    /// The `qd_data` directory whose shard-content modules are fingerprinted into the header.
    /// Required: every family this command writes is a registration-1 family.
    #[arg(long)]
    qd_data: PathBuf,
    /// The revision the rows were read at. Required, as above.
    #[arg(long)]
    corpus_rev: String,
    /// sha256 of the exclusion list the rows passed through. Required, as above.
    #[arg(long)]
    exclusions_sha256: String,
    /// Model architecture family contract (`hybrid_gdn` or `dense`). Required on v7 shards.
    #[arg(long)]
    model_architecture: String,
    /// Admit a manifest whose snapshot status is not_run, deliberately.
    #[arg(long)]
    allow_not_run_snapshot: bool,
}

/// `qd-prep job-heldout-redaction`'s inputs. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct JobHeldoutRedactionIo {
    /// `job-pairs`' main output directory (its `val.jsonl`).
    #[arg(long)]
    pairs_dir: PathBuf,
    /// The sha256 its `report.json` must hash to (the `job-model-j2-pairs` ledger row's).
    #[arg(long)]
    pairs_report_sha256: String,
    /// `job-pairs`' held-out output directory.
    #[arg(long)]
    heldout_pairs_dir: PathBuf,
    /// The sha256 its `report.json` must hash to.
    #[arg(long)]
    heldout_report_sha256: String,
    /// The directory to create; refused unless it carries a held-out marker.
    #[arg(long)]
    out_dir: PathBuf,
}

/// `qd-prep job-decidability`'s inputs. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct JobDecidabilityIo {
    /// `job-pairs`' held-out output directory.
    #[arg(long)]
    heldout_pairs_dir: PathBuf,
    /// The sha256 its `report.json` must hash to (the `job-model-j2-pairs` ledger row's).
    #[arg(long)]
    heldout_report_sha256: String,
    /// The directory to create; refused unless it carries a held-out marker.
    #[arg(long)]
    out_dir: PathBuf,
}

/// `qd-prep job-pool`'s inputs. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct JobPoolIo {
    /// `job-pairs`' main output directory; its `train.jsonl` must hash to its `report.json`.
    #[arg(long)]
    pairs_dir: PathBuf,
    /// The sha256 the pairs `report.json` must hash to (the `job-model-j2-pairs` ledger row's).
    #[arg(long)]
    pairs_report_sha256: String,
    /// `job-split`'s output directory; its `signatures.json` is the held-out posting door.
    #[arg(long)]
    split_dir: PathBuf,
    /// The sha256 the split `report.json` must hash to.
    #[arg(long)]
    split_report_sha256: String,
    /// The directory to create; refused if it carries a held-out marker, or exists.
    #[arg(long)]
    out_dir: PathBuf,
    /// Optional slot contract ID (`v1-4slot` or `v2-5slot`); if omitted, inferred from the pairs
    /// report (`v2-5slot` for `lappi-job-preregistration.v2`, otherwise `v1-4slot`).
    #[arg(long)]
    slot_contract: Option<String>,
}

/// `qd-prep job-dedupe-audit`'s inputs. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct JobDedupeAuditIo {
    /// The frozen ledger snapshot; its sha256 and line count must equal the freeze's.
    #[arg(long)]
    snapshot: PathBuf,
    /// `campaign/job-model-split-2026-11-09.json`.
    #[arg(long)]
    freeze: PathBuf,
    /// `job-split`'s output directory; its `report.json` must be the frozen one.
    #[arg(long)]
    split_dir: PathBuf,
    /// The directory to create; refused unless it carries a held-out marker.
    #[arg(long)]
    out_dir: PathBuf,
}

/// Near-duplicate closure and version-door rule for `qd-prep job-split`.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
enum JobSplitDedupeMode {
    /// Boilerplate-aware exact 8-gram rule (`V2_T5`, default).
    #[default]
    #[value(name = "v2-t5")]
    V2T5,
    /// Legacy J2 frozen MinHash rule (`V0`), for reproducing `FROZEN_SPLIT_REPORT_SHA256`.
    #[value(name = "v0")]
    V0,
}

impl From<JobSplitDedupeMode> for qd_prep::job_split::DedupeMode {
    fn from(m: JobSplitDedupeMode) -> Self {
        match m {
            JobSplitDedupeMode::V2T5 => Self::ExactBoilerplateAware,
            JobSplitDedupeMode::V0 => Self::LegacyV0,
        }
    }
}

/// `qd-prep job-split`'s inputs. Every path is required; `--dedupe-mode` defaults to `v2-t5`.
#[derive(clap::Args, Debug)]
struct JobSplitIo {
    /// The frozen ledger snapshot; its sha256 and line count must equal the freeze's.
    #[arg(long)]
    snapshot: PathBuf,
    /// `campaign/job-model-split-2026-11-09.json`.
    #[arg(long)]
    freeze: PathBuf,
    /// A read-only copy of Vani's `eval/labels/labels.jsonl` (dated owner labels).
    #[arg(long)]
    labels: PathBuf,
    /// The directory to create; refused unless it carries a held-out marker.
    #[arg(long)]
    out_dir: PathBuf,
    /// Near-duplicate dedupe mode: `v2-t5` (boilerplate-aware exact 8-gram, default) or `v0`
    /// (legacy J2 MinHash closure for frozen split reproduction).
    #[arg(long, value_enum, default_value_t = JobSplitDedupeMode::V2T5)]
    dedupe_mode: JobSplitDedupeMode,
}

/// `qd-prep job-clusters`' inputs: `job-split`'s three, the frozen split directory, a new
/// held-out output directory. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct JobClustersIo {
    #[arg(long)]
    snapshot: PathBuf,
    #[arg(long)]
    freeze: PathBuf,
    #[arg(long)]
    labels: PathBuf,
    /// The frozen split (`placements.jsonl`, `report.json`) the re-run must reproduce.
    #[arg(long)]
    split_dir: PathBuf,
    #[arg(long)]
    out_dir: PathBuf,
}

/// `qd-prep job-pairs`' inputs. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct JobPairsIo {
    /// The frozen ledger snapshot; its sha256 and line count must equal the freeze's.
    #[arg(long)]
    snapshot: PathBuf,
    /// `campaign/job-model-split-2026-11-09.json`.
    #[arg(long)]
    freeze: PathBuf,
    /// `campaign/job-model-preregistered.json` (J1 and its J2 amendment).
    #[arg(long)]
    prereg: PathBuf,
    /// The jd fixture whose sha256 J1 binds (`fixtures/caller/career-jd-triage-fixture.json`).
    #[arg(long)]
    jd_fixture: PathBuf,
    /// A read-only copy of Vani's `teacher_readings.jsonl`.
    #[arg(long)]
    teacher_store: PathBuf,
    /// A read-only copy of Vani's `retriage/readings.jsonl`.
    #[arg(long)]
    retriage_store: PathBuf,
    /// `job-split`'s output directory.
    #[arg(long)]
    split_dir: PathBuf,
    /// `AUDIT/job-model-2026-11-09/sonnet-audit/batches.json`.
    #[arg(long)]
    batches: PathBuf,
    /// B1's drawn keys, one per line (gitignored).
    #[arg(long)]
    b1_keys: PathBuf,
    /// The train and val directory to create; refused if it carries a held-out marker.
    #[arg(long)]
    out_dir: PathBuf,
    /// The held-out directory to create; refused unless it carries a held-out marker.
    #[arg(long)]
    heldout_out_dir: PathBuf,
}

/// `qd-prep allocate`'s inputs.
#[derive(clap::Args, Debug)]
struct AllocateIo {
    /// The allocation config (`data/decisions/v6-allocation.json`, schema
    /// qd-allocation-config/v1).
    #[arg(long)]
    config: PathBuf,
    /// An input pool, `NAME=DIR`; repeat per pool. Exactly the config's pools, each once.
    #[arg(long = "pool", value_parser = parse_target)]
    pools: Vec<(String, PathBuf)>,
    /// The directory to create; refused if it, or DIR.partial, exists.
    #[arg(long)]
    out: PathBuf,
    /// Worker threads for reading the pools; default every core, at most 256.
    #[arg(long)]
    threads: Option<usize>,
}

/// `qd-prep allocate`: the config and the pools in, the applied pool directory out.
fn run_allocate(io: &AllocateIo) -> Result<String, String> {
    let threads = bounded_threads(io.threads)?;
    let inputs = qd_prep::allocate::Inputs {
        config: io.config.clone(),
        pools: io.pools.clone(),
    };
    qd_prep::allocate::run(&inputs, &io.out, threads)
}

/// `qd-prep synth`'s inputs.
#[derive(clap::Args, Debug)]
struct SynthIo {
    /// The generator config (`data/synth/*.json`, schema qd-synth-config/v1).
    #[arg(long)]
    config: PathBuf,
    /// A decontamination target set, `NAME=FILE` of `{"id", "text"}` JSONL; repeat per set.
    #[arg(long = "target", value_parser = parse_target)]
    targets: Vec<(String, PathBuf)>,
    /// The directory to create; refused if it, or DIR.partial, exists.
    #[arg(long)]
    out_dir: PathBuf,
    /// Worker threads for the containment scan and the leak probe; default every core, at
    /// most 256.
    #[arg(long)]
    threads: Option<usize>,
    /// Write the config's held-out templates (`heldout_templates_per_class`) to --out-dir as
    /// an evaluation set and a target file, instead of the pool. --out-dir must carry a
    /// held-out path marker; no --target is read.
    #[arg(long)]
    emit_heldout: bool,
}

/// `qd-prep dedupe`'s inputs.
#[derive(clap::Args, Debug)]
struct DedupeIo {
    /// The request file (`QDPDDIN2`, `QDPDDIN3`, or `QDPDDIN4`).
    #[arg(long)]
    input: PathBuf,
    /// Where to write the reply (`QDPDDOK2` or `QDPDDOK4`); refused if it exists.
    #[arg(long)]
    output: PathBuf,
    /// Worker threads; default every core the host reports, at most 256. The result does not
    /// depend on it.
    #[arg(long)]
    threads: Option<usize>,
    /// Optional path to write structured JSONL records for every dropped gold-label conflict
    /// group; must lie strictly outside training and evaluation split directories.
    #[arg(long)]
    quarantine: Option<PathBuf>,
}

/// `qd-prep convert`'s inputs.
#[derive(clap::Args, Debug)]
struct ConvertIo {
    /// The conversion config (`data/convert/*.json`, schema qd-convert-config/v1).
    #[arg(long)]
    config: PathBuf,
    /// The view record `view_v6.py` wrote beside the data (schema qd-view-record/v1).
    #[arg(long)]
    view_record: PathBuf,
    /// One of: tools, mnli, scirepeval, csn, swe-rebench-filter, injections.
    #[arg(long)]
    pool: String,
    /// CodeSearchNet's repository licence cache (`csn_licences.py`); `--pool csn` only.
    #[arg(long)]
    licence_cache: Option<PathBuf>,
    /// Optional explicit quarantine JSONL path for `--pool injections` (strictly outside
    /// `--out-dir` and training/evaluation split directories).
    #[arg(long)]
    quarantine_out: Option<PathBuf>,
    /// The directory to create; refused if it, or DIR.partial, exists.
    #[arg(long)]
    out_dir: PathBuf,
    /// Worker threads for the containment scan; default every core, at most 256.
    #[arg(long)]
    threads: Option<usize>,
}

/// `--threads`, bounded: an explicit 0 is refused, the default is every core, at most 256.
fn bounded_threads(threads: Option<usize>) -> Result<usize, String> {
    Ok(match threads {
        Some(0) => return Err("--threads 0 would do nothing".to_string()),
        Some(n) => n,
        None => std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1),
    }
    .min(MAX_THREADS))
}

/// `qd-prep synth`: the config in, the pool directory out.
fn run_synth(io: &SynthIo) -> Result<String, String> {
    if io.emit_heldout {
        if !io.targets.is_empty() {
            return Err("--emit-heldout writes a target set; it reads no --target".into());
        }
        return qd_prep::synth::emit_heldout(&io.config, &io.out_dir);
    }
    let threads = bounded_threads(io.threads)?;
    let inputs = qd_prep::synth::Inputs {
        config: io.config.clone(),
        targets: io.targets.clone(),
    };
    qd_prep::synth::run(&inputs, &io.out_dir, threads)
}

/// `qd-prep convert`: the config, the view record and a pool name in, the directory out.
fn run_convert(io: &ConvertIo) -> Result<String, String> {
    let threads = bounded_threads(io.threads)?;
    let inputs = qd_prep::convert::Inputs {
        config: io.config.clone(),
        view_record: io.view_record.clone(),
        pool: io.pool.clone(),
        licence_cache: io.licence_cache.clone(),
        quarantine_out: io.quarantine_out.clone(),
    };
    qd_prep::convert::run(&inputs, &io.out_dir, threads)
}

/// `qd-prep decision-caps`' inputs.
#[derive(clap::Args, Debug)]
struct DecisionCapsIo {
    /// The allocation config whose `train_caps` are refreshed (read, never written).
    #[arg(long)]
    config: PathBuf,
    /// The `--survey` manifest the current caps were set from.
    #[arg(long)]
    before: PathBuf,
    /// The `--survey` manifest of the new inputs.
    #[arg(long)]
    after: PathBuf,
    /// Where to write `{"train_caps", "moved", inputs' sha256}`; refused if it exists.
    #[arg(long)]
    output: PathBuf,
}

/// `qd-prep decision-caps`: the config and two surveys in, the refreshed caps out.
fn run_decision_caps(io: &DecisionCapsIo) -> Result<String, String> {
    if io.output.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            io.output.display()
        ));
    }
    let read = |p: &PathBuf| {
        let bytes = qd_prep::files::read_bounded(p, qd_prep::files::MAX_RECORD_BYTES, "input")?;
        qd_prep::heldout::refuse_caller_record_bytes(&bytes, &format!("input {}", p.display()))?;
        Ok::<_, String>(bytes)
    };
    let (config, before, after) = (read(&io.config)?, read(&io.before)?, read(&io.after)?);
    let cfg = decisions::Config::parse(&config)?;
    let (caps, moved) = decisions::refresh_train_caps(
        &cfg.train_caps,
        &decisions::survey_train_availability(&before)?,
        &decisions::survey_train_availability(&after)?,
    )?;
    let sha = qd_prep::sha256::sha256_hex;
    let out = serde_json::json!({
        "schema": "qd-decision-caps/v1",
        "config_sha256": sha(&config), "before_sha256": sha(&before), "after_sha256": sha(&after),
        "train_caps": caps,
        "moved": moved.iter().map(|(s, a, b)| serde_json::json!({"stratum": s, "from": a, "to": b}))
            .collect::<Vec<_>>(),
    });
    let mut bytes = serde_json::to_vec_pretty(&out).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    qd_prep::files::write_new_file(&io.output, &bytes)?;
    Ok(format!(
        "{} cap(s) moved -> {}",
        moved.len(),
        io.output.display()
    ))
}

/// `qd-prep own-repos`' inputs.
#[derive(clap::Args, Debug)]
struct OwnReposIo {
    /// The directory the human's repositories live under (absolute).
    #[arg(long)]
    code_root: PathBuf,
    /// Where to write the manifest; refused if it exists.
    #[arg(long)]
    out: PathBuf,
}

/// `qd-prep commit-type`'s inputs.
#[derive(clap::Args, Debug)]
struct CommitTypeIo {
    /// A `qd-prep own-repos` manifest; only its train repositories are read.
    #[arg(long)]
    manifest: PathBuf,
    /// The directory to create (`examples.jsonl`, `manifest.json`); refused if it, or
    /// DIR.partial, exists.
    #[arg(long)]
    out_dir: PathBuf,
    /// The seed of the per-repository draw and the val split.
    #[arg(long, default_value_t = 20261008)]
    seed: u64,
}

/// `qd-prep own-swift`' inputs.
#[derive(clap::Args, Debug)]
struct OwnSwiftIo {
    /// A `qd-prep own-repos` manifest; only its train repositories are read.
    #[arg(long)]
    manifest: PathBuf,
    /// The directory to create (`pool.jsonl`, `manifest.json`); refused if it, or
    /// DIR.partial, exists.
    #[arg(long)]
    out_dir: PathBuf,
}

/// `qd-prep posting-door-build`'s inputs.
#[derive(clap::Args, Debug)]
struct PostingDoorBuildIo {
    /// JSONL, one `{"key", "text"}` per line: the owner-labelled postings Vani exports. A
    /// decontamination target, never training input; it may sit under a held-out marker.
    #[arg(long)]
    postings: PathBuf,
    /// The signature file to create. It must sit under a held-out path marker (the default is
    /// `data/heldout/vani-postings/signatures.json`); refused if it exists.
    #[arg(long)]
    out: PathBuf,
    /// The MinHash seed (`qd_data.config.DataConfig.seed`).
    #[arg(long, default_value_t = 20_260_919)]
    seed: u64,
}

/// `qd-prep vani-pool`'s inputs.
#[derive(clap::Args, Debug)]
struct VaniPoolIo {
    /// JSONL, one posting with exactly two teacher readings per line, from Vani's ledger.
    #[arg(long)]
    pairs: PathBuf,
    /// The held-out posting signatures (`posting-door-build`). A missing, corrupt or wrong-version
    /// file refuses the whole run.
    #[arg(long)]
    signatures: PathBuf,
    /// The directory to create (`rows.jsonl`, `refusals.jsonl`, `report.json`); refused if it,
    /// or DIR.partial, exists.
    #[arg(long)]
    out_dir: PathBuf,
}

/// `qd-prep natural-bugs`' inputs. Every one is required; none has a default.
#[derive(clap::Args, Debug)]
struct NaturalBugsIo {
    /// A `qd-prep own-repos` manifest.
    #[arg(long)]
    manifest: PathBuf,
    /// YYYY-MM-DD: commits authored before 00:00:00Z of this date are not emitted. No default:
    /// the base model's data cutoff is unknown, and a default would be a guess.
    #[arg(long)]
    cutoff: String,
    /// Where the --cutoff date comes from, copied into the report (for example, "yield probe:
    /// the base model's release month, not its cutoff").
    #[arg(long)]
    cutoff_basis: String,
    /// own-prose-v1's files.jsonl: any commit touching a file it lists is excluded.
    #[arg(long)]
    v5_files: PathBuf,
    /// The directory to create; it must carry a held-out path marker, and it (or DIR.partial)
    /// must not exist.
    #[arg(long)]
    out_dir: PathBuf,
}

fn run_natural_bugs(io: &NaturalBugsIo) -> Result<String, String> {
    natural_bugs::run(&natural_bugs::Args {
        manifest: &io.manifest,
        cutoff: &io.cutoff,
        cutoff_basis: &io.cutoff_basis,
        v5_files: &io.v5_files,
        out_dir: &io.out_dir,
    })
}

/// `qd-prep decisions`' inputs: the policy (config) and the pinned data it names.
#[derive(clap::Args, Debug)]
struct DecisionsIo {
    /// The allocation config (`data/decisions/*.json`, schema qd-decisions-config/v1).
    #[arg(long)]
    config: PathBuf,
    /// The fetch record naming every downloaded source file and its sha256.
    #[arg(long)]
    fetch_record: PathBuf,
    /// decider's `teacher_data` directory.
    #[arg(long)]
    decider_dir: PathBuf,
    /// A decontamination target set, `NAME=FILE` of `{"id", "text"}` JSONL; repeat per set.
    #[arg(long = "target", value_parser = parse_target)]
    targets: Vec<(String, PathBuf)>,
    /// The directory to create; refused if it, or DIR.partial, exists.
    #[arg(long)]
    out_dir: PathBuf,
    /// Write every surviving candidate's text for token counting instead of the pool.
    #[arg(long)]
    survey: bool,
    /// Worker threads for the containment scan; default every core, at most 256.
    #[arg(long)]
    threads: Option<usize>,
}

fn parse_target(s: &str) -> Result<(String, PathBuf), String> {
    match s.split_once('=') {
        Some((name, path)) if !name.is_empty() && !path.is_empty() => {
            Ok((name.to_owned(), PathBuf::from(path)))
        }
        _ => Err(format!("{s:?} is not NAME=FILE")),
    }
}

/// `qd-prep decisions`: the sources in, the pool directory out.
fn run_decisions(io: &DecisionsIo) -> Result<String, String> {
    if io.out_dir.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            io.out_dir.display()
        ));
    }
    let threads = bounded_threads(io.threads)?;
    let inputs = decisions::Inputs {
        config: io.config.clone(),
        fetch_record: io.fetch_record.clone(),
        decider_dir: io.decider_dir.clone(),
        targets: io.targets.clone(),
        survey: io.survey,
    };
    let built = decisions::run(&inputs, threads)?;
    decisions::write_out(&io.out_dir, &built)?;
    Ok(format!(
        "{} on {threads} thread(s) -> {}",
        built.summary,
        io.out_dir.display()
    ))
}

/// The arguments of a subcommand whose answer is a directory of files.
#[derive(clap::Args, Debug)]
struct DirIo {
    /// The request file.
    #[arg(long)]
    input: PathBuf,
    /// The directory to create; refused if it, or DIR.partial, exists.
    #[arg(long)]
    out_dir: PathBuf,
    /// Worker threads; default every core the host reports, at most 256. The result does not
    /// depend on it.
    #[arg(long)]
    threads: Option<usize>,
}

/// `qd-prep containment`: the request in, the directory out.
fn run_containment(io: &DirIo) -> Result<String, String> {
    if io.out_dir.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            io.out_dir.display()
        ));
    }
    let (buf, threads) = read_input(&io.input, io.threads, containment::MAX_INPUT_BYTES)?;
    let written = containment::run(&buf, threads)?;
    containment::write_dir(&io.out_dir, &written)?;
    Ok(format!(
        "{} on {threads} thread(s) -> {}",
        written.summary,
        io.out_dir.display()
    ))
}

/// The request's bytes, refused past `max_input_bytes`, and the thread count to use.
///
/// No caller-record content guard here. A request is a binary frame of documents or signatures
/// (minhash, lsh, containment, ngrams, linfit, dedupe, spancheck), not a training row file: it
/// is read to dedupe or measure text, and its output is signatures or measurements. A corpus that quotes the
/// record format (this repository's own sources do) must sign. The guard sits where rows enter
/// training: `refuse_training_input` on every row producer's inputs, and the Python readers
/// that feed a request (`qd_data.caller_records`).
fn read_input(
    input: &Path,
    threads: Option<usize>,
    max_input_bytes: u64,
) -> Result<(Vec<u8>, usize), String> {
    let buf = qd_prep::files::read_bounded(input, max_input_bytes, "--input")?;
    Ok((buf, bounded_threads(threads)?))
}

/// Read `io.input`, hand it to `work` with the thread count, and write what it returns to
/// `io.output` atomically. `work` returns the reply's bytes and a summary line.
fn run(
    io: &Io,
    max_input_bytes: u64,
    work: impl FnOnce(&[u8], usize) -> Result<(Vec<u8>, String), String>,
) -> Result<String, String> {
    let (input, output) = (&io.input, &io.output);
    if output.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            output.display()
        ));
    }
    let (buf, threads) = read_input(input, io.threads, max_input_bytes)?;
    let (bytes, line) = work(&buf, threads)?;
    // Written beside the destination and renamed over it, so a reader never sees a prefix.
    qd_prep::files::write_new_file(output, &bytes)?;
    Ok(format!("{line} -> {}", output.display()))
}

fn minhash(buf: &[u8], threads: usize) -> Result<(Vec<u8>, String), String> {
    let request = wire::parse(buf)?;
    let signatures = request.sign(threads)?;
    let bytes = wire::encode_output(request.family.num_perm(), &signatures)?;
    Ok((
        bytes,
        format!(
            "qd-prep minhash: {} documents x {} permutations on {threads} thread(s)",
            request.docs.len(),
            request.family.num_perm(),
        ),
    ))
}

fn run_shards(io: &ShardsIo) -> Result<String, String> {
    use qd_prep::window_shards as ws;
    // The fingerprint rule the reader checks a recorded fingerprint under.
    const FINGERPRINT_RULE: u64 = 3;
    let code_fingerprint = qd_train::shards::shard_code_fingerprint(&io.qd_data, FINGERPRINT_RULE)
        .map_err(|e| e.to_string())?;
    let code_fingerprint_version = FINGERPRINT_RULE;
    let config = qd_train::held_out::DataConfig::default();
    let header = ws::write(&ws::Inputs {
        prepass: &io.prepass,
        manifest: &io.manifest,
        config: &config,
        repo_root: &io.repo_root,
        allow_not_run_snapshot: io.allow_not_run_snapshot,
        answer_ids: ws::parse_answer_ids(&io.answer_ids)?,
        vocab_size: io.vocab_size,
        families: &ws::REGISTRATION_1_FAMILIES,
        content_binding: ws::ContentBinding::PrepassRowLine,
        code_fingerprint,
        code_fingerprint_version,
        corpus_rev: io.corpus_rev.clone(),
        exclusions_sha256: io.exclusions_sha256.clone(),
        created_at: ws::utc_now_isoformat()?,
        model_architecture: io.model_architecture.clone(),
        out: &io.out,
    })?;
    Ok(ws::describe(&header))
}

fn run_shards_manifest(io: &ShardsManifestIo) -> Result<String, String> {
    use qd_prep::window_manifest as wm;
    let config = qd_train::held_out::DataConfig::default();
    let w = wm::produce(&wm::Inputs {
        prepass: &io.prepass,
        rows_manifest: &io.rows_manifest,
        families: &qd_prep::window_shards::REGISTRATION_1_FAMILIES,
        config: &config,
        repo_root: &io.repo_root,
        out: &io.out,
    })?;
    Ok(format!(
        "shards-manifest: rows={} data_snapshot_hash={} manifest_sha256={}",
        w.n_rows, w.data_snapshot_hash, w.manifest_sha256
    ))
}

fn main() -> ExitCode {
    let args = Args::parse();
    let result = match &args.command {
        // Each request format has its own bound: a MinHash request carries shingle sets, a
        // linear-control request the documents themselves (see linwire::MAX_INPUT_BYTES).
        Command::Minhash(io) => run(io, wire::MAX_INPUT_BYTES, minhash),
        Command::Ngrams(io) => run(io, linwire::MAX_INPUT_BYTES, linwire::run_ngrams),
        Command::Linfit(io) => run(io, linwire::MAX_INPUT_BYTES, linwire::run_linfit),
        Command::Lsh(io) => run(io, lsh::MAX_INPUT_BYTES, lsh::run_lsh),
        Command::Containment(io) => run_containment(io),
        Command::Decisions(io) => run_decisions(io),
        Command::DecisionCaps(io) => run_decision_caps(io),
        Command::Dedupe(io) => {
            let io_base = Io {
                input: io.input.clone(),
                output: io.output.clone(),
                threads: io.threads,
            };
            run(&io_base, dedupe::MAX_INPUT_BYTES, |buf, threads| {
                dedupe::run_dedupe_with_quarantine(buf, threads, io.quarantine.as_deref())
            })
        }
        Command::OwnRepos(io) => own_repos::run(&io.code_root, &io.out),
        Command::OwnSwift(io) => own_swift::run(&io.manifest, &io.out_dir),
        Command::NaturalBugs(io) => run_natural_bugs(io),
        Command::Spancheck(io) => run(io, spancheck::MAX_INPUT_BYTES, spancheck::run_spancheck),
        Command::Screen(io) => run(io, code_screen::MAX_INPUT_BYTES, code_screen::run_screen),
        Command::Synth(io) => run_synth(io),
        Command::Convert(io) => run_convert(io),
        Command::Allocate(io) => run_allocate(io),
        Command::CommitType(io) => qd_prep::commit_type::run(&io.manifest, &io.out_dir, io.seed),
        Command::PostingDoorBuild(io) => {
            qd_prep::posting_door::run_build(&io.postings, &io.out, io.seed)
        }
        Command::VaniPool(io) => qd_prep::vani_pool::run(&io.pairs, &io.signatures, &io.out_dir),
        Command::JobSplit(io) => qd_prep::job_pairs::run_split(&qd_prep::job_pairs::SplitInputs {
            snapshot: &io.snapshot,
            freeze: &io.freeze,
            labels: &io.labels,
            out_dir: &io.out_dir,
            dedupe_mode: io.dedupe_mode.into(),
        }),
        Command::JobClusters(io) => {
            qd_prep::job_pairs::run_clusters(&qd_prep::job_pairs::ClustersInputs {
                snapshot: &io.snapshot,
                freeze: &io.freeze,
                labels: &io.labels,
                split_dir: &io.split_dir,
                out_dir: &io.out_dir,
            })
        }
        Command::JobDedupeAudit(io) => {
            qd_prep::job_dedupe_audit::run(&qd_prep::job_dedupe_audit::Inputs {
                snapshot: &io.snapshot,
                freeze: &io.freeze,
                split_dir: &io.split_dir,
                out_dir: &io.out_dir,
            })
        }
        Command::JobPairs(io) => qd_prep::job_pairs::run(&qd_prep::job_pairs::Inputs {
            snapshot: &io.snapshot,
            freeze: &io.freeze,
            prereg: &io.prereg,
            jd_fixture: &io.jd_fixture,
            teacher_store: &io.teacher_store,
            retriage_store: &io.retriage_store,
            split_dir: &io.split_dir,
            batches: &io.batches,
            b1_keys: &io.b1_keys,
            out_dir: &io.out_dir,
            heldout_out_dir: &io.heldout_out_dir,
        }),
        Command::JobPool(io) => qd_prep::job_pool::run(&qd_prep::job_pool::Inputs {
            pairs_dir: &io.pairs_dir,
            pairs_report_sha256: &io.pairs_report_sha256,
            split_dir: &io.split_dir,
            split_report_sha256: &io.split_report_sha256,
            out_dir: &io.out_dir,
            slot_contract: io.slot_contract.as_deref(),
        }),
        Command::JobDecidability(io) => {
            qd_prep::job_decidability::run(&qd_prep::job_decidability::Inputs {
                heldout_pairs_dir: &io.heldout_pairs_dir,
                heldout_report_sha256: &io.heldout_report_sha256,
                out_dir: &io.out_dir,
            })
        }
        Command::JobHeldoutRedaction(io) => {
            qd_prep::job_heldout_redaction::run(&qd_prep::job_heldout_redaction::Inputs {
                pairs_dir: &io.pairs_dir,
                pairs_report_sha256: &io.pairs_report_sha256,
                heldout_pairs_dir: &io.heldout_pairs_dir,
                heldout_report_sha256: &io.heldout_report_sha256,
                out_dir: &io.out_dir,
            })
        }
        Command::JobFloor(io) => qd_prep::job_floor::run(&qd_prep::job_floor::Inputs {
            config: &io.config,
            config_sha256: &io.config_sha256,
            split_dir: &io.split_dir,
            split_report_sha256: &io.split_report_sha256,
            out_dir: &io.out_dir,
        }),
        Command::Shards(io) => run_shards(io),
        Command::ShardsManifest(io) => run_shards_manifest(io),
        Command::TssbHeldout(io) => qd_prep::tssb_heldout::run(&qd_prep::tssb_heldout::Inputs {
            input: &io.input,
            input_sha256: &io.input_sha256,
            licence_cache: &io.licence_cache,
            licence_cache_sha256: &io.licence_cache_sha256,
            train_repos: io.train_repos.as_deref(),
            train_texts: io.train_texts.as_deref(),
            seed: io.seed,
            max_rows: io.max_rows,
            out_dir: &io.out_dir,
        }),
        Command::Tssb3m(io) => qd_prep::tssb3m::run(&qd_prep::tssb3m::Inputs {
            input: &io.input,
            licence_cache: &io.licence_cache,
            train_repos: &io.train_repos,
            train_texts: &io.train_texts,
            out_dir: &io.out_dir,
            seed: io.seed,
            max_projects: io.max_projects,
        }),
    };
    match result {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("qd-prep: {e}");
            ExitCode::FAILURE
        }
    }
}
