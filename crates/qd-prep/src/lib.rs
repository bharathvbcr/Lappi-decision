//! CPU-bound data-preparation loops ported out of Python, behind one binary (`qd-prep`).
//!
//! Python stays the reference for everything here. A port is admitted only with a parity test
//! that compares its output, byte for byte, with the Python function it replaces, on real
//! corpus rows and on adversarial inputs; the Python caller refuses to proceed when the binary
//! is absent, unrunnable, or returns anything but exactly the shape it asked for.
//!
//! - [`minhash`]: `qd_data.minhash.MinHasher.signature`, which was 75% of the
//!   `tools/real_ft_run.py --score-checkpoint` prelude (two `ft_splits` rebuilds, each signing
//!   every content unit for dedupe and every row again for the split's cross-check).
//! - [`ngram`] and [`linfit`]: `qd_train.baseline.CharNGramHasher.transform` and
//!   `LinearBaseline.fit`, the FT linear control's featurisation and fit, which ran 2.3 h+ on
//!   ~26 cores for one eval row of the full mixture on the GH200 (2026-10-01) without finishing.
//!   [`pairwise`] is numpy's summation order, which the fit reproduces.
//! - [`lsh`]: `qd_data.minhash.candidate_pairs`, the banded-LSH bucketing that dedupe and the
//!   split's cross-check run over those signatures: 24.6 s of the 78 s rebuild on the Mac
//!   (one unprofiled run at load ~40).
//! - [`containment`]: `qd_train.replay.decontaminate`'s word 8-gram containment with the
//!   complete pair list, the v5 decontamination scan (the Python gold-side scan of 2026-10-02
//!   peaked at 17.4 GB). [`pyunicode`] is Python's `\w` and `str.lower()`, from tables read
//!   off CPython ([`pyunicode_tables`]); [`sha256`] the digests its attestation names.
//! - [`own_repos`] and [`natural_bugs`]: the human's own repositories admitted and split once
//!   (the canonical v6 own-repo enumerator), and the natural-bug held-out set mined from the
//!   held-out ones through the git CLI ([`gitcli`]). Not a port: no Python reference exists, so
//!   their tests pin the rules and run against git repositories built in a temp directory.
//! - [`team`]: threads started once and reused for every phase of the fit's loop, which
//!   started them twice an iteration (~3.4 ms an iteration at 52 threads on the H100 box).
//! - [`spancheck`]: `qd_train.shards._span_token_positions` up to its decode check -- a span
//!   slot's line starts and gold projected onto token positions, every refusal the reference
//!   makes before it decodes, and the runs its decode check walks. The per-slot Python of shard
//!   writing's stage 6 (`AUDIT/perf-pipeline-shards-2026-09-30.md`); decoding stays in Python.
//! - [`synth`], [`synth_email`], [`synth_jarvis`] and [`synth_tools`]: decision rows synthesised
//!   by rule for callers with no licensable or shareable data (the human's "Synthetic only"
//!   ruling of 2026-10-06). Not a port: there is no Python reference, so its tests pin the
//!   rules directly. [`pool`] is the seam every v6 pool producer writes through.
//! - [`synth_career`]: Vani's job-posting triage as four single-slot families
//!   (`career.jd_role_fit`, `career.jd_sponsorship`, `career.jd_work_mode`, `career.jd_seniority`),
//!   written against the sha256-pinned `fixtures/caller/career-jd-triage-fixture.json`.
//! - [`dedupe`]: `qd_data.dedupe.dedupe`'s MinHash path end to end -- sign, band, confirm,
//!   union across repos, and the keep rule (v5's lexical or v6's split priority) -- over
//!   [`minhash`], [`wire`] and [`lsh`].
//! - [`allocate`]: the one cap table over every v6 pool -- N candidate pools in, one pool out
//!   whose manifest says `allocation.state = "applied"`, the only state
//!   `qd_data.decisions.load_decision_pool` admits (R1/R2 of the v6 data-design ruling).
//!   `decisions::run` keeps its own copy of the pool steps: moving it onto [`pool`] would touch
//!   v5's byte-identical path, and the ruling cut that refactor from v6 (R1, R9).
//! - [`commit_type`]: `gitpulse.commit_type` rows from the own train repositories' commit
//!   history, rendered as the request GitPulse sends (v6 R5). `devtype.route` is a
//!   [`synth_tools`] variant (`synth` kind `route`).
//! - [`vani_pool`] (with [`posting_door`] and [`redact`]): real Vani teacher readings as rows
//!   under the v2 gates -- two teachers agree, no row near a held-out posting, no email, phone
//!   number or name left. Not a port: the rules are the owner's rulings of 2026-10-20.
//! - [`convert`] (with [`convert_licence`], [`convert_tools`], [`convert_text`],
//!   [`convert_code`], [`convert_codereviewer`] and [`convert_inject`]): the downloaded v6
//!   datasets made into decision pools through the [`pool`] seam, with licence filters. Not a
//!   port: its licence table is a mirror of `qd_data.licences`, and
//!   `tests/convert_licence_parity.rs` holds it to Python.

pub mod allocate;
pub mod blake2b;
pub mod code_norm;
pub mod code_screen;
pub mod commit_type;
pub mod containment;
pub mod convert;
pub mod convert_code;
pub mod convert_codereviewer;
pub mod convert_inject;
pub mod convert_licence;
pub mod convert_text;
pub mod convert_tools;
pub mod decisions;
pub mod dedupe;
pub mod exact_short;
pub mod files;
pub mod gitcli;
pub mod heldout;
pub mod job_decidability;
pub mod job_dedupe;
pub mod job_dedupe_audit;
pub mod job_floor;
pub mod job_heldout_redaction;
pub mod job_pairs;
pub mod job_pool;
pub mod job_split;
pub mod linfit;
pub mod linwire;
pub mod lsh;
pub mod minhash;
pub mod natural_bugs;
pub mod ngram;
pub mod own_repos;
pub mod own_swift;
pub mod pairwise;
pub mod pool;
pub mod posting_door;
pub mod pyunicode;
#[rustfmt::skip]
mod pyunicode_tables;
pub mod redact;
pub mod sha256;
pub mod spancheck;
pub mod synth;
pub mod synth_career;
pub mod synth_email;
pub mod synth_form;
#[cfg(test)]
mod synth_form_probe;
pub mod synth_jarvis;
pub mod synth_tools;
pub mod team;
pub mod tssb3m;
pub mod tssb_heldout;
pub mod vani_pool;
pub mod window_manifest;
pub mod window_shards;
pub mod wire;
