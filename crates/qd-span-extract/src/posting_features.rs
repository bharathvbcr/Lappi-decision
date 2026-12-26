//! `qd-span-extract posting-features`: J4's frozen-feature extraction for the jd slots
//! (`amendment_2026_11_13_j4_features_and_heads`, `amendment_2026_11_13_j4_ready_supplement`).
//!
//! **Train** reads the three pool-v2 `rows.jsonl` files (agreed, sonnet_single, d1_single), each
//! held to the sha256 its pinned pool report records, and renders each row's title, location and
//! redacted `context`. **Val** reads `val.jsonl` from the pinned pairs report and renders the
//! line's title, location and raw `description`. Every render is
//! [`qd_prep::synth_career::render`] with an empty summary (its 24,576-byte cut kept and
//! flagged), tokenized with `add_special_tokens` false, and cut head-first to
//! [`MAX_TOKENS`]: the feature is the final-norm state at the last kept token. No row is dropped
//! for length, and this path never calls `keep_token_length`.
//!
//! Each distinct rendered text is forwarded once. The cache's `posting_id` is `sha256:` of that
//! text, so no posting key is in the cache, its index, its reports or any error (errors name a
//! file and line). `index.jsonl` maps every input row (file, line) to its feature row and carries
//! its byte-cut and token-cut flags, so cuts are counted per pool over rows.
//!
//! The train run also writes the readiness supplement's draw ([`supplement_pick`]) as
//! `supplement/inputs.jsonl` for the torch oracle: the vectors `ready` judges are this cache's.
//!
//! Inputs and the output go through `refuse_training_input`: this is the train side, and no
//! held-out path is read or written. The cache is written whole or not at all, mode 0444.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use qd_prep::files;
use qd_prep::heldout::refuse_training_input;
use qd_prep::job_pairs::{JD_TASK, set_read_only};
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career;
use serde_json::{Value, json};

use crate::cache::{LAYOUT, ROWS};
use crate::posting::VEC;
use crate::posting_arm::{self, MAX_TOKENS, strided_ids};
#[cfg(target_os = "macos")]
use crate::posting_forward::{TowerArgs, forward_last, git_head};

fn encode(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    let encoding = tok
        .encode(text, false)
        .map_err(|e| format!("encode: {e}"))?;
    Ok(encoding.get_ids().to_vec())
}

pub const FORMAT: &str = "qd-j4-posting-features.v1";
const POOL_FORMAT: &str = "qd-job-pool.v2";
const PAIRS_FORMATS: [&str; 2] = ["qd-job-pairs.v2", "qd-job-pairs.v3"];
/// The pools arm c, c_prime and c_double_prime read, in this order.
pub const POOLS: [&str; 3] = ["agreed", "sonnet_single", "d1_single"];
const MAX_REPORT_BYTES: u64 = 16 << 20;
const MAX_ROWS_BYTES: u64 = 1 << 31;
/// The ratified 0.8B readiness row's longest compared row (ledger job-model-j4-ready-0.8b).
pub const SUPPLEMENT_LONG_OVER: usize = 2_681;
/// At most this many rows over [`SUPPLEMENT_LONG_OVER`] enter the supplement.
pub const SUPPLEMENT_LONG_MAX: usize = 250;
/// The supplement's total: `ready::MIN_ROWS`.
pub const SUPPLEMENT_TOTAL: usize = crate::ready::MIN_ROWS;

/// Which side of the split a run extracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Val,
}

impl Split {
    pub fn parse(s: &str) -> Result<Split, String> {
        match s {
            "train" => Ok(Split::Train),
            "val" => Ok(Split::Val),
            other => Err(format!(
                "--split {other:?}: posting-features extracts train or val only (held-out sets \
                 are extracted after every arm's config is frozen)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Val => "val",
        }
    }
}

/// Where a train run's texts come from (`amendment_2026_11_14_j4_synthetic_floor.reader`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextSource {
    /// Pool or pairs rows, rendered from title, location and text.
    Real,
    /// The synthetic floor (`qd-job-floor.v1`): each row's context is already the rendered
    /// posting, header included, and is taken verbatim.
    Synthetic,
}

impl TextSource {
    pub fn parse(s: &str) -> Result<TextSource, String> {
        match s {
            "real" => Ok(TextSource::Real),
            "synthetic" => Ok(TextSource::Synthetic),
            other => Err(format!("--source {other:?}: real or synthetic")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            TextSource::Real => "real",
            TextSource::Synthetic => "synthetic",
        }
    }
}

/// The floor's format, from the entry that writes it.
pub const FLOOR_FORMAT: &str = qd_prep::job_floor::FORMAT;
/// The 0.8B readiness supplement's longest compared row (ledger job-model-j4-ready-supplement-0.8b
/// `longest_selected`): the floor's length counts report rows over it.
pub const LONGEST_SELECTED_0_8B: usize = 3_984;

/// One input file, held to its report's sha256.
pub struct Source {
    /// The file's name as its report records it (`agreed/rows.jsonl`, `val.jsonl`).
    pub rel: String,
    pub bytes: Vec<u8>,
    pub sha256: String,
}

/// One rendered, cut text.
#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub sha256: String,
    pub tokens: Vec<u32>,
    pub byte_cut: bool,
    pub token_cut: bool,
    /// Tokens before the head-first cut.
    pub full_tokens: usize,
}

/// One input row's place in the cache.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexLine {
    pub source: String,
    /// 1-based line number in its source file.
    pub line: usize,
    /// Feature row (`seq`) in the cache.
    pub feature: usize,
    pub byte_cut: bool,
    pub token_cut: bool,
}

/// Every row of a split rendered, cut and deduplicated.
pub struct Prepared {
    pub texts: Vec<Text>,
    pub index: Vec<IndexLine>,
}

#[derive(Default, Clone, Copy)]
struct Cuts {
    rows: u64,
    byte_cut: u64,
    token_cut: u64,
}

/// Render with an empty summary, tokenize, and cut head-first to [`MAX_TOKENS`].
pub fn render_and_cut(
    tok: &tokenizers::Tokenizer,
    title: &str,
    location: &str,
    text: &str,
) -> Result<Text, String> {
    let (rendered, byte_cut) = synth_career::render(title, location, text, "");
    let mut tokens = encode(tok, &rendered)?;
    let full_tokens = tokens.len();
    if full_tokens == 0 {
        return Err("a rendered posting has no token".into());
    }
    let token_cut = full_tokens > MAX_TOKENS;
    tokens.truncate(MAX_TOKENS);
    Ok(Text {
        sha256: sha256_hex(rendered.as_bytes()),
        tokens,
        byte_cut,
        token_cut,
        full_tokens,
    })
}

fn str_of<'a>(v: &'a Value, k: &str, at: &str) -> Result<&'a str, String> {
    v[k].as_str()
        .ok_or_else(|| format!("{at}: no string {k:?}"))
}

/// Render every row of `sources` (train: pool rows; val: jd val lines), deduplicating texts in
/// first-seen order.
pub fn prepare(
    split: Split,
    sources: &[Source],
    tok: &tokenizers::Tokenizer,
) -> Result<Prepared, String> {
    let mut texts: Vec<Text> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut index = Vec::new();
    for src in sources {
        let body = std::str::from_utf8(&src.bytes).map_err(|e| format!("{}: {e}", src.rel))?;
        for (i, raw) in body.lines().enumerate() {
            let where_ = format!("{} line {}", src.rel, i + 1);
            let v: Value = serde_json::from_str(raw).map_err(|e| format!("{where_}: {e}"))?;
            if v["split"].as_str() != Some(split.name()) {
                return Err(format!("{where_}: not a {} row", split.name()));
            }
            let desc_owned: String;
            let text_value = match split {
                Split::Train => str_of(&v, "context", &where_)?,
                Split::Val => {
                    if v["task"].as_str() != Some(JD_TASK) {
                        return Err(format!("{where_}: not a {JD_TASK} line"));
                    }
                    desc_owned =
                        qd_prep::vani_pool::screen_eval_text(str_of(&v, "description", &where_)?)
                            .text;
                    &desc_owned
                }
            };
            let t = render_and_cut(
                tok,
                str_of(&v, "title", &where_)?,
                str_of(&v, "location", &where_)?,
                text_value,
            )
            .map_err(|e| format!("{where_}: {e}"))?;
            let feature = match at.get(&t.sha256) {
                Some(&f) => f,
                None => {
                    at.insert(t.sha256.clone(), texts.len());
                    texts.push(t.clone());
                    texts.len() - 1
                }
            };
            index.push(IndexLine {
                source: src.rel.clone(),
                line: i + 1,
                feature,
                byte_cut: t.byte_cut,
                token_cut: t.token_cut,
            });
        }
    }
    if texts.is_empty() {
        return Err(format!("no {} row to extract", split.name()));
    }
    Ok(Prepared { texts, index })
}

/// The readiness supplement's draw over distinct texts given as `(sha256, kept token length)`:
/// sorted by sha256; every text over [`SUPPLEMENT_LONG_OVER`] tokens (an even stride down to
/// [`SUPPLEMENT_LONG_MAX`] if more), then an even stride over the rest to
/// [`SUPPLEMENT_TOTAL`]; all of them if there are fewer. Returns sha256 values in sorted order.
pub fn supplement_pick(texts: &[(String, usize)]) -> Result<Vec<String>, String> {
    type Rows<'a> = Vec<&'a (String, usize)>;
    let mut sorted: Rows<'_> = texts.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let (long, rest): (Rows<'_>, Rows<'_>) = sorted
        .into_iter()
        .partition(|(_, n)| *n > SUPPLEMENT_LONG_OVER);
    let long_pick: Rows<'_> = if long.len() > SUPPLEMENT_LONG_MAX {
        strided_ids(long.len(), SUPPLEMENT_LONG_MAX)?
            .into_iter()
            .map(|i| long[i])
            .collect()
    } else {
        long
    };
    let need = SUPPLEMENT_TOTAL.saturating_sub(long_pick.len());
    let rest_pick: Vec<&(String, usize)> = if need == 0 {
        Vec::new()
    } else if rest.len() <= need {
        rest
    } else {
        strided_ids(rest.len(), need)?
            .into_iter()
            .map(|i| rest[i])
            .collect()
    };
    let mut out: Vec<String> = long_pick
        .into_iter()
        .chain(rest_pick)
        .map(|(s, _)| s.clone())
        .collect();
    out.sort();
    Ok(out)
}

/// Read a pinned report and the files of a split from it.
pub fn read_sources(
    split: Split,
    dir: &Path,
    report_sha256: &str,
) -> Result<(Vec<Source>, String), String> {
    refuse_training_input(dir, "the input directory")?;
    let what = match split {
        Split::Train => "pool report",
        Split::Val => "pairs report",
    };
    let bytes = files::read_bounded(&dir.join("report.json"), MAX_REPORT_BYTES, what)?;
    let got = sha256_hex(&bytes);
    if got != report_sha256 {
        return Err(format!(
            "the {what} hashes to {got}, not the pinned {report_sha256}"
        ));
    }
    let report: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{what}: {e}"))?;
    let (formats, entries): (&[&str], Vec<(String, &Value)>) = match split {
        Split::Train => (
            &[POOL_FORMAT],
            POOLS
                .iter()
                .map(|p| {
                    (
                        format!("{p}/rows.jsonl"),
                        &report["pools"][*p]["files"]["rows.jsonl"]["sha256"],
                    )
                })
                .collect(),
        ),
        Split::Val => (
            &PAIRS_FORMATS,
            vec![(
                "val.jsonl".to_owned(),
                &report["files"]["val.jsonl"]["sha256"],
            )],
        ),
    };
    if !formats.contains(&report["format"].as_str().unwrap_or("")) {
        return Err(format!("the {what} is not {}", formats.join(" or ")));
    }
    let mut sources = Vec::new();
    for (rel, want) in entries {
        let want = want
            .as_str()
            .ok_or_else(|| format!("the {what} records no sha256 for {rel}"))?;
        let path = dir.join(&rel);
        refuse_training_input(&path, "an input file")?;
        let bytes = files::read_bounded(&path, MAX_ROWS_BYTES, &rel)?;
        let sha = sha256_hex(&bytes);
        if sha != want {
            return Err(format!("{rel} hashes to {sha}, not its report's {want}"));
        }
        sources.push(Source {
            rel,
            bytes,
            sha256: sha,
        });
    }
    Ok((sources, got))
}

/// A floor context taken verbatim (no render), refused over the render's 24,576-byte cap,
/// tokenized and cut head-first to [`MAX_TOKENS`] exactly as [`render_and_cut`] cuts a rendered
/// real row. `byte_cut` is always false: the generator refuses a cut draft.
pub fn cut_verbatim(tok: &tokenizers::Tokenizer, context: &str) -> Result<Text, String> {
    if context.len() > synth_career::MAX_CONTEXT_BYTES {
        return Err(format!(
            "a floor context is {} bytes, over the render's {}",
            context.len(),
            synth_career::MAX_CONTEXT_BYTES
        ));
    }
    let mut tokens = encode(tok, context)?;
    let full_tokens = tokens.len();
    if full_tokens == 0 {
        return Err("a floor context has no token".into());
    }
    let token_cut = full_tokens > MAX_TOKENS;
    tokens.truncate(MAX_TOKENS);
    Ok(Text {
        sha256: sha256_hex(context.as_bytes()),
        tokens,
        byte_cut: false,
        token_cut,
        full_tokens,
    })
}

/// Read a pinned floor report and its `rows.jsonl`. A pool or pairs directory is refused by its
/// report's format, as [`read_sources`] refuses a floor directory.
pub fn read_floor(dir: &Path, report_sha256: &str) -> Result<(Vec<Source>, String), String> {
    refuse_training_input(dir, "the input directory")?;
    let bytes = files::read_bounded(&dir.join("report.json"), MAX_REPORT_BYTES, "floor report")?;
    let got = sha256_hex(&bytes);
    if got != report_sha256 {
        return Err(format!(
            "the floor report hashes to {got}, not the pinned {report_sha256}"
        ));
    }
    let report: Value = serde_json::from_slice(&bytes).map_err(|e| format!("floor report: {e}"))?;
    if report["format"].as_str() != Some(FLOOR_FORMAT) {
        return Err(format!("the floor report is not {FLOOR_FORMAT}"));
    }
    let want = report["files"]["rows.jsonl"]["sha256"]
        .as_str()
        .ok_or("the floor report records no sha256 for rows.jsonl")?;
    let path = dir.join("rows.jsonl");
    refuse_training_input(&path, "an input file")?;
    let rows = files::read_bounded(&path, MAX_ROWS_BYTES, "rows.jsonl")?;
    let sha = sha256_hex(&rows);
    if sha != want {
        return Err(format!(
            "rows.jsonl hashes to {sha}, not its report's {want}"
        ));
    }
    Ok((
        vec![Source {
            rel: "rows.jsonl".to_owned(),
            bytes: rows,
            sha256: sha,
        }],
        got,
    ))
}

/// Every floor row cut verbatim and deduplicated in first-seen order. A row whose
/// `context_sha256` is not its context's is refused by line.
pub fn prepare_floor(sources: &[Source], tok: &tokenizers::Tokenizer) -> Result<Prepared, String> {
    let mut texts: Vec<Text> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut index = Vec::new();
    for src in sources {
        let body = std::str::from_utf8(&src.bytes).map_err(|e| format!("{}: {e}", src.rel))?;
        for (i, raw) in body.lines().enumerate() {
            let where_ = format!("{} line {}", src.rel, i + 1);
            let v: Value = serde_json::from_str(raw).map_err(|e| format!("{where_}: {e}"))?;
            let context = str_of(&v, "context", &where_)?;
            let t = cut_verbatim(tok, context).map_err(|e| format!("{where_}: {e}"))?;
            if v["context_sha256"].as_str() != Some(t.sha256.as_str()) {
                return Err(format!("{where_}: context_sha256 is not its context's"));
            }
            let feature = match at.get(&t.sha256) {
                Some(&f) => f,
                None => {
                    at.insert(t.sha256.clone(), texts.len());
                    texts.push(t.clone());
                    texts.len() - 1
                }
            };
            index.push(IndexLine {
                source: src.rel.clone(),
                line: i + 1,
                feature,
                byte_cut: t.byte_cut,
                token_cut: t.token_cut,
            });
        }
    }
    if texts.is_empty() {
        return Err("no floor row to extract".into());
    }
    Ok(Prepared { texts, index })
}

/// The floor's tokenizer-only length counts per slot (no forward): rows, the longest row's
/// tokens, rows over [`LONGEST_SELECTED_0_8B`] and rows over [`MAX_TOKENS`].
pub fn floor_lengths(sources: &[Source], tok: &tokenizers::Tokenizer) -> Result<Value, String> {
    #[derive(Default)]
    struct Per {
        rows: u64,
        max_tokens: usize,
        over_longest_selected: u64,
        over_cap: u64,
    }
    let mut per: BTreeMap<String, Per> = BTreeMap::new();
    for src in sources {
        let body = std::str::from_utf8(&src.bytes).map_err(|e| format!("{}: {e}", src.rel))?;
        for (i, raw) in body.lines().enumerate() {
            let where_ = format!("{} line {}", src.rel, i + 1);
            let v: Value = serde_json::from_str(raw).map_err(|e| format!("{where_}: {e}"))?;
            let slot = str_of(&v, "slot", &where_)?;
            let t = cut_verbatim(tok, str_of(&v, "context", &where_)?)
                .map_err(|e| format!("{where_}: {e}"))?;
            let p = per.entry(slot.to_owned()).or_default();
            p.rows += 1;
            p.max_tokens = p.max_tokens.max(t.full_tokens);
            p.over_longest_selected += u64::from(t.full_tokens > LONGEST_SELECTED_0_8B);
            p.over_cap += u64::from(t.full_tokens > MAX_TOKENS);
        }
    }
    let by_slot: serde_json::Map<String, Value> = per
        .into_iter()
        .map(|(s, p)| {
            (
                s,
                json!({"rows": p.rows, "max_tokens": p.max_tokens,
                       "over_3984": p.over_longest_selected, "over_4096": p.over_cap}),
            )
        })
        .collect();
    Ok(json!({"byte_cut_rows": 0, "by_slot": by_slot}))
}

/// What a run read and ran on, recorded in `layout.json`.
pub struct Identity {
    pub split: Split,
    pub source: TextSource,
    pub report_sha256: String,
    pub tokenizer_sha256: String,
    pub config_sha256: String,
    pub weights_sha256: String,
    pub ojas_head: String,
    pub tessl_head: String,
    pub tower_prefix: String,
}

fn counts_json(prepared: &Prepared) -> Value {
    let mut per: BTreeMap<String, Cuts> = BTreeMap::new();
    for l in &prepared.index {
        let c = per.entry(l.source.clone()).or_default();
        c.rows += 1;
        c.byte_cut += u64::from(l.byte_cut);
        c.token_cut += u64::from(l.token_cut);
    }
    let per_json: serde_json::Map<String, Value> = per
        .iter()
        .map(|(k, c)| {
            (
                k.clone(),
                json!({"rows": c.rows, "byte_cut_rows": c.byte_cut, "token_cut_rows": c.token_cut}),
            )
        })
        .collect();
    let longest = prepared
        .texts
        .iter()
        .map(|t| t.full_tokens)
        .max()
        .unwrap_or(0);
    json!({
        "rows": prepared.index.len(),
        "distinct_texts": prepared.texts.len(),
        "by_source": per_json,
        "distinct_byte_cut": prepared.texts.iter().filter(|t| t.byte_cut).count(),
        "distinct_token_cut": prepared.texts.iter().filter(|t| t.token_cut).count(),
        "longest_full_tokens": longest,
    })
}

/// Write the cache into `dir` (a partial directory `files::write_new_dir` renames into place).
pub fn write_outputs(
    dir: &Path,
    prepared: &Prepared,
    vectors: &[Vec<f32>],
    hidden: usize,
    sources: &[Source],
    identity: &Identity,
) -> Result<Value, String> {
    let ids: Vec<String> = prepared
        .texts
        .iter()
        .map(|t| format!("sha256:{}", t.sha256))
        .collect();
    if vectors.len() != ids.len() || vectors.iter().any(|v| v.len() != hidden) {
        return Err(format!(
            "{} vectors for {} texts of width {hidden}",
            vectors.len(),
            ids.len()
        ));
    }
    posting_arm::write_features(dir, &ids, vectors)?;
    let counts = counts_json(prepared);
    let mut layout: Value =
        serde_json::from_slice(&std::fs::read(dir.join(LAYOUT)).map_err(|e| e.to_string())?)
            .map_err(|e| format!("layout: {e}"))?;
    let inputs: serde_json::Map<String, Value> = sources
        .iter()
        .map(|s| (s.rel.clone(), json!(s.sha256)))
        .collect();
    let render = match identity.source {
        TextSource::Real => {
            "synth_career::render(title, location, text, \"\"); train and val both screened with vani_pool::TEXT_SCREEN_MODE"
        }
        TextSource::Synthetic => {
            "none: the floor row's context is the generator's rendered posting (Target roles header included), taken verbatim"
        }
    };
    layout["j4"] = json!({
        "format": FORMAT,
        "split": identity.split.name(),
        "source": identity.source.name(),
        "text_mode": qd_prep::vani_pool::TEXT_SCREEN_MODE,
        "report_sha256": identity.report_sha256,
        "inputs": inputs,
        "render": render,
        "cut": "tokenizer.json add_special_tokens false, first 4,096 tokens kept; feature at the last kept token",
        "tokenizer_sha256": identity.tokenizer_sha256,
        "config_sha256": identity.config_sha256,
        "weights_sha256": identity.weights_sha256,
        "ojas_head": identity.ojas_head,
        "tessl_head": identity.tessl_head,
        "tower_prefix": identity.tower_prefix,
        "counts": counts,
    });
    std::fs::write(dir.join(LAYOUT), format!("{layout}\n")).map_err(|e| e.to_string())?;
    let mut index = String::new();
    for l in &prepared.index {
        index.push_str(
            &json!({"source": l.source, "line": l.line, "feature": l.feature,
                    "byte_cut": l.byte_cut, "token_cut": l.token_cut})
            .to_string(),
        );
        index.push('\n');
    }
    files::write_synced_new(&dir.join("index.jsonl"), index.as_bytes())?;

    let mut report = json!({
        "format": FORMAT,
        "split": identity.split.name(),
        "hidden": hidden,
        "counts": counts,
        "ojas_head": identity.ojas_head,
        "tessl_head": identity.tessl_head,
    });
    if identity.split == Split::Train && identity.source == TextSource::Real {
        let lengths: Vec<(String, usize)> = prepared
            .texts
            .iter()
            .map(|t| (t.sha256.clone(), t.tokens.len()))
            .collect();
        let pick = supplement_pick(&lengths)?;
        let by_sha: HashMap<&str, &Text> = prepared
            .texts
            .iter()
            .map(|t| (t.sha256.as_str(), t))
            .collect();
        std::fs::create_dir(dir.join("supplement")).map_err(|e| e.to_string())?;
        let mut lines = String::new();
        for sha in &pick {
            let t = by_sha[sha.as_str()];
            if !(1..=MAX_TOKENS).contains(&t.tokens.len()) {
                return Err(format!("a supplement row has {} tokens", t.tokens.len()));
            }
            lines.push_str(
                &json!({"posting_id": format!("sha256:{sha}"), "tokens": t.tokens}).to_string(),
            );
            lines.push('\n');
        }
        let inputs_path = dir.join("supplement").join("inputs.jsonl");
        files::write_synced_new(&inputs_path, lines.as_bytes())?;
        set_read_only(&inputs_path)?;
        let picked: Vec<&Text> = pick.iter().map(|s| by_sha[s.as_str()]).collect();
        report["supplement"] = json!({
            "population": prepared.texts.len(),
            "over_2681_total": prepared.texts.iter().filter(|t| t.tokens.len() > SUPPLEMENT_LONG_OVER).count(),
            "over_2681_selected": picked.iter().filter(|t| t.tokens.len() > SUPPLEMENT_LONG_OVER).count(),
            "at_4096_selected": picked.iter().filter(|t| t.tokens.len() == MAX_TOKENS).count(),
            "longest_selected": picked.iter().map(|t| t.tokens.len()).max().unwrap_or(0),
            "selected": picked.len(),
            "inputs_sha256": sha256_hex(lines.as_bytes()),
        });
    }
    files::write_synced_new(&dir.join("report.json"), format!("{report}\n").as_bytes())?;
    for name in [LAYOUT, VEC, ROWS, "index.jsonl", "report.json"] {
        set_read_only(&dir.join(name))?;
    }
    Ok(report)
}

#[cfg(target_os = "macos")]
fn file_sha256(path: &Path) -> Result<String, String> {
    crate::ready_rows::file_sha256(path)
}

#[cfg(target_os = "macos")]
pub struct FeaturesArgs<'a> {
    pub split: Split,
    /// Synthetic is train only and reads a `qd-job-floor.v1` directory.
    pub source: TextSource,
    /// Train: the pool-v2 directory. Val: the train-side pairs directory.
    pub input_dir: &'a Path,
    pub report_sha256: &'a str,
    pub tokenizer: &'a Path,
    pub tower: TowerArgs<'a>,
    pub ojas_checkout: &'a Path,
    pub tessl_checkout: &'a Path,
    pub out_dir: &'a Path,
}

/// `qd-span-extract posting-features`. Returns a one-line summary (counts only).
#[cfg(target_os = "macos")]
pub fn run(a: &FeaturesArgs<'_>) -> Result<String, String> {
    refuse_training_input(a.out_dir, "--out-dir")?;
    if a.out_dir.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            a.out_dir.display()
        ));
    }
    let (ojas_head, ojas_dirty) = git_head(a.ojas_checkout)?;
    let (tessl_head, tessl_dirty) = git_head(a.tessl_checkout)?;
    if ojas_dirty != 0 || tessl_dirty != 0 {
        return Err(format!(
            "the ojas checkout has {ojas_dirty} and tessl {tessl_dirty} changed paths; features \
             are extracted from clean checkouts only"
        ));
    }
    if a.source == TextSource::Synthetic && a.split != Split::Train {
        return Err("--source synthetic is train only: the floor never enters val or test".into());
    }
    let (sources, report_sha256) = match a.source {
        TextSource::Real => read_sources(a.split, a.input_dir, a.report_sha256)?,
        TextSource::Synthetic => read_floor(a.input_dir, a.report_sha256)?,
    };
    let tok_bytes =
        std::fs::read(a.tokenizer).map_err(|e| format!("{}: {e}", a.tokenizer.display()))?;
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|e| format!("{}: {e}", a.tokenizer.display()))?;
    let prepared = match a.source {
        TextSource::Real => prepare(a.split, &sources, &tok)?,
        TextSource::Synthetic => prepare_floor(&sources, &tok)?,
    };
    println!(
        "prepared {} rows, {} distinct texts",
        prepared.index.len(),
        prepared.texts.len()
    );
    let rows: Vec<&[u32]> = prepared.texts.iter().map(|t| t.tokens.as_slice()).collect();
    let (vectors, hidden, tower_prefix) = forward_last(&a.tower, &rows)?;
    let identity = Identity {
        split: a.split,
        source: a.source,
        report_sha256,
        tokenizer_sha256: sha256_hex(&tok_bytes),
        config_sha256: file_sha256(a.tower.config)?,
        weights_sha256: file_sha256(a.tower.weights)?,
        ojas_head,
        tessl_head,
        tower_prefix,
    };
    let mut report = Value::Null;
    files::write_new_dir(a.out_dir, |dir| {
        report = write_outputs(dir, &prepared, &vectors, hidden, &sources, &identity)?;
        Ok(())
    })?;
    Ok(format!(
        "posting-features {}: {} -> {}",
        a.split.name(),
        report,
        a.out_dir.display()
    ))
}

#[cfg(test)]
#[path = "posting_features_tests.rs"]
mod tests;
