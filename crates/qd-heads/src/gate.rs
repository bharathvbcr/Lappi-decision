//! The door every head fit goes through (`amendment_2026_11_14_j4_head_trainer.inputs_and_refusals`,
//! `amendment_2026_11_14_j4_synthetic_floor.head_trainer_refusals`,
//! `amendment_2026_11_13_j4_features_and_heads.rule_3`).
//!
//! [`admit`] reads only `layout.json` and `report.json` of each cache, the ledgers and the
//! pre-registration. Each check below runs before any vector, row or label byte is read, and
//! returns an [`Admitted`] token that [`crate::load`] requires. Binary identity comes from ledger
//! rows, never from `layout.json`. Every refusal is a [`Refusal`] variant; none carries row
//! content.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};

use qd_prep::files;
use qd_prep::heldout::refuse_training_input;
use qd_prep::sha256::sha256_hex;
use serde_json::Value;

const MAX_JSON_BYTES: u64 = 64 << 20;
/// The held-out redaction row's report sha256 prefix (rule 3).
pub const REDACTION_PREFIX: &str = "c43f92aa";

/// A head arm (`amendment_2026_11_13_j4_features_and_heads.rows_per_arm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Arm {
    C,
    CPrime,
    CDoublePrime,
    CSynth,
    MatchedRowsControl,
}

impl Arm {
    pub fn parse(s: &str) -> Result<Arm, String> {
        Ok(match s {
            "c" => Arm::C,
            "c_prime" => Arm::CPrime,
            "c_double_prime" => Arm::CDoublePrime,
            "c_synth" => Arm::CSynth,
            "matched_rows_control" => Arm::MatchedRowsControl,
            other => {
                return Err(format!(
                    "--arm {other:?}: c, c_prime, c_double_prime, c_synth or matched_rows_control"
                ));
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Arm::C => "c",
            Arm::CPrime => "c_prime",
            Arm::CDoublePrime => "c_double_prime",
            Arm::CSynth => "c_synth",
            Arm::MatchedRowsControl => "matched_rows_control",
        }
    }

    /// The pool whose rows the arm trains on, if any.
    pub fn pool(self) -> Option<&'static str> {
        match self {
            Arm::C => Some("agreed"),
            Arm::CPrime | Arm::MatchedRowsControl => Some("sonnet_single"),
            Arm::CDoublePrime => Some("d1_single"),
            Arm::CSynth => None,
        }
    }
}

/// Which cache a check is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    Train,
    Val,
    Floor,
}

impl Role {
    pub fn dir(self) -> &'static str {
        match self {
            Role::Train => "train",
            Role::Val => "val",
            Role::Floor => "floor",
        }
    }

    /// The `(split, source)` the role requires.
    fn identity(self) -> (&'static str, &'static str) {
        match self {
            Role::Train => ("train", "real"),
            Role::Val => ("val", "real"),
            Role::Floor => ("train", "synthetic"),
        }
    }

    fn kind(self, base: &str) -> String {
        match self {
            Role::Train | Role::Val => format!("job-model-j4-features-{base}"),
            Role::Floor => format!("job-model-j4-features-floor-{base}"),
        }
    }
}

/// Why a fit was refused. Messages name files, roles and counts, never row content.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// `refuse_training_input` refused a path (rule 3).
    HeldOut(String),
    Io(String),
    /// A ledger or pre-registration field the gate needs is missing or malformed.
    Record(String),
    /// Not exactly one held-out redaction row with the registered report prefix.
    RedactionRow {
        found: usize,
    },
    /// A layout with no `j4` block, or a split other than train or val.
    LayoutSplit {
        role: Role,
        split: String,
    },
    /// (ii) the cache's split or source is not its role's.
    RoleIdentity {
        role: Role,
        split: String,
        source: String,
    },
    /// The cache is the cap-rows fixture (`amendment_2026_11_14_j4_cap_parity.path`).
    CapRowsFixture {
        role: Role,
    },
    /// Not exactly one ledger row matches the cache on kind, split, source, path and shas.
    CacheRow {
        role: Role,
        matches: usize,
    },
    /// The matched row names no 64-hex binary sha256.
    NoBinary {
        role: Role,
    },
    /// (i) a synthetic cache whose report or rows sha256 is not the floor row's.
    FloorReport,
    /// (iii) floor `n_postings` differs from the ledgered distinct count.
    FloorCount {
        n_postings: u64,
        ledgered: u64,
    },
    /// (iv) more than one binary without an equal bridge row naming exactly them.
    Binaries {
        found: usize,
    },
    /// (v) the floor cache's binary is not B2.
    FloorBinary,
    /// The train or val layout's report or inputs differ from the registered pins.
    Pins {
        role: Role,
    },
    /// Gate (a): a cut or over-long cache with no passing cap-parity row.
    CapParity {
        role: Role,
    },
    /// The base's readiness supplement row is missing, not pass, or from no binary in the fit.
    Supplement,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::HeldOut(m) | Refusal::Io(m) | Refusal::Record(m) => write!(f, "{m}"),
            Refusal::RedactionRow { found } => write!(
                f,
                "{found} held-out redaction rows with report {REDACTION_PREFIX}…; exactly one is \
                 required before any head number (rule_3)"
            ),
            Refusal::LayoutSplit { role, split } => write!(
                f,
                "the {} cache's layout split is {split:?}: only train and val with a j4 block",
                role.dir()
            ),
            Refusal::RoleIdentity {
                role,
                split,
                source,
            } => write!(
                f,
                "(ii) the {} role needs split/source {:?}, the cache is {split}/{source}",
                role.dir(),
                role.identity()
            ),
            Refusal::CapRowsFixture { role } => write!(
                f,
                "the {} cache is the cap-rows fixture; no head reads it",
                role.dir()
            ),
            Refusal::CacheRow { role, matches } => write!(
                f,
                "{matches} ledger rows match the {} cache on kind, split, source, path and \
                 shas; exactly one is required",
                role.dir()
            ),
            Refusal::NoBinary { role } => write!(
                f,
                "(iv) the {} cache's ledger row names no binary sha256",
                role.dir()
            ),
            Refusal::FloorReport => write!(
                f,
                "(i) the floor cache's report or rows sha256 is not the synthetic-floor row's"
            ),
            Refusal::FloorCount {
                n_postings,
                ledgered,
            } => write!(
                f,
                "(iii) the floor cache holds {n_postings} postings, the floor row {ledgered}; no subset"
            ),
            Refusal::Binaries { found } => write!(
                f,
                "(iv) the fit's caches name {found} binaries and no equal bridge row names exactly them"
            ),
            Refusal::FloorBinary => write!(f, "(v) the floor cache is not from binary B2"),
            Refusal::Pins { role } => write!(
                f,
                "the {} cache's report or inputs differ from the registered pins",
                role.dir()
            ),
            Refusal::CapParity { role } => write!(
                f,
                "gate (a): the {} cache is cut or longer than the supplement's longest row and no \
                 cap-parity row reads pass",
                role.dir()
            ),
            Refusal::Supplement => write!(
                f,
                "the readiness supplement row is missing, not pass, or from no binary in this fit"
            ),
        }
    }
}

impl From<String> for Refusal {
    fn from(m: String) -> Self {
        Refusal::Record(m)
    }
}

/// Where the gate reads from. Everything else is derived.
pub struct Inputs<'a> {
    pub build_root: &'a Path,
    pub ledger: &'a Path,
    pub prereg: &'a Path,
    pub base: &'a str,
    pub arm: Arm,
}

/// One admitted cache.
#[derive(Debug, Clone)]
pub struct AdmittedCache {
    pub role: Role,
    pub dir: PathBuf,
    pub binary_sha256: String,
    pub report_sha256: String,
    pub layout: Value,
}

/// What [`admit`] proved. Only [`admit`] constructs it.
#[derive(Debug)]
#[non_exhaustive]
pub struct Admitted {
    pub base: String,
    pub arm: Arm,
    pub build_root: PathBuf,
    pub repo_root: PathBuf,
    pub caches: Vec<AdmittedCache>,
    pub binaries: BTreeSet<String>,
    /// The registered pins the loader re-checks its inputs against.
    pub pool_report_sha256: String,
    pub pairs_report_sha256: String,
    pub floor_report_sha256: String,
    /// Rows a head row's caveats and provenance are derived from.
    pub floor_row: Value,
    pub supplement_row: Value,
    pub cap_parity_row: Option<Value>,
    pub bridge_row: Option<Value>,
    pub redaction_row: Value,
}

impl Admitted {
    pub fn cache(&self, role: Role) -> Option<&AdmittedCache> {
        self.caches.iter().find(|c| c.role == role)
    }
}

fn read_json(path: &Path, what: &str) -> Result<(Value, String), Refusal> {
    refuse_training_input(path, what).map_err(Refusal::HeldOut)?;
    let bytes = files::read_bounded(path, MAX_JSON_BYTES, what).map_err(Refusal::Io)?;
    let v = serde_json::from_slice(&bytes)
        .map_err(|e| Refusal::Record(format!("{what} {}: {e}", path.display())))?;
    Ok((v, sha256_hex(&bytes)))
}

/// Every JSON line of a ledger file.
pub fn read_ledger(path: &Path) -> Result<Vec<Value>, Refusal> {
    refuse_training_input(path, "a ledger").map_err(Refusal::HeldOut)?;
    let bytes = files::read_bounded(path, MAX_JSON_BYTES, "ledger").map_err(Refusal::Io)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| Refusal::Record(format!("{}: {e}", path.display())))?;
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            serde_json::from_str(l)
                .map_err(|e| Refusal::Record(format!("{} line {}: {e}", path.display(), i + 1)))
        })
        .collect()
}

fn kind_rows<'a>(rows: &'a [Value], kind: &str) -> Vec<&'a Value> {
    rows.iter().filter(|r| r["kind"] == kind).collect()
}

fn one<'a>(rows: &'a [Value], kind: &str) -> Result<&'a Value, Refusal> {
    match kind_rows(rows, kind).as_slice() {
        [r] => Ok(r),
        other => Err(Refusal::Record(format!(
            "{} ledger rows of kind {kind}; exactly one is required",
            other.len()
        ))),
    }
}

fn s<'a>(v: &'a Value, path: &[&str]) -> Result<&'a str, Refusal> {
    let mut at = v;
    for k in path {
        at = &at[*k];
    }
    at.as_str()
        .ok_or_else(|| Refusal::Record(format!("no string at {}", path.join("."))))
}

fn u(v: &Value, path: &[&str]) -> Result<u64, Refusal> {
    let mut at = v;
    for k in path {
        at = &at[*k];
    }
    at.as_u64()
        .ok_or_else(|| Refusal::Record(format!("no count at {}", path.join("."))))
}

fn is_sha(v: &str) -> bool {
    v.len() == 64
        && v.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn canonical(p: &Path) -> Result<PathBuf, Refusal> {
    std::fs::canonicalize(p).map_err(|e| Refusal::Io(format!("{}: {e}", p.display())))
}

/// Run every check the amendments register, reading no vector, row or label byte.
pub fn admit(inp: &Inputs<'_>) -> Result<Admitted, Refusal> {
    for (p, what) in [
        (inp.build_root, "--build-root"),
        (inp.ledger, "--ledger"),
        (inp.prereg, "--prereg"),
    ] {
        refuse_training_input(p, what).map_err(Refusal::HeldOut)?;
    }
    let repo_root = inp
        .prereg
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| Refusal::Record("--prereg is not campaign/<file> in a repo".into()))?;
    let repo_root = canonical(repo_root)?;
    let (prereg, _) = read_json(inp.prereg, "--prereg")?;
    let ledger = read_ledger(inp.ledger)?;
    let j2_path = inp.ledger.with_file_name("job-model-j2-2026-11-11.jsonl");
    let j2 = read_ledger(&j2_path)?;

    // rule 3: the redaction row exists before any head number.
    let redaction: Vec<&Value> = kind_rows(&ledger, "job-model-j4-heldout-redaction")
        .into_iter()
        .filter(|r| {
            r["report_sha256"]
                .as_str()
                .is_some_and(|v| v.starts_with(REDACTION_PREFIX))
        })
        .collect();
    let [redaction_row] = redaction.as_slice() else {
        return Err(Refusal::RedactionRow {
            found: redaction.len(),
        });
    };

    let cap_pin = s(
        &prereg,
        &[
            "amendment_2026_11_14_j4_cap_parity",
            "rows",
            "pins",
            "report_json_sha256",
        ],
    )?;
    let pins = &prereg["amendment_2026_11_13_j4_answers_and_pins"]["pins"];
    let floor_row = one(&ledger, "job-model-j4-synthetic-floor")?;
    let pairs_row = one(&j2, "job-model-j2-pairs")?;
    let pairs_report = s(pairs_row, &["report_sha256"])?;

    let features = inp.build_root.join("features").join(inp.base);
    let mut roles = vec![Role::Val, Role::Floor];
    if inp.arm.pool().is_some() {
        roles.insert(0, Role::Train);
    }
    let mut caches = Vec::new();
    for role in roles {
        let dir = features.join(role.dir());
        refuse_training_input(&dir, "a feature cache").map_err(Refusal::HeldOut)?;
        let (layout, layout_sha) = read_json(&dir.join("layout.json"), "layout.json")?;
        let (_, report_sha) = read_json(&dir.join("report.json"), "report.json")?;
        let j4 = &layout["j4"];
        let split = j4["split"].as_str().unwrap_or("").to_owned();
        if !j4.is_object() || !["train", "val"].contains(&split.as_str()) {
            return Err(Refusal::LayoutSplit { role, split });
        }
        if j4["report_sha256"] == cap_pin {
            return Err(Refusal::CapRowsFixture { role });
        }
        let source = j4["source"].as_str().unwrap_or("").to_owned();
        if (split.as_str(), source.as_str()) != role.identity() {
            return Err(Refusal::RoleIdentity {
                role,
                split,
                source,
            });
        }
        let report_path = canonical(&dir.join("report.json"))?;
        let kind = role.kind(inp.base);
        let matched: Vec<&Value> = kind_rows(&ledger, &kind)
            .into_iter()
            .filter(|r| {
                r["split"] == split.as_str()
                    && r["identity"]["source"] == source.as_str()
                    && r["report_sha256"] == report_sha.as_str()
                    && r["layout_sha256"] == layout_sha.as_str()
                    && r["report_path"]
                        .as_str()
                        .and_then(|p| std::fs::canonicalize(repo_root.join(p)).ok())
                        .is_some_and(|p| p == report_path)
            })
            .collect();
        let [row] = matched.as_slice() else {
            return Err(Refusal::CacheRow {
                role,
                matches: matched.len(),
            });
        };
        let binary = row["build"]["binary_sha256"]
            .as_str()
            .filter(|v| is_sha(v))
            .ok_or(Refusal::NoBinary { role })?
            .to_owned();
        caches.push(AdmittedCache {
            role,
            dir,
            binary_sha256: binary,
            report_sha256: report_sha,
            layout,
        });
    }

    // (i), (iii): the floor cache is the ledgered floor, whole.
    let floor = caches
        .iter()
        .find(|c| c.role == Role::Floor)
        .ok_or_else(|| Refusal::Record("no floor cache".into()))?;
    let fj4 = &floor.layout["j4"];
    if fj4["report_sha256"] != floor_row["report_sha256"]
        || fj4["inputs"]["rows.jsonl"] != floor_row["rows_jsonl_sha256"]
        || !floor_row["report_sha256"].is_string()
    {
        return Err(Refusal::FloorReport);
    }
    let n_postings = u(&floor.layout, &["n_postings"])?;
    let ledgered = u(floor_row, &["rows"])?;
    if n_postings != ledgered {
        return Err(Refusal::FloorCount {
            n_postings,
            ledgered,
        });
    }

    // (iv), (v): binaries.
    let binaries: BTreeSet<String> = caches.iter().map(|c| c.binary_sha256.clone()).collect();
    let bridge_kind = format!("job-model-j4-binary-bridge-{}", inp.base);
    let bridges = kind_rows(&ledger, &bridge_kind);
    let bridge_row = match bridges.as_slice() {
        [] => None,
        [b] => Some(*b),
        _ => return Err(Refusal::Record(format!("several {bridge_kind} rows"))),
    };
    if binaries.len() > 1 {
        let ok = binaries.len() == 2
            && bridge_row.is_some_and(|b| {
                let named: BTreeSet<String> = b["binaries"]
                    .as_object()
                    .map(|m| {
                        m.values()
                            .filter_map(|v| v.as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                b["verdict"] == "equal"
                    && b["compared_files"] == 11
                    && b["equal_files"] == 11
                    && named == binaries
            });
        if !ok {
            return Err(Refusal::Binaries {
                found: binaries.len(),
            });
        }
    }
    let floor_b2 = floor_row["build"]["qd_span_extract_sha256"].as_str();
    if floor_b2 != Some(floor.binary_sha256.as_str())
        || bridge_row.is_some_and(|b| b["binaries"]["b2"] != floor.binary_sha256.as_str())
    {
        return Err(Refusal::FloorBinary);
    }

    // Pins.
    for c in &caches {
        let j4 = &c.layout["j4"];
        let ok = match c.role {
            Role::Train => {
                j4["report_sha256"] == pins["pool_report_sha256"]
                    && j4["inputs"]["agreed/rows.jsonl"] == pins["agreed_rows_sha256"]
                    && j4["inputs"]["sonnet_single/rows.jsonl"] == pins["sonnet_single_rows_sha256"]
                    && j4["inputs"]["d1_single/rows.jsonl"] == pins["d1_single_rows_sha256"]
                    && pins["pool_report_sha256"].is_string()
            }
            Role::Val => j4["report_sha256"] == pairs_report,
            Role::Floor => true,
        };
        if !ok {
            return Err(Refusal::Pins { role: c.role });
        }
    }

    // Gate (a) and the supplement row.
    let supplement = one(
        &ledger,
        &format!("job-model-j4-ready-supplement-{}", inp.base),
    )
    .map_err(|_| Refusal::Supplement)?;
    let supp_binary = supplement["build"]["binary_sha256"].as_str().unwrap_or("");
    if supplement["verdict"]["verdict"] != "pass" || !binaries.contains(supp_binary) {
        return Err(Refusal::Supplement);
    }
    let longest_selected = u(supplement, &["ours", "supplement_draw", "longest_selected"])?;
    let cap_kind = format!("job-model-j4-cap-parity-{}", inp.base);
    let cap_rows = kind_rows(&ledger, &cap_kind);
    let cap_parity_row = match cap_rows.as_slice() {
        [r] => Some((*r).clone()),
        _ => None,
    };
    for c in &caches {
        let counts = &c.layout["j4"]["counts"];
        let cut = u(counts, &["distinct_token_cut"])?;
        let longest = u(counts, &["longest_full_tokens"])?;
        if (cut > 0 || longest > longest_selected)
            && cap_parity_row
                .as_ref()
                .is_none_or(|r| r["cap_parity"] != "pass")
        {
            return Err(Refusal::CapParity { role: c.role });
        }
    }

    Ok(Admitted {
        base: inp.base.to_owned(),
        arm: inp.arm,
        build_root: inp.build_root.to_path_buf(),
        repo_root,
        pool_report_sha256: s(pins, &["pool_report_sha256"])?.to_owned(),
        pairs_report_sha256: pairs_report.to_owned(),
        floor_report_sha256: s(floor_row, &["report_sha256"])?.to_owned(),
        floor_row: floor_row.clone(),
        supplement_row: supplement.clone(),
        cap_parity_row,
        bridge_row: bridge_row.cloned(),
        redaction_row: (*redaction_row).clone(),
        caches,
        binaries,
    })
}
