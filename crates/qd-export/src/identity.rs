//! Base identity, arm binding and the exported adapter's header identity: the ONE owner of the
//! checks that tie a LoRA run to the base file it trained over (lane QB, Lappi v2 R9, 2026-12-05;
//! the interface is `AUDIT/lappi-v2-2026-12-04/qb/IDENTITY-interface.md`).
//!
//! A twin base (`dequant(Q(W))`, dense bf16) has the same config and dtype map as its source,
//! so only the base FILE's sha256 tells them apart. Every check here is by that sha256.
//!
//! * **The registration** ([`ArmRegistration`]) names each arm's training base: its role (the
//!   source file, a fake-quant twin, or a resident packed file) and the file's sha256. Route (c)
//!   merges into the file the arm trained on, so the one sha is also the arm's merge base.
//! * **Trainers** ([`require_train_base`], then [`require_trainable`]) call these after
//!   hashing the base file and before any device opens. `qd_train::identity` re-exports this
//!   module, so the Metal and CUDA trainers call one implementation.
//! * **The export** ([`require_export_arm`]) holds a checkpoint to its arm and writes
//!   [`AdapterIdentity`] into the adapter header; **the merge**
//!   ([`require_merge_identity`]) reads it back against the base file it folds into.
//!
//! Nothing here is a default: a registration that is a draft, names a sha not yet known
//! (`PENDING`), or leaves a field out is refused, never read as permissive.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

/// The registration's format.
pub const ARM_REGISTRATION_FORMAT: &str = "lappi-arm-registration.v1";
/// The largest registration read.
pub const MAX_REGISTRATION_BYTES: u64 = 1 << 20;
/// The ojas commit this workspace builds against, named in [`IdentityError::NotAvailableAtPin`].
pub const OJAS_PIN: &str = "8850840";

/// The adapter header keys [`AdapterIdentity`] writes (beside
/// `qd_export_checkpoint_layout`).
pub const META_BASE: &str = "qd_export_base_sha256";
pub const META_ARM: &str = "qd_export_arm";
pub const META_RANK: &str = "qd_export_lora_rank";
pub const META_ALPHA: &str = "qd_export_lora_alpha";
/// The four, in the order a refusal names them.
pub const META_KEYS: [&str; 4] = [META_BASE, META_ARM, META_RANK, META_ALPHA];
/// The largest rank and alpha an adapter header may state (the merge's bounds).
pub const MAX_HEADER_RANK: usize = 256;
pub const MAX_HEADER_ALPHA: u32 = 65536;

/// What file an arm trains over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainBaseRole {
    /// The source bf16 file (the 2b.bf16 arm).
    Source,
    /// The dense bf16 fake-quant twin, `dequant(Q(W))`.
    Twin,
    /// The packed quantised file, resident on the device.
    Resident,
}

impl TrainBaseRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Twin => "twin",
            Self::Resident => "resident",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "source" => Some(Self::Source),
            "twin" => Some(Self::Twin),
            "resident" => Some(Self::Resident),
            _ => None,
        }
    }
}

/// A quantised arm's recipe: MLX affine, 4 or 8 bits, group 64.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArmQuant {
    pub scheme: String,
    pub bits: u8,
    pub group_size: u32,
}

/// One arm of a registration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arm {
    pub id: String,
    pub role: TrainBaseRole,
    /// The training base file's sha256 (64 lowercase hex); under route (c) also the merge base.
    pub base_sha256: String,
    pub quant: Option<ArmQuant>,
}

/// A registration's arms, read and checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArmRegistration {
    pub path: PathBuf,
    /// sha256 of the registration file's bytes.
    pub sha256: String,
    pub name: String,
    pub arms: BTreeMap<String, Arm>,
}

/// Which arm of which registration a command binds to (`--registration FILE --arm ID`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArmSelection {
    pub registration: PathBuf,
    pub arm: String,
}

impl ArmSelection {
    /// The registration, read and checked, and the selected arm.
    pub fn resolve(&self) -> Result<(ArmRegistration, Arm), IdentityError> {
        let reg = ArmRegistration::read(&self.registration)?;
        let arm = reg.arm(&self.arm)?.clone();
        Ok((reg, arm))
    }
}

/// What the calling trainer's ojas can write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TrainerCaps {
    /// The FakeQuantBf16 quantizer record a twin run carries (R9a).
    pub quantizer_record: bool,
    /// Training over a resident packed base.
    pub resident: bool,
}

/// The exported adapter's header identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterIdentity {
    pub base_sha256: String,
    pub arm: String,
    pub rank: usize,
    pub alpha: u32,
}

/// Every refusal of this module. Each names the arm and both shas where there are two.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdentityError {
    Read {
        path: String,
        msg: String,
    },
    Format {
        path: String,
        msg: String,
    },
    Draft {
        path: String,
        why: String,
    },
    BadArm {
        arm: String,
        field: String,
        msg: String,
    },
    UnknownArm {
        id: String,
        known: Vec<String>,
    },
    TrainBaseMismatch {
        arm: String,
        expected: String,
        got: String,
    },
    NotAvailableAtPin {
        arm: String,
        role: &'static str,
        what: String,
    },
    QuantRecordOnSourceArm {
        arm: String,
    },
    HeaderPartial {
        missing: Vec<&'static str>,
    },
    HeaderBad {
        key: &'static str,
        msg: String,
    },
    HeaderBaseMismatch {
        header: String,
        base: String,
    },
    HeaderPinMismatch {
        what: &'static str,
        header: String,
        pinned: String,
    },
    HeaderArmMismatch {
        header: String,
        arm: String,
    },
    ProvenanceUnknown {
        arm: String,
        role: &'static str,
    },
}

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, msg } => write!(f, "the arm registration {path}: {msg}"),
            Self::Format { path, msg } => {
                write!(
                    f,
                    "the arm registration {path} is not {ARM_REGISTRATION_FORMAT}: {msg}"
                )
            }
            Self::Draft { path, why } => write!(
                f,
                "the arm registration {path} is a draft ({why}): a run, export or merge binds to a \
                 registration in force, never a draft"
            ),
            Self::BadArm { arm, field, msg } => {
                write!(f, "arm {arm:?}: {field}: {msg}")
            }
            Self::UnknownArm { id, known } => {
                write!(
                    f,
                    "arm {id:?} is not in the registration (its arms: {known:?})"
                )
            }
            Self::TrainBaseMismatch { arm, expected, got } => write!(
                f,
                "train base mismatch for arm {arm:?}: the base file's sha256 is {got}, the arm's \
                 registered base is {expected}"
            ),
            Self::NotAvailableAtPin { arm, role, what } => write!(
                f,
                "arm {arm:?} ({role} base) is not available at this ojas pin ({OJAS_PIN}): {what}"
            ),
            Self::QuantRecordOnSourceArm { arm } => write!(
                f,
                "arm {arm:?} trains over the source base, but the checkpoint's adapters carry an \
                 ojas.adapter.quant.* record (trained over a quantised base)"
            ),
            Self::HeaderPartial { missing } => write!(
                f,
                "the adapter header carries some of the identity keys {META_KEYS:?} but not \
                 {missing:?}: all four or none"
            ),
            Self::HeaderBad { key, msg } => write!(f, "the adapter header's {key}: {msg}"),
            Self::HeaderBaseMismatch { header, base } => write!(
                f,
                "adapter header base mismatch: the adapter was exported from a checkpoint trained \
                 over {header} ({META_BASE}), but the base file merged into is {base}"
            ),
            Self::HeaderPinMismatch {
                what,
                header,
                pinned,
            } => write!(
                f,
                "the adapter header's {what} is {header}, the merge is pinned to {pinned}"
            ),
            Self::HeaderArmMismatch { header, arm } => write!(
                f,
                "the adapter header names arm {header:?} ({META_ARM}), the merge is bound to arm \
                 {arm:?}"
            ),
            Self::ProvenanceUnknown { arm, role } => write!(
                f,
                "provenance unknown: the adapter carries no identity header ({META_KEYS:?}), so \
                 nothing ties it to arm {arm:?}'s {role} base; only an adapter exported by \
                 qd-export-checkpoint merges into a non-source base"
            ),
        }
    }
}

impl std::error::Error for IdentityError {}

fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

impl ArmRegistration {
    /// Read and check a registration. Refusal order: unreadable or over
    /// [`MAX_REGISTRATION_BYTES`]; not JSON or not [`ARM_REGISTRATION_FORMAT`]; a draft (the
    /// file name contains `.DRAFT.`, `status` contains `DRAFT`, or `"draft": true`); an empty
    /// arms table; then each arm's fields; then two arms naming one training base file (ruling
    /// R9e: a row resolves to the ONE arm whose train base sha256 is the row's).
    pub fn read(path: &Path) -> Result<Self, IdentityError> {
        let shown = path.display().to_string();
        let read_err = |msg: String| IdentityError::Read {
            path: shown.clone(),
            msg,
        };
        // The crate's one bounded reader: a regular file only, at most the bound plus one byte.
        let bytes =
            crate::export::read_bounded(path, crate::RefusalKind::Io, MAX_REGISTRATION_BYTES)
                .map_err(|e| read_err(e.detail))?;
        let format_err = |msg: String| IdentityError::Format {
            path: shown.clone(),
            msg,
        };
        let v: Value =
            serde_json::from_slice(&bytes).map_err(|e| format_err(format!("not JSON: {e}")))?;
        let format = v.get("format").and_then(Value::as_str);
        if format != Some(ARM_REGISTRATION_FORMAT) {
            return Err(format_err(format!("format is {format:?}")));
        }
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let status = v.get("status").and_then(Value::as_str).ok_or_else(|| {
            format_err(
                "status is missing or not a string: a registration states its status, so a \
                 draft cannot pass by leaving it out"
                    .into(),
            )
        })?;
        let draft_why = if file_name.contains(".DRAFT.") {
            Some(format!("its file name {file_name:?} contains .DRAFT."))
        } else if status.contains("DRAFT") {
            Some("its status says DRAFT".to_owned())
        } else if v.get("draft").and_then(Value::as_bool) == Some(true) {
            Some("\"draft\": true".to_owned())
        } else {
            None
        };
        if let Some(why) = draft_why {
            return Err(IdentityError::Draft { path: shown, why });
        }
        let name = v
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
            .ok_or_else(|| format_err("no name".into()))?
            .to_owned();
        let table = v
            .get("arms")
            .and_then(Value::as_object)
            .ok_or_else(|| format_err("no arms object".into()))?;
        if table.is_empty() {
            return Err(format_err("the arms table is empty".into()));
        }
        let mut arms = BTreeMap::new();
        for (id, a) in table {
            arms.insert(id.clone(), parse_arm(id, a)?);
        }
        // Every sha here already parsed as 64 lowercase hex, so a PENDING sha never reaches this
        // comparison and never matches another arm.
        let mut by_sha: BTreeMap<&str, &str> = BTreeMap::new();
        for (id, arm) in &arms {
            if let Some(first) = by_sha.insert(arm.base_sha256.as_str(), id.as_str()) {
                return Err(IdentityError::BadArm {
                    arm: id.clone(),
                    field: "train_base.safetensors_sha256".into(),
                    msg: format!(
                        "{} is also the train base of arm {first:?}; one table names each training \
                         base file once, so a row's base sha resolves to one arm (ruling R9e)",
                        arm.base_sha256
                    ),
                });
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            sha256: sha256_hex(&bytes),
            name,
            arms,
        })
    }

    /// The arm named `id`.
    pub fn arm(&self, id: &str) -> Result<&Arm, IdentityError> {
        self.arms.get(id).ok_or_else(|| IdentityError::UnknownArm {
            id: id.to_owned(),
            known: self.arms.keys().cloned().collect(),
        })
    }
}

fn parse_arm(id: &str, a: &Value) -> Result<Arm, IdentityError> {
    let bad = |field: &str, msg: String| IdentityError::BadArm {
        arm: id.to_owned(),
        field: field.to_owned(),
        msg,
    };
    if id.is_empty() {
        return Err(bad("id", "empty".into()));
    }
    let tb = a
        .get("train_base")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("train_base", "missing or not an object".into()))?;
    let role_text = tb.get("role").and_then(Value::as_str);
    let role = role_text.and_then(TrainBaseRole::parse).ok_or_else(|| {
        bad(
            "train_base.role",
            format!("{role_text:?} is not source, twin or resident"),
        )
    })?;
    let sha = tb.get("safetensors_sha256").and_then(Value::as_str);
    let base_sha256 = sha
        .filter(|s| is_hex64(s))
        .ok_or_else(|| {
            bad(
                "train_base.safetensors_sha256",
                format!("{sha:?} is not 64 lowercase hex (a pending sha binds nothing)"),
            )
        })?
        .to_owned();
    let quant = match a.get("quant") {
        None => return Err(bad("quant", "missing (null for an unquantised arm)".into())),
        Some(Value::Null) => None,
        Some(q) => {
            let scheme = q.get("scheme").and_then(Value::as_str);
            if scheme != Some("affine") {
                return Err(bad("quant.scheme", format!("{scheme:?}, not \"affine\"")));
            }
            let bits = q.get("bits").and_then(Value::as_u64);
            let bits = match bits {
                Some(4) => 4,
                Some(8) => 8,
                other => return Err(bad("quant.bits", format!("{other:?}, not 4 or 8"))),
            };
            let group = q.get("group_size").and_then(Value::as_u64);
            if group != Some(64) {
                return Err(bad("quant.group_size", format!("{group:?}, not 64")));
            }
            Some(ArmQuant {
                scheme: "affine".into(),
                bits,
                group_size: 64,
            })
        }
    };
    match (role, &quant) {
        (TrainBaseRole::Source, Some(_)) => {
            return Err(bad("quant", "a source-base arm has quant null".into()));
        }
        (TrainBaseRole::Twin | TrainBaseRole::Resident, None) => {
            return Err(bad(
                "quant",
                format!("a {} base is quantised; quant is required", role.as_str()),
            ));
        }
        _ => {}
    }
    Ok(Arm {
        id: id.to_owned(),
        role,
        base_sha256,
        quant,
    })
}

/// Trainer, step 1: the base file the trainer hashed is the arm's training base.
pub fn require_train_base(arm: &Arm, base_file_sha256: &str) -> Result<(), IdentityError> {
    if base_file_sha256 != arm.base_sha256 {
        return Err(IdentityError::TrainBaseMismatch {
            arm: arm.id.clone(),
            expected: arm.base_sha256.clone(),
            got: base_file_sha256.to_owned(),
        });
    }
    Ok(())
}

/// Trainer, step 2 (after [`require_train_base`]): this trainer can produce what the arm's role
/// needs. A twin run carries the FakeQuantBf16 quantizer record (R9a); a resident run needs the
/// resident provider.
pub fn require_trainable(arm: &Arm, caps: TrainerCaps) -> Result<(), IdentityError> {
    let what = match arm.role {
        TrainBaseRole::Source => return Ok(()),
        TrainBaseRole::Twin if caps.quantizer_record => return Ok(()),
        TrainBaseRole::Resident if caps.resident => return Ok(()),
        TrainBaseRole::Twin => {
            "a twin run's checkpoint carries the FakeQuantBf16 quantizer record (R9a), and this \
             trainer opens its base with no quantizer record"
        }
        TrainBaseRole::Resident => {
            "a resident run trains over the packed base loaded resident (ojas-model \
             load_hf_q8_pinned), and this trainer has no resident provider"
        }
    };
    Err(IdentityError::NotAvailableAtPin {
        arm: arm.id.clone(),
        role: arm.role.as_str(),
        what: what.to_owned(),
    })
}

/// Export: the checkpoint's `ojas.adapter.base_sha256` is the arm's, and its quantizer record
/// fits the arm's role. Order: the sha first, then the record.
pub fn require_export_arm(
    arm: &Arm,
    ckpt_base_sha256: &str,
    ckpt_has_quant_record: bool,
) -> Result<(), IdentityError> {
    require_train_base(arm, ckpt_base_sha256)?;
    match arm.role {
        TrainBaseRole::Source if ckpt_has_quant_record => {
            Err(IdentityError::QuantRecordOnSourceArm {
                arm: arm.id.clone(),
            })
        }
        TrainBaseRole::Source => Ok(()),
        TrainBaseRole::Twin | TrainBaseRole::Resident => Err(IdentityError::NotAvailableAtPin {
            arm: arm.id.clone(),
            role: arm.role.as_str(),
            what: "this export reads only whether the checkpoint carries a quantizer record, \
                   not its storage and bits, so it cannot hold a FakeQuantBf16 checkpoint to a \
                   twin arm or a ResidentPacked one to a resident arm"
                .to_owned(),
        }),
    }
}

impl AdapterIdentity {
    /// The four header keys.
    pub fn to_metadata(&self) -> BTreeMap<String, String> {
        [
            (META_BASE.to_owned(), self.base_sha256.clone()),
            (META_ARM.to_owned(), self.arm.clone()),
            (META_RANK.to_owned(), self.rank.to_string()),
            (META_ALPHA.to_owned(), self.alpha.to_string()),
        ]
        .into()
    }

    /// `None` when none of the four keys is present (a legacy or J-track adapter); all four,
    /// each valid, otherwise. Some but not all is refused.
    pub fn from_metadata(meta: &BTreeMap<String, String>) -> Result<Option<Self>, IdentityError> {
        let missing: Vec<&'static str> = META_KEYS
            .iter()
            .copied()
            .filter(|k| !meta.contains_key(*k))
            .collect();
        if missing.len() == META_KEYS.len() {
            return Ok(None);
        }
        if !missing.is_empty() {
            return Err(IdentityError::HeaderPartial { missing });
        }
        let base_sha256 = meta[META_BASE].clone();
        if !is_hex64(&base_sha256) {
            return Err(IdentityError::HeaderBad {
                key: META_BASE,
                msg: format!("{base_sha256:?} is not 64 lowercase hex"),
            });
        }
        let arm = meta[META_ARM].clone();
        if arm.is_empty() {
            return Err(IdentityError::HeaderBad {
                key: META_ARM,
                msg: "empty".into(),
            });
        }
        let rank_text = &meta[META_RANK];
        let rank = rank_text
            .parse::<usize>()
            .ok()
            .filter(|r| (1..=MAX_HEADER_RANK).contains(r) && r.to_string() == *rank_text)
            .ok_or_else(|| IdentityError::HeaderBad {
                key: META_RANK,
                msg: format!("{rank_text:?} is not a rank in 1..={MAX_HEADER_RANK}"),
            })?;
        let alpha_text = &meta[META_ALPHA];
        let alpha = alpha_text
            .parse::<u32>()
            .ok()
            .filter(|a| (1..=MAX_HEADER_ALPHA).contains(a) && a.to_string() == *alpha_text)
            .ok_or_else(|| IdentityError::HeaderBad {
                key: META_ALPHA,
                msg: format!("{alpha_text:?} is not a whole alpha in 1..={MAX_HEADER_ALPHA}"),
            })?;
        Ok(Some(Self {
            base_sha256,
            arm,
            rank,
            alpha,
        }))
    }
}

/// Merge: the adapter's header identity against the base file merged into, the pins, and the arm
/// when one is given. With a header: its base is the base file, its rank and alpha the pins, and
/// with an arm, the base file is the arm's and the header names that arm. With no header: refused
/// for an arm whose base is not the source (provenance unknown); with no header and no arm, the
/// legacy path passes (J-track adapters, whose train-row pins tie the base). A resident arm is
/// refused at this pin.
pub fn require_merge_identity(
    header: Option<&AdapterIdentity>,
    base_file_sha256: &str,
    rank: usize,
    alpha: u32,
    arm: Option<&Arm>,
) -> Result<(), IdentityError> {
    if let Some(a) = arm
        && a.role == TrainBaseRole::Resident
    {
        return Err(IdentityError::NotAvailableAtPin {
            arm: a.id.clone(),
            role: a.role.as_str(),
            what: "route (c) for a resident run merges into its twin, a pin-stage rule".to_owned(),
        });
    }
    match header {
        Some(h) => {
            if h.base_sha256 != base_file_sha256 {
                return Err(IdentityError::HeaderBaseMismatch {
                    header: h.base_sha256.clone(),
                    base: base_file_sha256.to_owned(),
                });
            }
            if h.rank != rank {
                return Err(IdentityError::HeaderPinMismatch {
                    what: "lora rank",
                    header: h.rank.to_string(),
                    pinned: rank.to_string(),
                });
            }
            if h.alpha != alpha {
                return Err(IdentityError::HeaderPinMismatch {
                    what: "lora alpha",
                    header: h.alpha.to_string(),
                    pinned: alpha.to_string(),
                });
            }
            if let Some(a) = arm {
                require_train_base(a, base_file_sha256)?;
                if h.arm != a.id {
                    return Err(IdentityError::HeaderArmMismatch {
                        header: h.arm.clone(),
                        arm: a.id.clone(),
                    });
                }
            }
            Ok(())
        }
        None => match arm {
            Some(a) if a.role != TrainBaseRole::Source => Err(IdentityError::ProvenanceUnknown {
                arm: a.id.clone(),
                role: a.role.as_str(),
            }),
            Some(a) => require_train_base(a, base_file_sha256),
            None => Ok(()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const T8: &str = "2222222222222222222222222222222222222222222222222222222222222222";
    const T4: &str = "3333333333333333333333333333333333333333333333333333333333333333";
    /// The packed q8 file a resident arm trains over: a different file from the q8 twin.
    const P8: &str = "4444444444444444444444444444444444444444444444444444444444444444";

    /// A fresh directory per call: tests run in parallel and several read `good`, so a shared
    /// name let one test's remove race another's read (seen in the qb-red hold).
    fn dir(tag: &str) -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("qd-identity-{tag}-{}-{n}", std::process::id()));
        let _ignored = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn good() -> Value {
        serde_json::json!({
            "format": ARM_REGISTRATION_FORMAT, "name": "synthetic", "status": "test fixture",
            "arms": {
                "2b.bf16": {"train_base": {"role": "source", "safetensors_sha256": S}, "quant": null},
                "2b.q8.affine-g64": {"train_base": {"role": "twin", "safetensors_sha256": T8},
                                     "quant": {"scheme": "affine", "bits": 8, "group_size": 64}},
                "2b.q4.affine-g64": {"train_base": {"role": "twin", "safetensors_sha256": T4},
                                     "quant": {"scheme": "affine", "bits": 4, "group_size": 64}},
                "2b.q8.resident": {"train_base": {"role": "resident", "safetensors_sha256": P8},
                                   "quant": {"scheme": "affine", "bits": 8, "group_size": 64}}
            }
        })
    }

    fn write(tag: &str, name: &str, v: &Value) -> PathBuf {
        let p = dir(tag).join(name);
        std::fs::write(&p, serde_json::to_vec(v).unwrap()).unwrap();
        p
    }

    fn reg() -> ArmRegistration {
        ArmRegistration::read(&write("good", "reg.json", &good())).unwrap()
    }

    #[test]
    fn a_good_registration_reads_every_arm() {
        let r = reg();
        assert_eq!(r.arms.len(), 4);
        assert_eq!(r.arm("2b.bf16").unwrap().role, TrainBaseRole::Source);
        assert_eq!(
            r.arm("2b.q4.affine-g64")
                .unwrap()
                .quant
                .as_ref()
                .unwrap()
                .bits,
            4
        );
        assert!(matches!(
            r.arm("2b.q2"),
            Err(IdentityError::UnknownArm { .. })
        ));
    }

    #[test]
    fn a_draft_is_refused_by_name_status_or_flag() {
        let e = ArmRegistration::read(&write("d1", "reg.DRAFT.json", &good())).unwrap_err();
        assert!(matches!(e, IdentityError::Draft { .. }), "{e}");
        let mut v = good();
        v["status"] = "DRAFT. NOT IN FORCE.".into();
        let e = ArmRegistration::read(&write("d2", "reg.json", &v)).unwrap_err();
        assert!(matches!(e, IdentityError::Draft { .. }), "{e}");
        let mut v = good();
        v["draft"] = true.into();
        let e = ArmRegistration::read(&write("d3", "reg.json", &v)).unwrap_err();
        assert!(matches!(e, IdentityError::Draft { .. }), "{e}");
    }

    #[test]
    fn a_pending_or_malformed_sha_and_inconsistent_quant_are_refused() {
        let cases: [(&str, Value); 6] = [
            (
                "/arms/2b.bf16/train_base/safetensors_sha256",
                "PENDING".into(),
            ),
            (
                "/arms/2b.bf16/train_base/safetensors_sha256",
                "A".repeat(64).into(),
            ),
            ("/arms/2b.bf16/train_base/role", "packed".into()),
            (
                "/arms/2b.bf16/quant",
                serde_json::json!({"scheme": "affine", "bits": 8, "group_size": 64}),
            ),
            ("/arms/2b.q8.affine-g64/quant", Value::Null),
            ("/arms/2b.q8.affine-g64/quant/bits", 2.into()),
        ];
        for (n, (ptr, val)) in cases.into_iter().enumerate() {
            let mut v = good();
            *v.pointer_mut(ptr).unwrap() = val;
            let e = ArmRegistration::read(&write(&format!("bad{n}"), "reg.json", &v)).unwrap_err();
            assert!(matches!(e, IdentityError::BadArm { .. }), "{ptr}: {e}");
        }
        let mut v = good();
        v["arms"]["2b.bf16"]
            .as_object_mut()
            .unwrap()
            .remove("quant");
        let e = ArmRegistration::read(&write("noquant", "reg.json", &v)).unwrap_err();
        assert!(matches!(e, IdentityError::BadArm { .. }), "{e}");
        let mut v = good();
        v["format"] = "other".into();
        assert!(matches!(
            ArmRegistration::read(&write("fmt", "reg.json", &v)),
            Err(IdentityError::Format { .. })
        ));
        let mut v = good();
        v["arms"] = serde_json::json!({});
        assert!(matches!(
            ArmRegistration::read(&write("empty", "reg.json", &v)),
            Err(IdentityError::Format { .. })
        ));
    }

    /// Ruling R9e: a row resolves to the ONE arm whose train base sha256 is the row's, so one
    /// table may not name a file twice. A PENDING sha is refused as itself first and so never
    /// takes part in the comparison.
    #[test]
    fn two_arms_over_one_train_base_are_refused_naming_both() {
        for (n, (dup_arm, sha)) in [("2b.q4.affine-g64", T8), ("2b.q8.affine-g64", S)]
            .into_iter()
            .enumerate()
        {
            let mut v = good();
            v["arms"][dup_arm]["train_base"]["safetensors_sha256"] = sha.into();
            let e = ArmRegistration::read(&write(&format!("dup{n}"), "reg.json", &v)).unwrap_err();
            let m = e.to_string();
            assert!(
                matches!(&e, IdentityError::BadArm { field, .. } if field == "train_base.safetensors_sha256"),
                "{m}"
            );
            assert!(m.contains(dup_arm) && m.contains(sha), "{m}");
            let other = if sha == T8 {
                "2b.q8.affine-g64"
            } else {
                "2b.bf16"
            };
            assert!(m.contains(other), "names both arms: {m}");
        }
        let mut v = good();
        v["arms"]["2b.q8.affine-g64"]["train_base"]["safetensors_sha256"] = "PENDING".into();
        v["arms"]["2b.q4.affine-g64"]["train_base"]["safetensors_sha256"] = "PENDING".into();
        let e = ArmRegistration::read(&write("dup-pending", "reg.json", &v)).unwrap_err();
        let m = e.to_string();
        assert!(
            m.contains("PENDING") && m.contains("not 64 lowercase hex"),
            "{m}"
        );
    }

    /// A draft cannot hide behind an absent status: one that is missing or not a string is refused.
    #[test]
    fn a_status_that_is_missing_or_not_a_string_is_refused() {
        for (n, status) in [None, Some(Value::from(5)), Some(Value::Null)]
            .into_iter()
            .enumerate()
        {
            let mut v = good();
            match status {
                None => {
                    v.as_object_mut().unwrap().remove("status");
                }
                Some(s) => v["status"] = s,
            }
            let e = ArmRegistration::read(&write(&format!("st{n}"), "reg.json", &v)).unwrap_err();
            assert!(matches!(e, IdentityError::Format { .. }), "{e}");
            assert!(e.to_string().contains("status"), "{e}");
        }
    }

    /// A device, pipe or directory is refused before a byte is read.
    #[test]
    fn a_registration_that_is_not_a_regular_file_is_refused_unread() {
        let e = ArmRegistration::read(Path::new("/dev/null")).unwrap_err();
        assert!(
            matches!(&e, IdentityError::Read { msg, .. } if msg.contains("not a file")),
            "{e}"
        );
        let e = ArmRegistration::read(&dir("isdir")).unwrap_err();
        assert!(matches!(e, IdentityError::Read { .. }), "{e}");
    }

    #[test]
    fn the_trainer_checks_the_sha_before_the_pin() {
        let r = reg();
        let bf16 = r.arm("2b.bf16").unwrap();
        let q8 = r.arm("2b.q8.affine-g64").unwrap();
        let e = require_train_base(bf16, T8).unwrap_err();
        let m = e.to_string();
        assert!(
            m.contains(S) && m.contains(T8) && m.contains("2b.bf16"),
            "{m}"
        );
        require_train_base(q8, T8).unwrap();
        // The right file for a twin arm is refused only by the pin, and only after the sha.
        assert!(matches!(
            require_trainable(q8, TrainerCaps::default()),
            Err(IdentityError::NotAvailableAtPin { .. })
        ));
        require_trainable(
            q8,
            TrainerCaps {
                quantizer_record: true,
                resident: false,
            },
        )
        .unwrap();
        require_trainable(bf16, TrainerCaps::default()).unwrap();
        let res = r.arm("2b.q8.resident").unwrap();
        assert!(
            require_trainable(
                res,
                TrainerCaps {
                    quantizer_record: true,
                    resident: false
                }
            )
            .is_err()
        );
    }

    #[test]
    fn the_export_checks_the_sha_then_the_record() {
        let r = reg();
        let bf16 = r.arm("2b.bf16").unwrap();
        let q8 = r.arm("2b.q8.affine-g64").unwrap();
        assert!(matches!(
            require_export_arm(bf16, T8, false),
            Err(IdentityError::TrainBaseMismatch { .. })
        ));
        assert!(matches!(
            require_export_arm(bf16, S, true),
            Err(IdentityError::QuantRecordOnSourceArm { .. })
        ));
        require_export_arm(bf16, S, false).unwrap();
        assert!(matches!(
            require_export_arm(q8, S, true),
            Err(IdentityError::TrainBaseMismatch { .. })
        ));
        assert!(matches!(
            require_export_arm(q8, T8, true),
            Err(IdentityError::NotAvailableAtPin { .. })
        ));
    }

    #[test]
    fn the_header_round_trips_and_partial_or_bad_keys_are_refused() {
        let id = AdapterIdentity {
            base_sha256: S.into(),
            arm: "2b.bf16".into(),
            rank: 16,
            alpha: 16,
        };
        let meta = id.to_metadata();
        assert_eq!(
            AdapterIdentity::from_metadata(&meta).unwrap(),
            Some(id.clone())
        );
        assert_eq!(
            AdapterIdentity::from_metadata(&BTreeMap::new()).unwrap(),
            None
        );
        let mut partial = meta.clone();
        partial.remove(META_ALPHA);
        assert!(matches!(
            AdapterIdentity::from_metadata(&partial),
            Err(IdentityError::HeaderPartial { .. })
        ));
        for (k, v) in [
            (META_BASE, "xyz"),
            (META_RANK, "016"),
            (META_RANK, "0"),
            (META_ALPHA, "1.5"),
            (META_ARM, ""),
        ] {
            let mut m = meta.clone();
            m.insert(k.into(), v.into());
            assert!(
                matches!(
                    AdapterIdentity::from_metadata(&m),
                    Err(IdentityError::HeaderBad { .. })
                ),
                "{k}={v}"
            );
        }
    }

    #[test]
    fn the_merge_ties_header_base_pins_and_arm() {
        let r = reg();
        let bf16 = r.arm("2b.bf16").unwrap();
        let q8 = r.arm("2b.q8.affine-g64").unwrap();
        let twin_trained = AdapterIdentity {
            base_sha256: T8.into(),
            arm: q8.id.clone(),
            rank: 16,
            alpha: 16,
        };
        let source_trained = AdapterIdentity {
            base_sha256: S.into(),
            arm: bf16.id.clone(),
            rank: 16,
            alpha: 16,
        };
        // Both directions, with or without an arm.
        let e = require_merge_identity(Some(&twin_trained), S, 16, 16, None).unwrap_err();
        assert!(matches!(e, IdentityError::HeaderBaseMismatch { .. }), "{e}");
        assert!(e.to_string().contains(S) && e.to_string().contains(T8));
        let e = require_merge_identity(Some(&source_trained), T8, 16, 16, None).unwrap_err();
        assert!(matches!(e, IdentityError::HeaderBaseMismatch { .. }), "{e}");
        require_merge_identity(Some(&source_trained), S, 16, 16, Some(bf16)).unwrap();
        assert!(matches!(
            require_merge_identity(Some(&source_trained), S, 16, 32, None),
            Err(IdentityError::HeaderPinMismatch { .. })
        ));
        assert!(matches!(
            require_merge_identity(Some(&source_trained), S, 8, 16, None),
            Err(IdentityError::HeaderPinMismatch { .. })
        ));
        // An arm whose base is another file, and a header naming another arm.
        assert!(matches!(
            require_merge_identity(Some(&twin_trained), T8, 16, 16, Some(bf16)),
            Err(IdentityError::TrainBaseMismatch { .. })
        ));
        let renamed = AdapterIdentity {
            arm: "2b.q4.affine-g64".into(),
            ..twin_trained.clone()
        };
        assert!(matches!(
            require_merge_identity(Some(&renamed), T8, 16, 16, Some(q8)),
            Err(IdentityError::HeaderArmMismatch { .. })
        ));
        require_merge_identity(Some(&twin_trained), T8, 16, 16, Some(q8)).unwrap();
        // No header: refused into a twin arm, legacy path otherwise.
        assert!(matches!(
            require_merge_identity(None, T8, 16, 16, Some(q8)),
            Err(IdentityError::ProvenanceUnknown { .. })
        ));
        require_merge_identity(None, S, 16, 16, Some(bf16)).unwrap();
        assert!(matches!(
            require_merge_identity(None, T8, 16, 16, Some(bf16)),
            Err(IdentityError::TrainBaseMismatch { .. })
        ));
        require_merge_identity(None, T8, 16, 16, None).unwrap();
        let res = r.arm("2b.q8.resident").unwrap();
        assert!(matches!(
            require_merge_identity(Some(&twin_trained), T8, 16, 16, Some(res)),
            Err(IdentityError::NotAvailableAtPin { .. })
        ));
    }

    /// The lane's committed arms draft binds nothing: refused as a draft, and with the draft marks
    /// removed it is still refused on its PENDING twin sha.
    #[test]
    fn the_committed_qbase_arms_draft_is_refused() {
        let committed = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../AUDIT/lappi-v2-2026-12-04/qb/lappi-d-qbase-arms.DRAFT.json");
        assert!(matches!(
            ArmRegistration::read(&committed),
            Err(IdentityError::Draft { .. })
        ));
        let mut v: Value = serde_json::from_slice(&std::fs::read(&committed).unwrap()).unwrap();
        v["status"] = Value::String("in force".into());
        v["draft"] = Value::Bool(false);
        let dir = std::env::temp_dir().join(format!("qb-arms-draft-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let undrafted = dir.join("arms.json");
        std::fs::write(&undrafted, v.to_string()).unwrap();
        match ArmRegistration::read(&undrafted) {
            Err(IdentityError::BadArm { field, .. }) => {
                assert_eq!(field, "train_base.safetensors_sha256")
            }
            other => panic!("a PENDING twin sha must be refused, got {other:?}"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The pin a refusal names is the ojas commit upstream.lock.json locks this workspace to.
    #[test]
    fn the_named_pin_is_the_locked_ojas_commit() {
        let lock =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream.lock.json");
        let v: Value = serde_json::from_slice(&std::fs::read(&lock).unwrap()).unwrap();
        let rev = v["ojas"]["revision"].as_str().unwrap();
        assert!(
            OJAS_PIN.len() >= 7 && rev.starts_with(OJAS_PIN),
            "OJAS_PIN {OJAS_PIN} is not the locked ojas {rev}"
        );
    }
}
