//! The rule that real Vani rows train only on the Mac, and only into a private adapter (owner
//! ruling 12), owned once here, in the lowest crate both the training door
//! ([`crate::held_out::open_training_manifest`]) and `qd_preflight::pool_policy` can see.
//! `pool_policy` re-exports these items and keeps its exception tables; the door applies the rule
//! with no exception path: a manifest holding any `vani-agreed` entry opens only for
//! [`RunTarget::Mac`] and only when it states `adapter_visibility: "private"`.
//!
//! Security impact: narrows only. A trainer opened on real rows with a non-Mac target, which
//! nothing at the door refused before, is refused; nothing refused before is admitted.

use serde_json::Value;

/// The source id of a row both Vani teachers agreed on (`qd_prep::vani_pool` writes it).
pub const VANI_AGREED_SOURCE: &str = "vani-agreed";

/// The `--run-target` prefix of a cloud-train-rows exception.
pub const CLOUD_TRAIN_ROWS_PREFIX: &str = "cloud-train-rows:";

/// A manifest the policy cannot be read from. Never a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyError(pub String);

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    Public,
    Private,
}

/// The manifest's `adapter_visibility`: absent is public, a bad value is an error.
pub fn parse_visibility(field: Option<&Value>) -> Result<Visibility, PolicyError> {
    match field {
        None | Some(Value::Null) => Ok(Visibility::Public),
        Some(Value::String(s)) if s == "public" => Ok(Visibility::Public),
        Some(Value::String(s)) if s == "private" => Ok(Visibility::Private),
        Some(other) => Err(PolicyError(format!(
            "adapter_visibility must be \"public\" or \"private\" (or absent, read as public), got {other}"
        ))),
    }
}

/// A source id (or `source`, or licence id) that names the real-Vani row source: the agreed
/// source itself or a sub-source under it (`vani-agreed/role_fit`, `vani-agreed:seniority`).
pub fn is_vani_agreed(source: &str) -> bool {
    let key = source.trim().to_lowercase();
    key.strip_prefix(VANI_AGREED_SOURCE)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(['/', ':', '.', '-', '_', ' ']))
}

/// Whether one manifest entry is a `vani-agreed` row, read from its `source_id`, its
/// `licence_id` and its optional string `source`. The one reading both the door and
/// `pool_policy::scan_manifest` use.
pub fn entry_is_vani_agreed(source_id: &str, licence_id: &str, source: Option<&str>) -> bool {
    is_vani_agreed(source_id) || is_vani_agreed(licence_id) || source.is_some_and(is_vani_agreed)
}

/// Where a run trains. A run whose target is not stated is neither: see
/// `pool_policy::check_run_target`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunTarget {
    Mac,
    Cloud,
    /// `cloud-train-rows:<exception id>`. The id is carried as stated and judged by
    /// `pool_policy::check_cloud_train_rows`, so a wrong id is a refusal with a reason, not a usage error.
    CloudTrainRows {
        exception: String,
    },
}

impl RunTarget {
    pub fn parse(raw: &str) -> Result<Self, PolicyError> {
        match raw {
            "mac" => Ok(RunTarget::Mac),
            "cloud" => Ok(RunTarget::Cloud),
            other => match other.strip_prefix(CLOUD_TRAIN_ROWS_PREFIX) {
                Some(id) if !id.trim().is_empty() => Ok(RunTarget::CloudTrainRows {
                    exception: id.to_owned(),
                }),
                Some(_) => Err(PolicyError(
                    "run target 'cloud-train-rows:' names no exception id".into(),
                )),
                None => Err(PolicyError(format!(
                    "run target must be 'mac', 'cloud' or 'cloud-train-rows:<exception id>', got {other:?}"
                ))),
            },
        }
    }

    /// The text [`RunTarget::parse`] reads back.
    pub fn render(&self) -> String {
        match self {
            RunTarget::Mac => "mac".to_owned(),
            RunTarget::Cloud => "cloud".to_owned(),
            RunTarget::CloudTrainRows { exception } => {
                format!("{CLOUD_TRAIN_ROWS_PREFIX}{exception}")
            }
        }
    }

    /// The target of the process asking, from what it was built for: [`RunTarget::Mac`] for a
    /// macOS build, [`RunTarget::Cloud`] for anything else. Every production caller of the door
    /// passes this, so no flag can state Mac on a host that is not one.
    pub fn this_host() -> Self {
        if cfg!(target_os = "macos") {
            RunTarget::Mac
        } else {
            RunTarget::Cloud
        }
    }
}

/// The door's rule for one manifest: `Ok` when it holds no `vani-agreed` entry, or holds some
/// and the target is the Mac and the manifest states `adapter_visibility: "private"`. `Err` names
/// the refusal. No exception is looked up here: every target other than the Mac is refused.
pub fn check_mac_only<'a>(
    entries: impl IntoIterator<Item = (&'a str, &'a str, Option<&'a str>)>,
    visibility: Option<&Value>,
    target: &RunTarget,
) -> Result<(), String> {
    let n = entries
        .into_iter()
        .filter(|(s, l, src)| entry_is_vani_agreed(s, l, *src))
        .count();
    if n == 0 {
        return Ok(());
    }
    if *target != RunTarget::Mac {
        return Err(format!(
            "{n} {VANI_AGREED_SOURCE} rows and the run target is {}: real Vani rows train only on \
             the Mac (ruling 12), and the training door has no exception path",
            target.render()
        ));
    }
    match parse_visibility(visibility) {
        Ok(Visibility::Private) => Ok(()),
        Ok(Visibility::Public) => Err(format!(
            "{n} {VANI_AGREED_SOURCE} rows and the manifest's adapter_visibility is public or \
             absent (absent reads as public): such rows train only a private adapter"
        )),
        Err(e) => Err(format!("{n} {VANI_AGREED_SOURCE} rows and {e}")),
    }
}
