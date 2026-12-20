//! Preflight attestation verification for `qd-train-metal`.
//!
//! Portable across Linux and macOS so direct invocation without a valid attestation emitted by
//! `qd-train-launch` is refused before opening any shard tensor or GPU.

use qd_preflight::attestation::{
    PreflightAttestation, resolve_attestation_path, verify_attestation_file,
};

use crate::args::TrainArgs;

/// Verify that `args` carries a valid preflight attestation bound to `args.manifest` and
/// `args.shards`, and that `--unpinned-ojas` was not requested.
pub fn verify_for_metal(args: &TrainArgs) -> Result<PreflightAttestation, String> {
    if args.unpinned_ojas {
        return Err(
            "refused: --unpinned-ojas is blocked under preflight attestation enforcement; \
             unpinned builds cannot receive a passing attestation"
                .to_owned(),
        );
    }
    let att_path = resolve_attestation_path(args.preflight_attestation.as_deref())?;
    verify_attestation_file(&att_path, "qd-train-metal", &args.manifest, &args.shards)
}
