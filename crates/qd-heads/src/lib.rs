//! `qd-heads`: J4's step-6 head trainer (`amendment_2026_11_14_j4_head_trainer`,
//! `AUDIT/job-model-2026-11-09/fable-ruling-2026-11-14-j4-head-trainer.md`).
//!
//! * `gate`: `gate::admit` runs every registered refusal on layouts, reports, ledgers and the
//!   pre-registration, and returns the `gate::Admitted` token.
//! * `load`: with that token, the only code that opens vectors, rows and labels.
//! * `run`: the per-slot grid, extension, selection, temperature, thresholds, head files and
//!   ledger rows, over `qd_train::posting_head`.
//!
//! * `zero_shot` and `arm_d`: arm d (`amendment_2026_11_14_j4_arm_d_context`), zero-shot
//!   first-letter option logits on Qwen3.5-2B-Base, its bridge and its frozen row.
//! * `floors`: arm a (`amendment_2026_11_15_j4_arm_a`), the agreed pool's majority floor; the
//!   regex floor is not_run.
//! * `heldout`, `head_apply` and `score`: step 11 (`amendment_2026_11_15_j4_step_11`), the
//!   step-3 build's bridge, the head freeze and its val proof, the manifest, held-out features and
//!   the read-once scorer.
//!
//! * `j5_export`: the J5 quick LoRA arm's `qd-j5-colab-rows.v1` export, the one entry through which
//!   train rows leave the Mac (`EXC-2026-11-19-J5-COLAB-TRAIN-ROWS`).
//!
//! * `r1_export`: registration 1's training rows as text (`qd-r1-text-rows.v1`) for the window
//!   pre-pass; Mac-local, no exception, the same row selection as `j5_export`.
//!
//! * `quick2_score`: the job-model-lora-quick2 arm's Mac-side scorer wrapper: label-free eval rows,
//!   selection and freeze, the held-out door, the join and the report (the forward itself is
//!   `tools/job_lora_score.py`).
//!
//! macOS only (qd-span-extract's posting-features readers are).

pub mod arm_d;
pub mod binn;
pub mod binn_heldout;
pub mod calib_report;
pub mod decisions;
pub mod floors;
pub mod gate;
pub mod head_apply;
pub mod heldout;
pub mod j5_export;
pub mod load;
pub mod metrics;
pub mod quick2_score;
pub mod r1_export;
pub mod run;
pub mod score;
pub mod zero_shot;

/// The commit the trainer runs from, refusing a tree with uncommitted changes to tracked files:
/// a head row must name the code that wrote it.
pub fn clean_head(repo: &std::path::Path) -> Result<String, String> {
    let git = |args: &[&str]| -> Result<String, String> {
        let out = std::process::Command::new("git")
            .current_dir(repo)
            .args(args)
            .output()
            .map_err(|e| format!("git {args:?}: {e}"))?;
        if !out.status.success() {
            return Err(format!("git {args:?} failed in {}", repo.display()));
        }
        String::from_utf8(out.stdout).map_err(|e| e.to_string())
    };
    let head = git(&["rev-parse", "HEAD"])?.trim().to_owned();
    if !git(&["status", "--porcelain", "--untracked-files=no"])?
        .trim()
        .is_empty()
    {
        return Err(format!(
            "{} has uncommitted changes to tracked files; a head row must name its code commit",
            repo.display()
        ));
    }
    Ok(head)
}
