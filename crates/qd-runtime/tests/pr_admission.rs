//! Admission rules for the `pr.*` task family (`docs/lappi-pr-plan-v1.md`,
//! `docs/caller-contract.md` section 4).
//!
//! Failing-before-change verification: before `pr.*` admission rules exist in
//! `crates/qd-runtime/src/admission.rs`, `pr.*` diff contexts are neither validated nor
//! distinguished from arbitrary prose, and `PR_TASKS` / `admit_pr_context` do not exist.

use std::sync::Arc;

use qd_runtime::admission::{
    DEFECT_CLASS_TASK, PR_CODE_REFINEMENT_TASK, PR_DEFECT_TRIAGE_TASK, PR_DIFF_QUALITY_TASK,
    PR_REVIEW_COMMENT_MATCH_TASK, PR_TASKS, TrainedFamilies, TrainedShapes, admit,
    admit_pr_context, is_pr_task,
};
use qd_runtime::calibration::CalibrationTable;
use qd_runtime::context::Context;
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::registry::HeadRegistry;
use qd_runtime::release::TrainedSlotShapes;
use qd_runtime::render::RenderCaps;
use qd_runtime::runtime::Runtime;
use qd_runtime::schema::{DecisionRequest, Response};
use qd_runtime::wire::{Incoming, parse_line};
use serde_json::{Value, json};

const PR_PY_DIFF: &str = "file: src/ring_buffer.py\n\n@@ -10,3 +10,3 @@ def write(self, item):\n     if self.count == self.capacity:\n-        self.cursor = self.cursor + 1\n+        self.cursor = (self.cursor + 1) % self.capacity\n     self.buf[self.cursor] = item";

const PR_COMPOSED_DIFF: &str = concat!(
    "file: acme/service\n",
    "\n",
    "diff --git a/pkg/handler.go b/pkg/handler.go\n",
    "--- a/pkg/handler.go\n",
    "+++ b/pkg/handler.go\n",
    "@@ -4,2 +4,3 @@ func Handle() {\n",
    " mu.Lock()\n",
    "+defer mu.Unlock()\n",
    " doWork()\n",
);

const PR_DIFF_WITH_COMMENT: &str = concat!(
    "file: src/ring_buffer.py\n",
    "\n",
    "@@ -10,3 +10,3 @@ def write(self, item):\n",
    "     if self.count == self.capacity:\n",
    "-        self.cursor = self.cursor + 1\n",
    "+        self.cursor = (self.cursor + 1) % self.capacity\n",
    "     self.buf[self.cursor] = item\n",
    "\n",
    "comment:\n",
    "This fixes the wrap-around off-by-one overflow when the ring buffer is full.",
);

fn runtime() -> Runtime {
    Runtime::with_backend(
        Arc::new(ReferenceBackend::new(true)),
        CalibrationTable::reference(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles")
}

fn pr_request(task: &str, context: &str, options: &[&str]) -> DecisionRequest {
    let value = json!({
        "schema_version": 1,
        "task": task,
        "context_b64": qd_runtime::b64::encode(context.as_bytes()),
        "context_len": context.len(),
        "question": "Does this pull request diff hunk require a code review comment?",
        "slots": [{"name": "verdict", "type": "choice", "options": options}],
        "route": "generic",
    });
    match parse_line(&serde_json::to_vec(&value).expect("serializes")) {
        Ok(Incoming::Request(request)) => *request,
        other => panic!("the test request was not accepted on the wire: {other:?}"),
    }
}

#[track_caller]
fn refused(response: Response, kind: &str) -> Value {
    match response {
        Response::Refused(envelope) => {
            assert_eq!(envelope.refusal.kind(), kind, "{:?}", envelope.refusal);
            serde_json::to_value(&envelope.refusal).expect("serializes")
        }
        other => panic!("expected a `{kind}` refusal, got {other:?}"),
    }
}

#[track_caller]
fn answered(response: Response) {
    match response {
        Response::Ok(_) => {}
        other => panic!("expected an answer, got {other:?}"),
    }
}

#[test]
fn pr_task_family_identifiers_are_registered() {
    assert_eq!(PR_TASKS.len(), 4);
    for task in [
        PR_DIFF_QUALITY_TASK,
        PR_REVIEW_COMMENT_MATCH_TASK,
        PR_CODE_REFINEMENT_TASK,
        PR_DEFECT_TRIAGE_TASK,
    ] {
        assert!(is_pr_task(task), "{task} must be recognized as pr.*");
        assert!(PR_TASKS.contains(&task), "{task} must be in PR_TASKS");
    }
    assert!(!is_pr_task(DEFECT_CLASS_TASK));
    assert!(!is_pr_task("gitpulse.commit_type"));
}

#[test]
fn pr_requests_accept_valid_single_file_and_composed_diffs() {
    let rt = runtime();
    answered(rt.answer(
        &pr_request(
            PR_DIFF_QUALITY_TASK,
            PR_PY_DIFF,
            &["needs_review", "no_review_needed"],
        ),
        None,
    ));
    answered(rt.answer(
        &pr_request(
            PR_DEFECT_TRIAGE_TASK,
            PR_COMPOSED_DIFF,
            &[
                "defect_logic",
                "defect_security",
                "defect_edge_case",
                "clean",
            ],
        ),
        None,
    ));
    answered(rt.answer(
        &pr_request(
            PR_REVIEW_COMMENT_MATCH_TASK,
            PR_DIFF_WITH_COMMENT,
            &["addresses_defect", "not_defect"],
        ),
        None,
    ));
    answered(rt.answer(
        &pr_request(
            PR_CODE_REFINEMENT_TASK,
            PR_DIFF_WITH_COMMENT,
            &["resolves_comment", "unresolved"],
        ),
        None,
    ));
}

#[test]
fn pr_requests_refuse_prose_and_malformed_diffs() {
    let rt = runtime();
    // Prose without a unified diff is refused for pr.* tasks.
    let r = refused(
        rt.answer(
            &pr_request(
                PR_DIFF_QUALITY_TASK,
                "Please review my pull request, it looks great!",
                &["needs_review", "no_review_needed"],
            ),
            None,
        ),
        "context_not_unified_diff",
    );
    assert_eq!(r["line"], json!(1));

    // Unrecognised language is refused for pr.* tasks.
    refused(
        rt.answer(
            &pr_request(
                PR_DEFECT_TRIAGE_TASK,
                &PR_PY_DIFF.replace("src/ring_buffer.py", "src/main.c"),
                &[
                    "defect_logic",
                    "defect_security",
                    "defect_edge_case",
                    "clean",
                ],
            ),
            None,
        ),
        "context_language_not_in_pool",
    );

    // Empty comment section is refused on comment/refinement tasks.
    let empty_comment = format!("{PR_PY_DIFF}\n\ncomment:\n   ");
    assert!(
        admit_pr_context(
            PR_REVIEW_COMMENT_MATCH_TASK,
            &Context::from_bytes(empty_comment.into_bytes()),
        )
        .is_err()
    );
}

#[test]
fn pr_release_admits_trained_pr_tasks_and_keeps_defect_class_intact() {
    let families = TrainedFamilies::Recorded(vec![
        DEFECT_CLASS_TASK.to_string(),
        PR_DIFF_QUALITY_TASK.to_string(),
        PR_DEFECT_TRIAGE_TASK.to_string(),
    ]);
    let mut shapes = TrainedSlotShapes::new();
    shapes.insert(
        DEFECT_CLASS_TASK.to_string(),
        [vec!["choice:5".to_string()]].into_iter().collect(),
    );
    shapes.insert(
        PR_DIFF_QUALITY_TASK.to_string(),
        [vec!["choice:3".to_string()]].into_iter().collect(),
    );
    shapes.insert(
        PR_DEFECT_TRIAGE_TASK.to_string(),
        [vec!["choice:5".to_string()]].into_iter().collect(),
    );
    let trained_shapes = TrainedShapes::Recorded(shapes);

    // Manvi / Waylode pr.* requests pass admission.
    let pr_req = pr_request(
        PR_DIFF_QUALITY_TASK,
        PR_PY_DIFF,
        &["needs_review", "no_review_needed"],
    );
    admit(&pr_req, &families, &trained_shapes).expect("trained pr.diff_quality admitted");

    // Existing code.defect_class remains intact.
    let defect_req = pr_request(
        DEFECT_CLASS_TASK,
        PR_PY_DIFF,
        &["stub", "logic", "cosmetic", "clean"],
    );
    admit(&defect_req, &families, &trained_shapes).expect("code.defect_class remains intact");

    // Wrong slot shape on pr.diff_quality is refused.
    let bad_shape_req = pr_request(PR_DIFF_QUALITY_TASK, PR_PY_DIFF, &["a", "b", "c"]);
    let err = admit(&bad_shape_req, &families, &trained_shapes).unwrap_err();
    assert_eq!(err.kind(), "slot_shape_not_trained");
}
