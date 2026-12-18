//! The context window (ruling D4 as amended by R8: train 2,048, eval and serve 4,096): one function,
//! [`qd_runtime::window::fit_request`], that every path calls. These tests drive it with a
//! whitespace encoder whose token count is exact, so each row's width is known by construction.
//! They prove the cut rule; they cannot show a BPE merge across the context boundary, which is
//! what the real-tokenizer parity tests in qd-heads and qd-metal are for.

use qd_runtime::render::{RenderCaps, render};
use qd_runtime::schema::DecisionRequest;
use qd_runtime::window::{
    Fit, PromptEncoder, Window, WindowConfigError, WindowError, WindowPath, fit_request,
};
use serde_json::{Value, json};

/// One token per maximal run of non-whitespace, with its byte span.
struct Words;

impl PromptEncoder for Words {
    fn encode_with_offsets(&self, text: &str) -> Result<(Vec<u32>, Vec<(usize, usize)>), String> {
        let mut ids = Vec::new();
        let mut offs = Vec::new();
        let mut start: Option<usize> = None;
        for (i, c) in text.char_indices() {
            match (c.is_whitespace(), start) {
                (true, Some(s)) => {
                    ids.push(word_id(&text[s..i]));
                    offs.push((s, i));
                    start = None;
                }
                (false, None) => start = Some(i),
                _ => {}
            }
        }
        if let Some(s) = start {
            ids.push(word_id(&text[s..]));
            offs.push((s, text.len()));
        }
        Ok((ids, offs))
    }
}

fn word_id(w: &str) -> u32 {
    w.bytes()
        .fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b)))
        % 50_000
}

/// A registration in R8's shape: `train` at `train`, `eval` and `serve` both at `served`.
fn registration(train: u64, served: u64) -> Value {
    json!({"window": {"train": {"tokens": train}, "eval": {"tokens": served},
                      "serve": {"tokens": served}}})
}

/// The train path's window, read from a registration whose train window is `tokens`.
fn window(tokens: u64) -> Window {
    Window::from_registration(&registration(tokens, 4096), WindowPath::Train)
        .expect("a registered window")
}

/// The serve path's window, read from a registration whose eval and serve window is `tokens`.
fn serve_window(tokens: u64) -> Window {
    Window::from_registration(&registration(2048, tokens), WindowPath::Serve)
        .expect("a registered window")
}

fn request(context: &str, slots: Value) -> DecisionRequest {
    let wire = json!({
        "schema_version": 1,
        "task": "career.jd_role_fit",
        "context_b64": qd_runtime::b64::encode(context.as_bytes()),
        "context_len": context.len(),
        "question": "Does this posting fit the candidate?",
        "slots": slots,
        "route": "generic",
    });
    qd_runtime::wire::validate(wire.as_object().expect("object")).expect("a valid request")
}

fn one_slot() -> Value {
    json!([{"name": "role_fit", "type": "choice", "options": ["strong", "partial", "weak"]}])
}

fn words(n: usize) -> String {
    (0..n)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Prompt tokens of every slot of `req`, uncut.
fn prompt_tokens(req: &DecisionRequest) -> Vec<usize> {
    render(req, &RenderCaps::default())
        .expect("render")
        .prompts()
        .iter()
        .map(|p| Words.encode_with_offsets(p).expect("encode").0.len())
        .collect()
}

/// A one-slot row whose training sequence (prompt plus the answer token) is `seq` tokens.
fn row_of(seq: usize) -> DecisionRequest {
    let frame = prompt_tokens(&request("w0", one_slot()))[0] - 1;
    request(&words(seq - 1 - frame), one_slot())
}

fn fit(req: &DecisionRequest, w: &Window) -> Fit {
    fit_request(req, &RenderCaps::default(), w, &Words).expect("fits")
}

#[test]
fn rows_at_and_under_the_window_are_not_cut() {
    let w = window(2048);
    for seq in [2047, 2048] {
        let req = row_of(seq);
        let f = fit(&req, &w);
        assert!(!f.truncated, "{seq}");
        assert_eq!(f.tokens_cut, 0, "{seq}");
        assert_eq!(f.request, req, "{seq}: an uncut row is the row");
        assert_eq!(f.kept_tokens + 1, seq, "{seq}");
    }
}

#[test]
fn rows_over_the_window_cut_to_exactly_the_window_from_the_end_of_the_context() {
    let w = window(2048);
    for (seq, cut) in [(2049, 1), (2638, 590)] {
        let req = row_of(seq);
        let f = fit(&req, &w);
        assert!(f.truncated, "{seq}");
        assert_eq!(f.tokens_cut, cut, "{seq}");
        assert_eq!(f.full_tokens + 1, seq, "{seq}");
        assert_eq!(f.kept_tokens + 1, 2048, "{seq}: cut to exactly the window");
        assert_eq!(prompt_tokens(&f.request), vec![f.kept_tokens], "{seq}");
        // Only the end of the context goes: what is kept is a prefix of the posting.
        let full = req.context.as_bytes();
        let kept = f.request.context.as_bytes();
        assert!(kept.len() < full.len() && full.starts_with(kept), "{seq}");
    }
}

#[test]
fn the_readout_token_and_everything_outside_the_context_survive_a_cut() {
    let w = window(2048);
    let req = row_of(2638);
    let f = fit(&req, &w);
    let caps = RenderCaps::default();
    let full = render(&req, &caps).expect("render");
    let cut = render(&f.request, &caps).expect("render");
    // The question, every option line, the noul line and the answer marker are byte-identical.
    assert_eq!(full.slots, cut.slots);
    let tail =
        |p: &qd_runtime::render::RenderedPrompt| p.prefix[p.context_region().end..].to_owned();
    assert_eq!(tail(&full), tail(&cut));
    let head =
        |p: &qd_runtime::render::RenderedPrompt| p.prefix[..p.context_region().start].to_owned();
    assert_eq!(head(&full), head(&cut));
    // The readout is the last prompt token: the same id, at the window's last prompt position.
    let ids_full = Words
        .encode_with_offsets(&full.prompts()[0])
        .expect("encode")
        .0;
    let ids_cut = &f.slot_ids[0];
    assert_eq!(ids_cut.len(), 2047);
    assert_eq!(ids_cut.last(), ids_full.last());
    let tail_len = Words
        .encode_with_offsets(&tail(&full))
        .expect("encode")
        .0
        .len()
        + Words
            .encode_with_offsets(&full.slots[0].suffix)
            .expect("encode")
            .0
            .len();
    assert_eq!(
        ids_cut[ids_cut.len() - tail_len..],
        ids_full[ids_full.len() - tail_len..]
    );
}

#[test]
fn a_row_whose_frame_alone_exceeds_the_window_is_refused_not_cut() {
    let req = row_of(300);
    let frame = prompt_tokens(&request("w0", one_slot()))[0];
    // A window that holds the frame and the answer token but no context token at all.
    let w = window(u64::try_from(frame).expect("small"));
    let err = fit_request(&req, &RenderCaps::default(), &w, &Words).expect_err("refused");
    assert!(
        matches!(err, WindowError::FrameOverWindow { .. }),
        "{err:?}"
    );
}

#[test]
fn a_multi_slot_request_is_cut_once_for_its_widest_slot() {
    let slots = json!([
        {"name": "role_fit", "type": "choice", "options": ["strong", "partial", "weak"]},
        {"name": "seniority", "type": "choice",
         "options": ["intern", "junior", "mid", "senior", "staff", "principal"]}
    ]);
    let req = request(&words(3000), slots);
    let f = fit(&req, &window(2048));
    assert!(f.truncated);
    let widths = prompt_tokens(&f.request);
    assert_eq!(widths.iter().max().copied(), Some(2047), "{widths:?}");
    assert_eq!(f.slot_ids.len(), 2);
}

#[test]
fn a_span_slot_on_a_row_that_needs_a_cut_is_refused() {
    let slots = json!([{"name": "evidence", "type": "span"}]);
    let req = request(&words(3000), slots);
    let err =
        fit_request(&req, &RenderCaps::default(), &window(2048), &Words).expect_err("refused");
    assert!(matches!(err, WindowError::SpanSlotCut { .. }), "{err:?}");
}

#[test]
fn eval_and_serve_rows_cut_at_their_own_window_by_the_same_rule() {
    let w = serve_window(4096);
    for (seq, truncated, cut) in [
        (3214, false, 0),
        (4095, false, 0),
        (4096, false, 0),
        (4097, true, 1),
    ] {
        let req = row_of(seq);
        let f = fit(&req, &w);
        assert_eq!(f.truncated, truncated, "{seq}");
        assert_eq!(f.tokens_cut, cut, "{seq}");
        assert_eq!(f.kept_tokens + 1, seq.min(4096), "{seq}");
        if !truncated {
            assert_eq!(f.request, req, "{seq}");
        }
    }
}

#[test]
fn the_same_row_is_cut_for_training_and_served_whole() {
    let req = row_of(2638);
    let train = fit(&req, &window(2048));
    let serve = fit(&req, &serve_window(4096));
    assert!(train.truncated);
    assert_eq!(train.kept_tokens, 2047);
    assert!(!serve.truncated);
    assert_eq!(serve.request, req);
    assert_eq!(serve.kept_tokens + 1, 2638);
    // The eval window is the serve window: one value, read through either path.
    let reg = registration(2048, 4096);
    let eval = Window::from_registration(&reg, WindowPath::Eval).expect("eval");
    assert_eq!(eval.tokens(), serve_window(4096).tokens());
    assert_eq!(fit(&req, &eval).slot_ids, serve.slot_ids);
}

#[test]
fn the_window_comes_from_the_registration_and_has_no_default() {
    let reg = registration(2048, 4096);
    for (path, tokens) in [
        (WindowPath::Train, 2048),
        (WindowPath::Eval, 4096),
        (WindowPath::Serve, 4096),
    ] {
        let w = Window::from_registration(&reg, path).expect("registered");
        assert_eq!((w.path(), w.tokens()), (path, tokens));
    }
    for path in [WindowPath::Train, WindowPath::Eval, WindowPath::Serve] {
        for bad in [
            json!({}),
            json!({"window": {}}),
            json!({"window": {"tokens": 2048}}),
            json!({"window": {"train": {"tokens": 0}, "eval": {"tokens": 0}, "serve": {"tokens": 0}}}),
            json!({"window": {"train": {"tokens": 1}, "eval": {"tokens": 1}, "serve": {"tokens": 1}}}),
            json!({"window": {"train": {"tokens": "2048"}, "eval": {"tokens": "4096"},
                              "serve": {"tokens": "4096"}}}),
        ] {
            assert!(
                Window::from_registration(&bad, path).is_err(),
                "{path:?} {bad}"
            );
        }
    }
}

#[test]
fn a_registration_whose_eval_and_serve_windows_differ_is_refused() {
    let reg = json!({"window": {"train": {"tokens": 2048}, "eval": {"tokens": 4096},
                                "serve": {"tokens": 8192}}});
    for path in [WindowPath::Eval, WindowPath::Serve] {
        let err = Window::from_registration(&reg, path).expect_err("refused");
        assert!(
            matches!(err, WindowConfigError::EvalServeDiffer { .. }),
            "{err:?}"
        );
    }
    // A registration with no serve window is not one whose eval window can be used either.
    let no_serve = json!({"window": {"train": {"tokens": 2048}, "eval": {"tokens": 4096}}});
    assert!(Window::from_registration(&no_serve, WindowPath::Eval).is_err());
    assert!(Window::from_registration(&no_serve, WindowPath::Train).is_ok());
}

#[test]
fn a_window_used_on_a_path_it_was_not_read_for_is_refused() {
    let train = window(2048);
    let serve = serve_window(4096);
    assert!(
        train
            .require(&[WindowPath::Train, WindowPath::Eval])
            .is_ok()
    );
    let err = train
        .require(&[WindowPath::Serve, WindowPath::Eval])
        .expect_err("a serving caller refuses the train window");
    assert!(
        matches!(err, WindowConfigError::WrongPath { got: "train", .. }),
        "{err:?}"
    );
    assert!(
        serve
            .require(&[WindowPath::Train, WindowPath::Eval])
            .is_err()
    );
    assert!(WindowPath::parse("serving").is_err());
    assert_eq!(WindowPath::parse("eval").expect("eval"), WindowPath::Eval);
}

#[test]
fn an_escaped_context_is_cut_at_a_raw_character_boundary() {
    // Every word carries characters the renderer escapes; the kept context must still be a
    // prefix of the raw posting that ends on a whole token.
    let ctx = (0..3000)
        .map(|i| format!("a<|{i}\\t"))
        .collect::<Vec<_>>()
        .join(" ");
    let req = request(&ctx, one_slot());
    let f = fit(&req, &window(2048));
    assert!(f.truncated);
    let kept = std::str::from_utf8(f.request.context.as_bytes()).expect("utf-8");
    assert!(ctx.starts_with(kept));
    assert!(kept.ends_with("\\t"), "cut inside a token");
    assert_eq!(f.kept_tokens, 2047);
}

/// The serve path: a runtime with a window cuts a request before the backend prefills it, measured
/// with the backend's own encoder. The backend here records what it was asked to prefill.
mod serve_path {
    use std::sync::{Arc, Mutex};

    use qd_runtime::backend::{
        BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, SlotQuery,
        StateSnapshot,
    };
    use qd_runtime::calibration::CalibrationTable;
    use qd_runtime::reference::ReferenceBackend;
    use qd_runtime::refusal::BackendError;
    use qd_runtime::registry::HeadRegistry;
    use qd_runtime::render::RenderCaps;
    use qd_runtime::runtime::Runtime;
    use qd_runtime::window::PromptEncoder;

    use super::{Words, one_slot, request, row_of, serve_window, window, words};

    struct Recording {
        inner: ReferenceBackend,
        prefixes: Mutex<Vec<String>>,
    }

    impl DecisionBackend for Recording {
        fn identity(&self) -> &BackendIdentity {
            self.inner.identity()
        }
        fn prompt_encoder(&self) -> Option<&dyn PromptEncoder> {
            Some(&Words)
        }
        fn prefill(&self, prefix: &str) -> Result<PrefillHandle, BackendError> {
            self.prefixes.lock().expect("lock").push(prefix.to_owned());
            self.inner.prefill(prefix)
        }
        fn snapshot(&self, handle: &PrefillHandle) -> Result<StateSnapshot, BackendError> {
            self.inner.snapshot(handle)
        }
        fn decode_slot(
            &self,
            snapshot: &mut StateSnapshot,
            query: &SlotQuery<'_>,
            mode: DecodeMode,
        ) -> Result<Logits, BackendError> {
            self.inner.decode_slot(snapshot, query, mode)
        }
        fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            self.inner.pooled_features(snapshot)
        }
    }

    fn runtime(backend: Arc<Recording>, windowed: bool) -> Runtime {
        let rt = Runtime::with_backend(
            backend,
            CalibrationTable::reference(),
            HeadRegistry::new(),
            RenderCaps::DEFAULT,
        )
        .expect("assembles");
        if windowed {
            rt.with_window(serve_window(4096)).expect("a serve window")
        } else {
            rt
        }
    }

    fn prefilled(windowed: bool, req: &qd_runtime::schema::DecisionRequest) -> (String, String) {
        let backend = Arc::new(Recording {
            inner: ReferenceBackend::new(true),
            prefixes: Mutex::new(Vec::new()),
        });
        let response = runtime(Arc::clone(&backend), windowed).answer(req, None);
        let prefixes = backend.prefixes.lock().expect("lock");
        let first = prefixes.first().cloned().unwrap_or_default();
        (first, format!("{response:?}"))
    }

    #[test]
    fn a_windowed_runtime_prefills_the_prompt_the_eval_cut_makes() {
        let req = row_of(4097);
        let (prefix, response) = prefilled(true, &req);
        assert!(!prefix.is_empty(), "nothing was prefilled: {response}");
        let fit = super::fit(&req, &serve_window(4096));
        assert!(fit.truncated);
        let rendered = qd_runtime::render::render(&fit.request, &RenderCaps::DEFAULT).expect("r");
        assert_eq!(
            prefix, rendered.prefix,
            "serve prefilled another prompt than the row's"
        );
        let ids = Words
            .encode_with_offsets(&rendered.prompts()[0])
            .expect("e")
            .0;
        assert_eq!(ids, fit.slot_ids[0]);
        assert_eq!(ids.len(), 4095);
    }

    #[test]
    fn a_runtime_refuses_the_train_window() {
        let backend = Arc::new(Recording {
            inner: ReferenceBackend::new(true),
            prefixes: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(
            backend,
            CalibrationTable::reference(),
            HeadRegistry::new(),
            RenderCaps::DEFAULT,
        )
        .expect("assembles");
        assert!(rt.with_window(window(2048)).is_err());
    }

    #[test]
    fn a_runtime_without_a_window_prefills_the_uncut_prompt() {
        let req = request(&words(3000), one_slot());
        let (prefix, response) = prefilled(false, &req);
        let full = qd_runtime::render::render(&req, &RenderCaps::DEFAULT).expect("r");
        assert_eq!(prefix, full.prefix, "{response}");
    }
}
