//! The Jev HTTP adapter, driven over real loopback TCP against the real [`Service`].
//!
//! The model is [`common::JevStub`], scripted from the context text, so every probability and every
//! abstention below passes through the runtime's own calibration, permuted second pass and
//! isolation check. Nothing builds a `Response` by hand except the pure mapping table.

mod common;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use qd_runtime::answer::Deadline;
use qd_runtime::jev_http::{
    BadRequest, JevHttpOptions, JevServer, JevShutdownHandle, MAX_HEAD_BYTES, Secret,
    check_loopback, reply_for, translate,
};
use qd_runtime::refusal::{BackendError, Refusal};
use qd_runtime::schema::{Response, SlotAnswer, SlotValue};
use qd_runtime::service::Service;
use qd_runtime::wire::{Incoming, MAX_PAYLOAD_BYTES, parse_line};
use serde_json::{Value, json};

const LOOPBACK: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);

// -- harness -----------------------------------------------------------------------------------

struct Adapter {
    addr: SocketAddr,
    stop: JevShutdownHandle,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Adapter {
    fn drop(&mut self) {
        self.stop.stop();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn start(service: Arc<Service>, tweak: impl FnOnce(&mut JevHttpOptions)) -> Adapter {
    let mut options = JevHttpOptions::new(LOOPBACK);
    tweak(&mut options);
    let server = JevServer::bind(service, options).expect("a loopback bind succeeds");
    let addr = server.local_addr();
    let stop = server.shutdown_handle();
    let thread = std::thread::spawn(move || {
        server.run().expect("the adapter runs");
    });
    Adapter {
        addr,
        stop,
        thread: Some(thread),
    }
}

fn stub_adapter() -> Adapter {
    start(common::JevStub::service(Duration::from_secs(30), 8), |_| {})
}

struct Resp {
    status: u16,
    headers: String,
    body: Vec<u8>,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "reply body is not JSON ({e}): {:?}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.eq_ignore_ascii_case(name).then(|| v.trim())
        })
    }
}

fn read_resp(mut stream: TcpStream) -> Resp {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw);
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("no HTTP reply: {:?}", String::from_utf8_lossy(&raw)));
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("bad status line: {head}"));
    Resp {
        status,
        headers: head,
        body: raw[split + 4..].to_vec(),
    }
}

fn send_raw(addr: SocketAddr, request: &[u8]) -> Resp {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    stream.write_all(request).expect("write");
    read_resp(stream)
}

fn post_with(addr: SocketAddr, body: &str, headers: &[(&str, &str)]) -> Resp {
    let mut request = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n"
    );
    for (k, v) in headers {
        request.push_str(&format!("{k}: {v}\r\n"));
    }
    request.push_str(&format!("Content-Length: {}\r\n\r\n{body}", body.len()));
    send_raw(addr, request.as_bytes())
}

fn post(addr: SocketAddr, body: &str) -> Resp {
    post_with(addr, body, &[])
}

/// A default-dialect Jev body: each slot's options are its criteria keys, described by themselves.
fn jev_body(task: &str, text: &str, slots: &[(&str, &[&str])]) -> String {
    let questions: serde_json::Map<String, Value> = slots
        .iter()
        .map(|(name, options)| {
            let criteria: serde_json::Map<String, Value> =
                options.iter().map(|o| ((*o).to_string(), json!(o))).collect();
            (
                (*name).to_string(),
                json!({"criteria": criteria, "instructions": "Does the posting fit?", "type": "choice"}),
            )
        })
        .collect();
    json!({
        "model": "lappi-test",
        "questions": questions,
        "state": {"task": task, "text": text},
    })
    .to_string()
}

const TASK: &str = "career.jd_triage";

fn answers(resp: &Resp) -> Value {
    assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
    resp.json()["answers"].clone()
}

// -- loopback only -----------------------------------------------------------------------------

#[test]
fn a_non_loopback_bind_is_refused_before_anything_listens() {
    let refused: [SocketAddr; 6] = [
        "0.0.0.0:0".parse().unwrap(),
        "[::]:0".parse().unwrap(),
        "192.168.1.10:0".parse().unwrap(),
        "10.0.0.1:0".parse().unwrap(),
        // loopback to the OS, but the contract is 127.0.0.1 and ::1
        "127.0.0.2:0".parse().unwrap(),
        "[::ffff:127.0.0.1]:0".parse().unwrap(),
    ];
    for addr in refused {
        let error = check_loopback(addr).expect_err(&format!("{addr} was accepted"));
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{addr}");
        let bound = JevServer::bind(
            common::JevStub::service(Duration::from_secs(5), 1),
            JevHttpOptions::new(addr),
        );
        assert!(bound.is_err(), "bind({addr}) must refuse, not listen");
    }
    check_loopback(LOOPBACK).expect("127.0.0.1 is loopback");
    check_loopback(SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 0)).expect("::1 is loopback");
}

#[test]
fn a_zero_or_oversized_bound_is_refused_at_bind() {
    let service = || common::JevStub::service(Duration::from_secs(5), 1);
    let cases: [fn(&mut JevHttpOptions); 4] = [
        |o| o.max_connections = 0,
        |o| o.max_body_bytes = 0,
        |o| o.max_body_bytes = MAX_PAYLOAD_BYTES + 1,
        |o| o.request_deadline = Duration::ZERO,
    ];
    for tweak in cases {
        let mut options = JevHttpOptions::new(LOOPBACK);
        tweak(&mut options);
        assert!(JevServer::bind(service(), options).is_err());
    }
}

#[test]
fn a_bearer_token_never_prints_itself() {
    let mut options = JevHttpOptions::new(LOOPBACK);
    options.bearer_token = Some(Secret::new("hunter2-token"));
    assert!(!format!("{options:?}").contains("hunter2"), "{options:?}");
}

// -- the dialect -------------------------------------------------------------------------------

fn parsed(line: &[u8]) -> qd_runtime::DecisionRequest {
    match parse_line(line) {
        Ok(Incoming::Request(request)) => *request,
        other => panic!("the translated line is not a valid request: {other:?}"),
    }
}

#[test]
fn the_default_dialect_becomes_the_qd_request_with_the_task_from_state() {
    let body = jev_body(
        TASK,
        "posting text",
        &[
            ("role_fit", &["strong", "weak", "none"]),
            ("level", &["junior", "senior"]),
        ],
    );
    let t = translate(body.as_bytes()).expect("a default-dialect body translates");
    let request = parsed(&t.line);
    assert_eq!(request.task, TASK);
    assert_eq!(request.question, "Does the posting fit?");
    assert_eq!(request.context.as_bytes(), b"posting text");
    // Slots and options are taken sorted: JSON objects carry no order.
    let names: Vec<&str> = request.slots.iter().map(|s| s.name()).collect();
    assert_eq!(names, ["level", "role_fit"]);
    assert_eq!(t.options["role_fit"], ["none", "strong", "weak"]);
}

#[test]
fn state_order_carries_a_trained_option_order_and_must_be_a_permutation() {
    let mut body: Value = serde_json::from_str(&jev_body(
        TASK,
        "t",
        &[("role_fit", &["strong", "weak", "none"])],
    ))
    .unwrap();
    body["state"]["order"] = json!({"role_fit": ["weak", "none", "strong"]});
    let t = translate(body.to_string().as_bytes()).expect("a permutation is accepted");
    assert_eq!(t.options["role_fit"], ["weak", "none", "strong"]);

    for (order, why) in [
        (json!({"role_fit": ["weak", "none"]}), "a missing option"),
        (
            json!({"role_fit": ["weak", "none", "strong", "extra"]}),
            "an extra option",
        ),
        (json!({"role_fit": ["weak", "weak", "none"]}), "a duplicate"),
        (json!({"role_fit": "weak"}), "not an array"),
        (json!({"role_fit": [1, 2, 3]}), "not strings"),
        (json!({"ghost": ["a", "b"]}), "an unknown slot"),
    ] {
        body["state"]["order"] = order;
        assert!(
            translate(body.to_string().as_bytes()).is_err(),
            "{why} was accepted"
        );
    }
}

#[test]
fn a_request_the_dialect_cannot_carry_is_named_not_half_read() {
    let good: Value = serde_json::from_str(&jev_body(
        TASK,
        "t",
        &[("a", &["x", "y"]), ("b", &["x", "y"])],
    ))
    .unwrap();
    let mut cases: Vec<(&str, Value, &str)> = Vec::new();
    let mut with = |label: &'static str, edit: &dyn Fn(&mut Value), expect: &'static str| {
        let mut v = good.clone();
        edit(&mut v);
        cases.push((label, v, expect));
    };
    with(
        "gemini input",
        &|v| {
            v["input"] = json!("text");
        },
        "gemini_dialect_unsupported",
    );
    with(
        "unknown top-level key",
        &|v| {
            v["extra"] = json!(1);
        },
        "unknown_top_level_field",
    );
    with(
        "blank model",
        &|v| {
            v["model"] = json!("  ");
        },
        "model_invalid",
    );
    with(
        "no state",
        &|v| {
            v.as_object_mut().unwrap().remove("state");
        },
        "state_missing",
    );
    with(
        "no task",
        &|v| {
            v["state"].as_object_mut().unwrap().remove("task");
        },
        "state_task_missing",
    );
    with(
        "no text",
        &|v| {
            v["state"].as_object_mut().unwrap().remove("text");
        },
        "state_text_missing",
    );
    with(
        "state key",
        &|v| {
            v["state"]["note"] = json!("x");
        },
        "unknown_state_field",
    );
    with(
        "score slot",
        &|v| {
            v["questions"]["a"]["type"] = json!("score");
        },
        "question_type_unsupported",
    );
    with(
        "differing instructions",
        &|v| {
            v["questions"]["b"]["instructions"] = json!("another");
        },
        "instructions_differ_between_slots",
    );
    with(
        "non-string description",
        &|v| {
            v["questions"]["a"]["criteria"]["x"] = json!(3);
        },
        "criteria_description_not_string",
    );
    with(
        "question key",
        &|v| {
            v["questions"]["a"]["weight"] = json!(1);
        },
        "unknown_question_field",
    );
    with(
        "no questions",
        &|v| {
            v["questions"] = json!({});
        },
        "questions_count",
    );
    for (label, value, expect) in cases {
        assert_eq!(
            translate(value.to_string().as_bytes()).unwrap_err(),
            BadRequest(expect),
            "{label}"
        );
    }
    for junk in [&b"not json"[..], b"[]", b"\"s\"", b"", b"{"] {
        assert!(
            translate(junk).is_err(),
            "{:?}",
            String::from_utf8_lossy(junk)
        );
    }
}

// -- readings through the HTTP wire ------------------------------------------------------------

#[test]
fn an_answered_slot_carries_the_models_own_probabilities() {
    let adapter = stub_adapter();
    let text = "@stub role_fit=strong@0.8\nposting";
    let resp = post(
        adapter.addr,
        &jev_body(TASK, text, &[("role_fit", &["strong", "weak", "none"])]),
    );
    let slot = answers(&resp)["role_fit"].clone();
    assert_eq!(slot["choice"], "strong");
    let p = |k: &str| {
        slot["probabilities"][k]
            .as_f64()
            .unwrap_or_else(|| panic!("no probability for {k}: {slot}"))
    };
    // 4 rows (3 options + noul): the other three rows split 0.2 evenly.
    assert!((p("strong") - 0.8).abs() < 1e-6, "{slot}");
    for other in ["weak", "none"] {
        assert!((p(other) - 0.2 / 3.0).abs() < 1e-6, "{other}: {slot}");
    }
    assert_eq!(slot["confidence"].as_f64().unwrap(), p("strong"));
    // The abstain row's mass is left out, not renormalised away.
    let listed: f64 = ["strong", "weak", "none"].iter().map(|k| p(k)).sum();
    assert!(
        (listed - (1.0 - 0.2 / 3.0)).abs() < 1e-6,
        "listed mass {listed}"
    );
    assert_eq!(resp.json()["usage"]["cost"], 0);
}

#[test]
fn noul_is_an_empty_choice_for_that_slot_beside_an_answered_one() {
    let adapter = stub_adapter();
    let text = "@stub a=x\n@stub b=noul\nposting";
    let resp = post(
        adapter.addr,
        &jev_body(TASK, text, &[("a", &["x", "y"]), ("b", &["x", "y"])]),
    );
    let got = answers(&resp);
    assert_eq!(got["a"]["choice"], "x");
    assert_eq!(
        got["b"]["choice"], "",
        "a noul slot must carry no choice: {got}"
    );
    assert!(got["b"]["confidence"].is_null());
    assert_eq!(got["b"]["probabilities"], json!({}));
}

#[test]
fn a_degraded_answer_is_never_reported_as_answered() {
    // The reference backend is not a model: every slot it returns is degraded.
    let service = Arc::new(common::reference_service());
    let adapter = start(Arc::clone(&service), |_| {});
    let body = jev_body(TASK, "posting", &[("a", &["x", "y"])]);
    let Response::Ok(envelope) =
        service.handle_request(&parsed(&translate(body.as_bytes()).unwrap().line))
    else {
        panic!("the reference backend should answer");
    };
    assert!(
        envelope.degraded,
        "the control: qd itself calls this degraded"
    );
    let got = answers(&post(adapter.addr, &body));
    assert_eq!(got["a"]["choice"], "");
}

#[test]
fn an_answered_slot_without_a_model_probability_is_not_reported_as_answered() {
    let options: BTreeMap<String, Vec<String>> =
        BTreeMap::from([("a".to_string(), vec!["x".to_string(), "y".to_string()])]);
    let envelope = |answer: SlotAnswer| {
        Response::Ok(qd_runtime::AnswerEnvelope {
            schema_version: 1,
            backend: "t".into(),
            degraded: false,
            slots: BTreeMap::from([("a".to_string(), answer)]),
        })
    };
    let answered = |value: &str| SlotAnswer::answered(SlotValue::Choice(value.into()), None, 0.5);
    let reading = |r: &Response| reply_for(r, &options).1["answers"]["a"]["choice"].clone();

    // The control: with its probabilities it is an answer.
    assert_eq!(
        reading(&envelope(
            answered("x").with_option_probabilities(vec![0.7, 0.2])
        )),
        "x"
    );
    // Without them, with the wrong count, with a bad number, or with a choice that is not an option, it is not.
    for (label, response) in [
        ("no sidecar", envelope(answered("x"))),
        (
            "short sidecar",
            envelope(answered("x").with_option_probabilities(vec![0.7])),
        ),
        (
            "NaN",
            envelope(answered("x").with_option_probabilities(vec![f64::NAN, 0.2])),
        ),
        (
            "above 1",
            envelope(answered("x").with_option_probabilities(vec![1.5, 0.2])),
        ),
        (
            "unknown option",
            envelope(answered("zzz").with_option_probabilities(vec![0.7, 0.2])),
        ),
        ("abstained", envelope(SlotAnswer::abstained(0.0, false))),
    ] {
        assert_eq!(reading(&response), "", "{label}");
    }
}

#[test]
fn refusals_and_backend_errors_use_statuses_the_client_does_not_retry_or_latch_on() {
    let options: BTreeMap<String, Vec<String>> =
        BTreeMap::from([("a".to_string(), vec!["x".into(), "y".into()])]);
    let table: [(Response, u16, Option<u32>); 5] = [
        (Response::refused(Refusal::EmptyTask), 422, None),
        (
            Response::failed(BackendError::Overloaded { limit: 8 }),
            503,
            Some(1),
        ),
        (
            Response::failed(BackendError::DeadlineExceeded { limit_ms: 5 }),
            504,
            None,
        ),
        (
            Response::failed(BackendError::Unavailable { detail: "d".into() }),
            424,
            None,
        ),
        (
            Response::failed(BackendError::Poisoned { reason: "r".into() }),
            424,
            None,
        ),
    ];
    for (response, status, retry) in table {
        let (got, body, got_retry) = reply_for(&response, &options);
        assert_eq!((got, got_retry), (status, retry), "{response:?}");
        assert!(
            ![401, 402, 403].contains(&got),
            "the Jev client latches off on {got}"
        );
        assert!(body["error"]["kind"].is_string());
        assert!(
            body.get("answers").is_none(),
            "an error reply must carry no answer: {body}"
        );
    }
}

#[test]
fn a_refusal_over_http_is_a_422_that_names_its_kind_and_counts_in_the_service() {
    let service = common::JevStub::service(Duration::from_secs(30), 8);
    let adapter = start(Arc::clone(&service), |_| {});
    let long_task = "t".repeat(4096);
    let resp = post(
        adapter.addr,
        &jev_body(&long_task, "posting", &[("a", &["x", "y"])]),
    );
    assert_eq!(resp.status, 422, "{}", String::from_utf8_lossy(&resp.body));
    assert_eq!(resp.json()["error"]["kind"], "task_over_cap");
    assert!(
        !String::from_utf8_lossy(&resp.body).contains("posting"),
        "a refusal must not echo the request"
    );
    assert_eq!(
        service.status().refusals,
        1,
        "the adapter's refusal goes through the service's counter"
    );

    let backendless = start(Arc::new(common::backendless_service()), |_| {});
    let resp = post(
        backendless.addr,
        &jev_body(TASK, "posting", &[("a", &["x", "y"])]),
    );
    assert_eq!(resp.status, 424, "{}", String::from_utf8_lossy(&resp.body));
}

#[test]
fn the_adapter_and_the_socket_share_one_service_and_one_answer() {
    let service = common::JevStub::service(Duration::from_secs(30), 8);
    let adapter = start(Arc::clone(&service), |_| {});
    let body = jev_body(TASK, "@stub a=y@0.7\nposting", &[("a", &["x", "y"])]);
    let t = translate(body.as_bytes()).unwrap();
    let socket: Value = serde_json::from_slice(&service.handle_line(&t.line)).unwrap();
    let http = answers(&post(adapter.addr, &body));
    assert_eq!(socket["slots"]["a"]["value"], http["a"]["choice"]);
    assert_eq!(socket["status"], "ok");
    assert_eq!(
        service.status().requests_served,
        2,
        "both went through the one service"
    );
    // The socket's schema is untouched: the in-process probabilities never reach the wire.
    let mut keys: Vec<&String> = socket["slots"]["a"].as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(
        keys,
        ["conformal_set", "degraded", "noul", "score", "value"]
    );
}

#[test]
fn the_probability_sidecar_is_not_serialized_and_not_read_back() {
    let answer = SlotAnswer::answered(SlotValue::Choice("x".into()), None, 0.4)
        .with_option_probabilities(vec![0.5, 0.1]);
    let wire = serde_json::to_value(&answer).unwrap();
    assert!(wire.get("option_probabilities").is_none(), "{wire}");
    // The serialized answer is exactly the five wire keys, byte for byte what the same answer
    // without the sidecar serializes to. The Python contract oracle (python/qd_wire/
    // rust_source.py) leaves `#[serde(skip)]` fields out, so this is the side that pins it.
    let mut keys: Vec<&String> = wire.as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(
        keys,
        ["conformal_set", "degraded", "noul", "score", "value"]
    );
    let without = SlotAnswer::answered(SlotValue::Choice("x".into()), None, 0.4);
    assert_eq!(
        serde_json::to_vec(&answer).unwrap(),
        serde_json::to_vec(&without).unwrap()
    );
    let back: SlotAnswer = serde_json::from_value(wire).unwrap();
    assert_eq!(back.option_probabilities, None);
}

// -- HTTP bounds and manners -------------------------------------------------------------------

#[test]
fn an_oversize_body_is_refused_413_and_the_refusal_is_delivered() {
    let adapter = start(common::JevStub::service(Duration::from_secs(30), 8), |o| {
        o.max_body_bytes = 4096
    });
    let body = format!(
        r#"{{"model":"m","questions":{{}},"state":{{"text":"{}"}}}}"#,
        "a".repeat(512 * 1024)
    );
    let resp = post(adapter.addr, &body);
    assert_eq!(resp.status, 413, "an RST must not eat the refusal");
    assert_eq!(resp.json()["error"]["kind"], "body_over_cap");
}

#[test]
fn an_oversize_head_is_refused_431() {
    let adapter = stub_adapter();
    let request = format!(
        "POST / HTTP/1.1\r\nHost: {}\r\nX-Pad: {}\r\nContent-Length: 0\r\n\r\n",
        adapter.addr,
        "p".repeat(MAX_HEAD_BYTES)
    );
    assert_eq!(send_raw(adapter.addr, request.as_bytes()).status, 431);
}

#[test]
fn a_slow_head_loses_the_connection_at_the_one_deadline() {
    let adapter = start(common::JevStub::service(Duration::from_secs(30), 8), |o| {
        o.request_deadline = Duration::from_millis(400);
    });
    let started = Instant::now();
    let mut stream = TcpStream::connect(adapter.addr).unwrap();
    // A head that never finishes: the adapter must not wait for the rest past its one deadline.
    stream
        .write_all(b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\n")
        .unwrap();
    let resp = read_resp(stream);
    assert_eq!(resp.status, 408);
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "took {:?}",
        started.elapsed()
    );
}

#[test]
fn an_answer_that_lands_after_the_deadline_is_a_504_not_a_late_answer() {
    let adapter = start(common::JevStub::service(Duration::from_secs(30), 8), |o| {
        o.request_deadline = Duration::from_millis(300);
    });
    let resp = post(
        adapter.addr,
        &jev_body(
            TASK,
            "@stub slow=700\n@stub a=x\nposting",
            &[("a", &["x", "y"])],
        ),
    );
    assert_eq!(resp.status, 504, "{}", String::from_utf8_lossy(&resp.body));
    assert_eq!(resp.json()["error"]["kind"], "deadline_exceeded");
    assert!(resp.json().get("answers").is_none());
}

#[test]
fn the_service_takes_the_callers_deadline_instead_of_its_own() {
    // request_timeout is 30 s; the caller's budget is 50 ms and the model needs 300 ms.
    let service = common::JevStub::service(Duration::from_secs(30), 8);
    let body = jev_body(
        TASK,
        "@stub slow=300\n@stub a=x\nposting",
        &[("a", &["x", "y"])],
    );
    let request = parsed(&translate(body.as_bytes()).unwrap().line);
    let started = Instant::now();
    let response = service.handle_request_by(&request, Deadline::after(Duration::from_millis(50)));
    match response {
        Response::Error(e) => assert_eq!(e.error, BackendError::DeadlineExceeded { limit_ms: 50 }),
        other => panic!("expected the caller's 50 ms deadline to fire, got {other:?}"),
    }
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn overload_is_a_503_with_retry_after_and_the_slot_frees_afterwards() {
    let adapter = start(common::JevStub::service(Duration::from_secs(30), 1), |_| {});
    let addr = adapter.addr;
    let slow = std::thread::spawn(move || {
        post(
            addr,
            &jev_body(
                TASK,
                "@stub slow=800\n@stub a=x\nposting",
                &[("a", &["x", "y"])],
            ),
        )
    });
    std::thread::sleep(Duration::from_millis(250));
    let busy = post(
        addr,
        &jev_body(TASK, "@stub a=x\nposting", &[("a", &["x", "y"])]),
    );
    assert_eq!(busy.status, 503, "{}", String::from_utf8_lossy(&busy.body));
    assert_eq!(busy.header("retry-after"), Some("1"));
    assert_eq!(busy.json()["error"]["kind"], "overloaded");
    assert_eq!(slow.join().unwrap().status, 200);
    let after = post(
        addr,
        &jev_body(TASK, "@stub a=x\nposting", &[("a", &["x", "y"])]),
    );
    assert_eq!(after.status, 200, "the in-flight slot leaked");
}

#[test]
fn only_a_loopback_host_a_json_body_and_no_browser_origin_are_served() {
    let adapter = stub_adapter();
    let body = jev_body(TASK, "@stub a=x\nposting", &[("a", &["x", "y"])]);
    let a = adapter.addr;

    assert_eq!(post(a, &body).status, 200, "the control");
    for host in ["localhost", "localhost:1", "127.0.0.1", "[::1]:80"] {
        let request = format!(
            "POST / HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        assert_eq!(send_raw(a, request.as_bytes()).status, 200, "Host: {host}");
    }
    // DNS rebinding: a name that is not loopback, whatever it resolves to. 421, never 403 (the
    // Jev client latches itself off for good on a 403).
    for host in ["evil.example", "127.0.0.1.evil.example", "10.0.0.5:80", ""] {
        let request = format!(
            "POST / HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        assert_eq!(
            send_raw(a, request.as_bytes()).status,
            421,
            "Host: {host:?}"
        );
    }
    assert_eq!(
        post_with(a, &body, &[("Origin", "https://evil.example")]).status,
        400,
        "a browser origin"
    );
    let text_plain = format!(
        "POST / HTTP/1.1\r\nHost: {a}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    assert_eq!(send_raw(a, text_plain.as_bytes()).status, 415);
    let get = format!("GET / HTTP/1.1\r\nHost: {a}\r\n\r\n");
    let resp = send_raw(a, get.as_bytes());
    assert_eq!((resp.status, resp.header("allow")), (405, Some("POST")));
    let chunked = format!(
        "POST / HTTP/1.1\r\nHost: {a}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
    );
    assert_eq!(send_raw(a, chunked.as_bytes()).status, 501);
    let no_length =
        format!("POST / HTTP/1.1\r\nHost: {a}\r\nContent-Type: application/json\r\n\r\n");
    assert_eq!(send_raw(a, no_length.as_bytes()).status, 411);
    let expect = format!(
        "POST / HTTP/1.1\r\nHost: {a}\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{{}}"
    );
    assert_eq!(send_raw(a, expect.as_bytes()).status, 417);
    let two_lengths = format!(
        "POST / HTTP/1.1\r\nHost: {a}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{{}}"
    );
    assert_eq!(send_raw(a, two_lengths.as_bytes()).status, 400);
    let bad_json = post(a, "{not json");
    assert_eq!(bad_json.status, 400);
    assert_eq!(bad_json.json()["error"]["kind"], "body_not_json");
}

#[test]
fn a_configured_token_is_required_and_a_wrong_one_is_a_401() {
    let adapter = start(common::JevStub::service(Duration::from_secs(30), 8), |o| {
        o.bearer_token = Some(Secret::new("s3cret-token"));
    });
    let body = jev_body(TASK, "@stub a=x\nposting", &[("a", &["x", "y"])]);
    assert_eq!(post(adapter.addr, &body).status, 401, "no token");
    let wrong = post_with(
        adapter.addr,
        &body,
        &[("Authorization", "Bearer s3cret-tokeN")],
    );
    assert_eq!(wrong.status, 401);
    assert_eq!(wrong.header("www-authenticate"), Some("Bearer"));
    assert_eq!(
        post_with(
            adapter.addr,
            &body,
            &[("Authorization", "Basic s3cret-token")]
        )
        .status,
        401
    );
    assert_eq!(
        post_with(
            adapter.addr,
            &body,
            &[("Authorization", "Bearer s3cret-token")]
        )
        .status,
        200
    );
}

#[test]
fn connections_are_capped_and_each_request_gets_its_own_answer() {
    let adapter = start(common::JevStub::service(Duration::from_secs(30), 8), |o| {
        o.max_connections = 2
    });
    let addr = adapter.addr;
    // Two connections that say nothing hold both slots; the third is told to retry, not queued.
    let idle: Vec<TcpStream> = (0..2).map(|_| TcpStream::connect(addr).unwrap()).collect();
    std::thread::sleep(Duration::from_millis(200));
    let third = read_resp(TcpStream::connect(addr).unwrap());
    assert_eq!(third.status, 503);
    assert_eq!(third.header("retry-after"), Some("1"));
    drop(idle);
    std::thread::sleep(Duration::from_millis(300));
    let body = jev_body(TASK, "@stub a=y\nposting", &[("a", &["x", "y"])]);
    assert_eq!(answers(&post(addr, &body))["a"]["choice"], "y");
}

#[test]
fn the_adapter_stops_when_asked_and_releases_its_port() {
    let adapter = stub_adapter();
    let addr = adapter.addr;
    drop(adapter);
    assert!(
        TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_err(),
        "the listener outlived its shutdown"
    );
}

// -- the real Jev client -----------------------------------------------------------------------

/// Runs Vani's own `decide/jev` client against this adapter. Needs the Vani checkout, so it is
/// `#[ignore]`d; run it with
///
/// `QD_VANI_DECIDE_DIR=<Vani>/decide cargo test -p qd-runtime --test jev_http -- --ignored`
///
/// A Go test that skipped does not count: the run fails unless every named test passed.
#[test]
#[ignore = "needs a Vani checkout (QD_VANI_DECIDE_DIR) and the go toolchain"]
fn vanis_jev_client_reads_answered_abstained_and_refused_correctly() {
    let dir = std::env::var("QD_VANI_DECIDE_DIR")
        .expect("QD_VANI_DECIDE_DIR must name Vani's decide/ module directory");
    let service = common::JevStub::service(Duration::from_secs(30), 8);
    let adapter = start(Arc::clone(&service), |o| {
        o.bearer_token = Some(Secret::new("e2e-token"))
    });
    let endpoint = format!("http://{}/v1/decisions", adapter.addr);
    let output = std::process::Command::new("go")
        .args([
            "test",
            "-count=1",
            "-v",
            "-run",
            "TestLappiAdapter",
            "./jev/",
        ])
        .current_dir(&dir)
        .env("GOWORK", "off")
        .env("QD_JEV_ENDPOINT", &endpoint)
        .env("QD_JEV_TOKEN", "e2e-token")
        .output()
        .expect("go test starts");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "go test failed:\n{text}");
    assert!(
        !text.contains("--- SKIP"),
        "a skipped Go test is not a pass:\n{text}"
    );
    for name in ["Answered", "Abstained", "Mixed", "Refused", "BadToken"] {
        assert!(
            text.contains(&format!("--- PASS: TestLappiAdapter/{name}")),
            "{name} did not run and pass:\n{text}"
        );
    }
}
