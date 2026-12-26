//! A Jev-compatible HTTP adapter over the one [`Service`] the qd socket uses.
//!
//! **The qd socket stays canonical.** This module owns no model logic and no request rules: it
//! translates the default Jev dialect (the one `decide/jev` sends to OpenRouter's Decisions API
//! and to any /v1/systemone server) into a qd request line, runs it through [`wire::parse_line`] and
//! [`Service::handle_request_by`], and translates the reply back. Everything is `std`: one
//! [`TcpListener`], one thread per connection under a cap, no HTTP crate.
//!
//! # The wire this adapter speaks
//!
//! Request (POST, any path, `Content-Type: application/json`, `Content-Length`, no chunking):
//!
//! ```text
//! {"model": "<any non-empty string>",
//!  "questions": {"<slot>": {"criteria": {"<option>": "<description>", ...},
//!                           "instructions": "<question>", "type": "choice"}, ...},
//!  "state": {"task": "<trained task id>", "text": "<context>", "order": {"<slot>": ["<option>", ...]}}}
//! ```
//!
//! * **The task rides in `state.task`**; `state.text` is the context (UTF-8). `state.order` is
//!   optional (below). Any other key anywhere is refused, so a caller written against another
//!   dialect fails loudly rather than being half read. The Gemini dialect's `input` is refused by
//!   name.
//! * `instructions` is qd's one `question`, so every slot must carry the same text.
//! * Only `choice` slots exist here. Option **descriptions are not read**: the option key is the
//!   option text qd renders, exactly as the socket's `options` are.
//! * **Order.** JSON objects are unordered and Go writes them with sorted keys, but qd indexes its
//!   answer rows by option position (a job-choice head's labels are positional). So slots and
//!   options are taken **sorted** unless `state.order` names an option list for a slot, which must
//!   be an exact permutation of that slot's `criteria` keys. A caller whose trained option order is
//!   not alphabetical must send `state.order`; one that does not will see qd's own refusal if the
//!   sorted shape is not the trained one.
//!
//! Reply (200): `{"answers": {"<slot>": {"choice", "confidence", "probabilities"}}, "usage": {"cost": 0}}`.
//!
//! # How qd's outcomes read through the real Jev client
//!
//! Jev has **no abstain**, and the default dialect has no route to `decide.Refused` (that is the
//! Gemini wire's). The mapping below was chosen by reading `jev.go`'s `readSlot`, `send` and
//! `Decide`, and is asserted against the real client in the Vani test
//! `decide/jev/lappi_adapter_e2e_test.go` (run by an `#[ignore]`d test in `tests/jev_http.rs`).
//!
//! | qd | HTTP | Jev client reads |
//! | --- | --- | --- |
//! | answered slot, not degraded | 200, `choice` = the option, `confidence` and `probabilities` from the model | `Answered` |
//! | `noul` slot | 200, `choice: ""` for that slot | `Failed` / `missing_choice` for that slot; other slots keep their answers |
//! | a degraded slot or envelope (reference backend, rebuilt runtime) | 200, `choice: ""` | the same: not answered, mirroring `decide/lappi`'s degraded-is-abstained |
//! | an answered slot with no model probability to report | 200, `choice: ""` | the same: never an answer without a probability, which the client would read as 0 |
//! | refusal (`Response::Refused`) | 422, `{"error": {"kind"}}`, **not retried** | `Unavailable` / `transport` plus an error |
//! | backend error: overloaded | 503 + `Retry-After: 1` | retried by the client, then `Unavailable` |
//! | backend error: deadline | 504 | retried within the client's own timeout |
//! | backend error: anything else | 424, **not retried** | `Unavailable` / `transport` |
//! | a request this dialect cannot carry | 400 | not retried |
//!
//! No reply ever uses 401, 402 or 403 for a qd outcome: the client latches itself **off for the
//! life of the process** on those (`ErrAuth`). 401 is used only for a wrong bearer token, where
//! latching off is what a misconfigured key deserves. A 429 or 5xx is used only where a retry can
//! help, because the client repeats those up to three times.
//!
//! **Probabilities.** `confidence` and `probabilities[choice]` are the model's first-pass calibrated
//! softmax ([`SlotAnswer::option_probabilities`], an in-process sidecar of the answer that is never
//! serialized, so the socket schema is unchanged). `probabilities` lists the request's options only:
//! the reserved `noul` row's mass is left out and nothing is renormalised, so the values sum to
//! `1 - p_noul`. They are over qd's options, not Jev's, and the client's caller owns any threshold.
//!
//! # Bounds and the security posture
//!
//! * **Loopback only.** [`JevServer::bind`] refuses any address other than 127.0.0.1 or ::1, by
//!   address (no name is ever resolved), and checks the bound address again. This narrows nothing
//!   the socket had and widens nothing: it adds a TCP port, which unlike the 0600 Unix socket is
//!   reachable by **every local user and every browser tab**. So: `Host` must name a loopback host
//!   (DNS rebinding), a request carrying `Origin` is refused (a browser), `Content-Type` must be
//!   JSON, and an optional bearer token ([`JevHttpOptions::bearer_token`]) closes the
//!   other-local-user gap. With no token configured, any local process can ask the model.
//! * Header block at most [`MAX_HEAD_BYTES`], body at most [`JevHttpOptions::max_body_bytes`] (an
//!   over-cap body is refused 413 and a bounded amount drained, so the reset does not eat the reply).
//! * **One deadline per request**, started at accept: it bounds the head, the body and the model
//!   (it is handed to the service as that request's deadline, replacing a fresh
//!   `request_timeout`) and an answer that lands after it is discarded for a 504. Delivering a reply
//!   gets a fixed [`REPLY_GRACE`] beyond it so the refusal itself can reach the client.
//! * Connections are capped and each is one thread; over the cap is answered 503 and closed. One
//!   request per connection (`Connection: close`).
//! * Nothing from `state.text` is logged or echoed: a refusal reply carries its `kind` only.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::answer::Deadline;
use crate::deadline::DeadlineStream;
use crate::refusal::BackendError;
use crate::schema::{Response, SlotAnswer, SlotValue};
use crate::serve::spawn_connection;
use crate::service::Service;
use crate::wire::{self, Incoming, MAX_PAYLOAD_BYTES, MAX_SLOTS};

/// The most bytes a request's line and headers may total.
pub const MAX_HEAD_BYTES: usize = 16 * 1024;
/// The most header lines a request may carry.
pub const MAX_HEADERS: usize = 64;
/// Time granted to deliver a reply after the request's deadline has passed.
pub const REPLY_GRACE: Duration = Duration::from_secs(2);
/// The longest `model` string read. It is not interpreted, only bounded.
const MAX_MODEL_BYTES: usize = 256;
/// How far past the cap a rejected body is drained, as `serve.rs` does for an over-cap line.
const DRAIN_CEILING: usize = MAX_PAYLOAD_BYTES * 4;

/// A bearer token that never prints itself.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(<redacted>)")
    }
}

#[derive(Debug, Clone)]
pub struct JevHttpOptions {
    /// Where to listen. Must be 127.0.0.1 or ::1; port 0 asks the OS.
    pub addr: SocketAddr,
    /// Concurrent connections. Beyond this a connection is answered 503 and closed.
    pub max_connections: usize,
    /// The most body bytes read. At most [`MAX_PAYLOAD_BYTES`], the socket's own line cap.
    pub max_body_bytes: usize,
    /// One deadline over reading the request, answering it, and nothing else.
    pub request_deadline: Duration,
    /// When set, every request must carry `Authorization: Bearer <token>`.
    pub bearer_token: Option<Secret>,
}

impl JevHttpOptions {
    pub fn new(addr: SocketAddr) -> Self {
        Self {
            addr,
            max_connections: 16,
            max_body_bytes: MAX_PAYLOAD_BYTES,
            request_deadline: Duration::from_secs(20),
            bearer_token: None,
        }
    }
}

/// Refuse every address but the two loopback literals.
///
/// `127.0.0.2` is loopback to the OS and is refused anyway: the contract is `127.0.0.1` and `::1`,
/// and an IPv4-mapped `::ffff:127.0.0.1` is neither.
pub fn check_loopback(addr: SocketAddr) -> io::Result<()> {
    let allowed = match addr.ip() {
        IpAddr::V4(ip) => ip == Ipv4Addr::LOCALHOST,
        IpAddr::V6(ip) => ip == Ipv6Addr::LOCALHOST,
    };
    if allowed {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "refusing to listen on {addr}: the Jev HTTP adapter binds 127.0.0.1 or ::1 only, \
                 because it speaks no encryption and (without a token) no authentication"
            ),
        ))
    }
}

/// A bound listener, split from [`JevServer::run`] so a caller knows the port before anything dials.
pub struct JevServer {
    listener: TcpListener,
    local: SocketAddr,
    service: Arc<Service>,
    options: JevHttpOptions,
    stop: Arc<AtomicBool>,
    live: Arc<AtomicUsize>,
}

/// Stops a running [`JevServer`] from another thread.
#[derive(Clone)]
pub struct JevShutdownHandle {
    stop: Arc<AtomicBool>,
    local: SocketAddr,
}

impl JevShutdownHandle {
    /// Set the flag and wake the blocked `accept` by dialling it, as the Unix server does.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect_timeout(&self.local, Duration::from_secs(1));
    }
}

impl std::fmt::Debug for JevServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JevServer")
            .field("local", &self.local)
            .field("max_connections", &self.options.max_connections)
            .field("live", &self.live)
            .finish()
    }
}

impl JevServer {
    pub fn bind(service: Arc<Service>, options: JevHttpOptions) -> io::Result<Self> {
        check_loopback(options.addr)?;
        if options.max_connections == 0
            || options.max_body_bytes == 0
            || options.max_body_bytes > MAX_PAYLOAD_BYTES
            || options.request_deadline.is_zero()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the Jev HTTP bounds must be non-zero, with max_body_bytes at most \
                     {MAX_PAYLOAD_BYTES}"
                ),
            ));
        }
        let listener = TcpListener::bind(options.addr)?;
        let local = listener.local_addr()?;
        check_loopback(local)?;
        Ok(Self {
            listener,
            local,
            service,
            options,
            stop: Arc::new(AtomicBool::new(false)),
            live: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local
    }

    pub fn shutdown_handle(&self) -> JevShutdownHandle {
        JevShutdownHandle {
            stop: Arc::clone(&self.stop),
            local: self.local,
        }
    }

    /// Accept until stopped, then join every connection thread.
    pub fn run(self) -> io::Result<()> {
        let mut connections: Vec<JoinHandle<()>> = Vec::new();
        for incoming in self.listener.incoming() {
            if self.stop.load(Ordering::SeqCst) {
                break;
            }
            let stream = match incoming {
                Ok(stream) => stream,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    eprintln!("qd serve: jev http accept failed: {error}");
                    continue;
                }
            };
            connections.retain(|h| !h.is_finished());
            if self.live.load(Ordering::SeqCst) >= self.options.max_connections {
                refuse_busy(stream);
                continue;
            }
            let service = Arc::clone(&self.service);
            let options = self.options.clone();
            match spawn_connection(&self.live, move || {
                serve_connection(&service, stream, &options)
            }) {
                Ok(handle) => connections.push(handle),
                Err(error) => {
                    eprintln!("qd serve: could not spawn a jev http connection thread: {error}");
                }
            }
        }
        self.stop.store(true, Ordering::SeqCst);
        for handle in connections {
            let _ = handle.join();
        }
        Ok(())
    }
}

fn refuse_busy(mut stream: TcpStream) {
    let _ = stream.set_write_timeout(Some(REPLY_GRACE));
    let reply = Reply::error(503, "overloaded").retry_after(1);
    let _ = write_reply(&mut stream, &reply);
    let _ = stream.shutdown(Shutdown::Both);
}

// -- one reply ---------------------------------------------------------------------------------

/// A status, a JSON body and the headers that vary.
struct Reply {
    status: u16,
    body: Value,
    retry_after: Option<u32>,
    allow: Option<&'static str>,
    www_authenticate: bool,
}

impl Reply {
    fn json(status: u16, body: Value) -> Self {
        Self {
            status,
            body,
            retry_after: None,
            allow: None,
            www_authenticate: false,
        }
    }

    /// `{"error": {"kind": ...}}`: a kind and nothing the request said.
    fn error(status: u16, kind: &str) -> Self {
        Self::json(status, json!({"error": {"kind": kind}}))
    }

    fn retry_after(mut self, seconds: u32) -> Self {
        self.retry_after = Some(seconds);
        self
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        417 => "Expectation Failed",
        421 => "Misdirected Request",
        422 => "Unprocessable Content",
        424 => "Failed Dependency",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

fn write_reply<W: Write>(writer: &mut W, reply: &Reply) -> io::Result<()> {
    let body = serde_json::to_vec(&reply.body)
        .unwrap_or_else(|_| br#"{"error":{"kind":"unserializable_reply"}}"#.to_vec());
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n",
        reply.status,
        reason(reply.status),
        body.len()
    );
    if let Some(seconds) = reply.retry_after {
        head.push_str(&format!("Retry-After: {seconds}\r\n"));
    }
    if let Some(allow) = reply.allow {
        head.push_str(&format!("Allow: {allow}\r\n"));
    }
    if reply.www_authenticate {
        head.push_str("WWW-Authenticate: Bearer\r\n");
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes())?;
    writer.write_all(&body)?;
    writer.flush()
}

// -- reading one request -----------------------------------------------------------------------

/// A request this adapter will not read on, with the reply to send and how much of an announced
/// body to drain first.
struct Reject {
    reply: Reply,
    drain: usize,
}

impl Reject {
    fn new(status: u16, kind: &str) -> Self {
        Self {
            reply: Reply::error(status, kind),
            drain: 0,
        }
    }

    fn draining(mut self, announced: usize) -> Self {
        self.drain = announced.min(DRAIN_CEILING);
        self
    }
}

struct Head {
    method: String,
    headers: Vec<(String, String)>,
}

impl Head {
    /// The one value of header `name`, or an error if it appears twice. A second `Host` or
    /// `Content-Length` is a request two parsers would read differently.
    fn one(&self, name: &str) -> Result<Option<&str>, Reject> {
        let mut found = None;
        for (k, v) in &self.headers {
            if k == name {
                if found.is_some() {
                    return Err(Reject::new(400, "duplicate_header"));
                }
                found = Some(v.as_str());
            }
        }
        Ok(found)
    }

    fn has(&self, name: &str) -> bool {
        self.headers.iter().any(|(k, _)| k == name)
    }
}

enum HeadRead {
    /// The peer closed before sending a byte; there is no one to reply to.
    Silent,
    Head(Head),
}

fn io_reject(error: &io::Error) -> Reject {
    match error.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => Reject::new(408, "request_timeout"),
        _ => Reject::new(400, "unreadable_request"),
    }
}

/// Read the request line and headers, holding at most [`MAX_HEAD_BYTES`].
fn read_head<R: BufRead>(reader: &mut R) -> Result<HeadRead, Reject> {
    let mut total = 0usize;
    let mut lines: Vec<String> = Vec::new();
    loop {
        let mut buf: Vec<u8> = Vec::new();
        let room = (MAX_HEAD_BYTES + 1).saturating_sub(total) as u64;
        let read = reader
            .by_ref()
            .take(room)
            .read_until(b'\n', &mut buf)
            .map_err(|e| io_reject(&e))?;
        if read == 0 {
            return if lines.is_empty() && total == 0 {
                Ok(HeadRead::Silent)
            } else {
                Err(Reject::new(400, "truncated_head"))
            };
        }
        total += read;
        if total > MAX_HEAD_BYTES {
            return Err(Reject::new(431, "head_over_cap"));
        }
        if buf.last() != Some(&b'\n') {
            return Err(Reject::new(400, "truncated_head"));
        }
        buf.pop();
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
        if buf.iter().any(|b| (*b < 0x20 && *b != b'\t') || *b == 0x7f) {
            return Err(Reject::new(400, "control_byte_in_head"));
        }
        let line = String::from_utf8(buf).map_err(|_| Reject::new(400, "head_not_utf8"))?;
        if line.is_empty() {
            if lines.is_empty() {
                // Tolerate no leading blank line: a request that begins with one is not ours.
                return Err(Reject::new(400, "empty_request_line"));
            }
            break;
        }
        if lines.len() > MAX_HEADERS {
            return Err(Reject::new(431, "too_many_headers"));
        }
        lines.push(line);
    }

    let mut parts = lines[0].split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(Reject::new(400, "bad_request_line"));
    };
    if target.is_empty() || target.contains('#') {
        return Err(Reject::new(400, "bad_request_target"));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(Reject::new(505, "http_version"));
    }
    let mut headers = Vec::with_capacity(lines.len() - 1);
    for line in &lines[1..] {
        let Some((name, value)) = line.split_once(':') else {
            return Err(Reject::new(400, "bad_header_line"));
        };
        if name.is_empty() || name.contains(|c: char| c.is_whitespace()) {
            return Err(Reject::new(400, "bad_header_name"));
        }
        headers.push((name.to_ascii_lowercase(), value.trim().to_string()));
    }
    Ok(HeadRead::Head(Head {
        method: method.to_string(),
        headers,
    }))
}

/// Whether a `Host` value names a loopback host. Anything else is a name that resolved here by
/// way of an attacker's DNS, which is the whole of a rebinding attack.
fn host_is_loopback(value: &str) -> bool {
    let host = match value.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => value.rsplit_once(':').map_or(value, |(host, _)| host),
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

/// Byte comparison whose time does not depend on where the first difference is.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u64;
    for i in 0..a.len().max(b.len()) {
        diff |= u64::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    diff == 0
}

/// Everything about the head that decides whether to read the body, in the order a caller should
/// be told about it. Returns the declared body length.
fn vet_head(head: &Head, options: &JevHttpOptions) -> Result<usize, Reject> {
    // The length first, so every later refusal knows how much body to drain.
    let announced = match head.one("content-length")? {
        Some(v) if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) => {
            v.parse::<usize>().ok()
        }
        Some(_) => return Err(Reject::new(400, "bad_content_length")),
        None => None,
    };
    let drain = announced.unwrap_or(0);

    if head.method != "POST" {
        let mut reject = Reject::new(405, "method").draining(drain);
        reject.reply.allow = Some("POST");
        return Err(reject);
    }
    match head.one("host")? {
        Some(host) if host_is_loopback(host) => {}
        // 421, not 403: the Jev client switches itself off for good on a 403.
        _ => return Err(Reject::new(421, "host_not_loopback").draining(drain)),
    }
    if head.has("origin") {
        return Err(Reject::new(400, "browser_origin").draining(drain));
    }
    if let Some(Secret(token)) = &options.bearer_token {
        let presented = head
            .one("authorization")?
            .and_then(|v| v.strip_prefix("Bearer "))
            .unwrap_or("");
        if !constant_time_eq(presented.as_bytes(), token.as_bytes()) {
            let mut reject = Reject::new(401, "bad_token").draining(drain);
            reject.reply.www_authenticate = true;
            return Err(reject);
        }
    }
    let json_type = head.one("content-type")?.is_some_and(|v| {
        let media = v.split(';').next().unwrap_or("").trim();
        media.eq_ignore_ascii_case("application/json")
    });
    if !json_type {
        return Err(Reject::new(415, "content_type").draining(drain));
    }
    if head.has("expect") {
        return Err(Reject::new(417, "expect").draining(drain));
    }
    if head.has("transfer-encoding") {
        return Err(Reject::new(501, "chunked_unsupported"));
    }
    let Some(announced) = announced else {
        return match head.one("content-length")? {
            Some(_) => Err(Reject::new(413, "body_over_cap")),
            None => Err(Reject::new(411, "content_length_required")),
        };
    };
    if announced > options.max_body_bytes {
        return Err(Reject::new(413, "body_over_cap").draining(announced));
    }
    Ok(announced)
}

// -- translating the request -------------------------------------------------------------------

/// A request this dialect cannot carry: nothing was asked of the model.
#[derive(Debug, PartialEq, Eq)]
pub struct BadRequest(pub &'static str);

/// One validated Jev request, as qd's wire line plus what is needed to read the reply.
#[derive(Debug)]
pub struct Translated {
    /// The qd request, as the socket would receive it.
    pub line: Vec<u8>,
    /// Each slot's options in the order qd was given them.
    pub options: BTreeMap<String, Vec<String>>,
}

fn as_object<'a>(
    value: &'a Value,
    what: &'static str,
) -> Result<&'a Map<String, Value>, BadRequest> {
    value.as_object().ok_or(BadRequest(what))
}

fn only_keys(
    map: &Map<String, Value>,
    allowed: &[&str],
    unknown: &'static str,
) -> Result<(), BadRequest> {
    if map.keys().all(|k| allowed.contains(&k.as_str())) {
        Ok(())
    } else {
        Err(BadRequest(unknown))
    }
}

/// Read a default-dialect Jev body into a qd request line.
pub fn translate(body: &[u8]) -> Result<Translated, BadRequest> {
    let value: Value = serde_json::from_slice(body).map_err(|_| BadRequest("body_not_json"))?;
    let top = as_object(&value, "body_not_object")?;
    if top.contains_key("input") {
        return Err(BadRequest("gemini_dialect_unsupported"));
    }
    only_keys(
        top,
        &["model", "questions", "state"],
        "unknown_top_level_field",
    )?;
    match top.get("model").and_then(Value::as_str) {
        Some(m) if !m.trim().is_empty() && m.len() <= MAX_MODEL_BYTES => {}
        _ => return Err(BadRequest("model_invalid")),
    }
    let questions = as_object(
        top.get("questions")
            .ok_or(BadRequest("questions_missing"))?,
        "questions_not_object",
    )?;
    if questions.is_empty() || questions.len() > MAX_SLOTS {
        return Err(BadRequest("questions_count"));
    }
    let state = as_object(
        top.get("state").ok_or(BadRequest("state_missing"))?,
        "state_not_object",
    )?;
    only_keys(state, &["task", "text", "order"], "unknown_state_field")?;
    let task = state
        .get("task")
        .and_then(Value::as_str)
        .ok_or(BadRequest("state_task_missing"))?;
    let text = state
        .get("text")
        .and_then(Value::as_str)
        .ok_or(BadRequest("state_text_missing"))?;
    let order = match state.get("order") {
        None => None,
        Some(v) => Some(as_object(v, "state_order_not_object")?),
    };

    let mut instructions: Option<&str> = None;
    let mut slots: Vec<Value> = Vec::with_capacity(questions.len());
    let mut options: BTreeMap<String, Vec<String>> = BTreeMap::new();
    // `serde_json`'s map without `preserve_order` iterates sorted, which is the contract; collect
    // through a `BTreeMap` so that holds whatever the feature set.
    let sorted: BTreeMap<&String, &Value> = questions.iter().collect();
    for (name, question) in sorted {
        let q = as_object(question, "question_not_object")?;
        only_keys(
            q,
            &["criteria", "instructions", "type"],
            "unknown_question_field",
        )?;
        if q.get("type").and_then(Value::as_str) != Some("choice") {
            return Err(BadRequest("question_type_unsupported"));
        }
        let text_of = q
            .get("instructions")
            .and_then(Value::as_str)
            .ok_or(BadRequest("instructions_missing"))?;
        match instructions {
            None => instructions = Some(text_of),
            Some(first) if first == text_of => {}
            Some(_) => return Err(BadRequest("instructions_differ_between_slots")),
        }
        let criteria = as_object(
            q.get("criteria").ok_or(BadRequest("criteria_missing"))?,
            "criteria_not_object",
        )?;
        if criteria.values().any(|d| !d.is_string()) {
            return Err(BadRequest("criteria_description_not_string"));
        }
        let keys: BTreeSet<&String> = criteria.keys().collect();
        let ordered: Vec<String> = match order.and_then(|o| o.get(name.as_str())) {
            None => keys.iter().map(|k| (*k).clone()).collect(),
            Some(Value::Array(list)) => {
                let mut seen = BTreeSet::new();
                let mut out = Vec::with_capacity(list.len());
                for item in list {
                    let Some(option) = item.as_str() else {
                        return Err(BadRequest("state_order_entry_not_string"));
                    };
                    if !seen.insert(option) {
                        return Err(BadRequest("state_order_not_a_permutation"));
                    }
                    out.push(option.to_string());
                }
                let listed: BTreeSet<&String> = out.iter().collect();
                if listed != keys {
                    return Err(BadRequest("state_order_not_a_permutation"));
                }
                out
            }
            Some(_) => return Err(BadRequest("state_order_entry_not_array")),
        };
        slots.push(json!({"name": name, "type": "choice", "options": ordered}));
        options.insert(name.clone(), ordered);
    }
    if let Some(order) = order
        && order.keys().any(|slot| !questions.contains_key(slot))
    {
        return Err(BadRequest("state_order_names_unknown_slot"));
    }

    let line = serde_json::to_vec(&json!({
        "schema_version": 1,
        "task": task,
        "context_b64": crate::b64::encode(text.as_bytes()),
        "context_len": text.len(),
        "question": instructions.unwrap_or(""),
        "slots": slots,
        "route": "generic",
    }))
    .map_err(|_| BadRequest("request_not_serializable"))?;
    Ok(Translated { line, options })
}

// -- translating the reply ---------------------------------------------------------------------

/// The reading of one answered slot, or `None` when it must not be reported as answered.
fn answered_slot(answer: &SlotAnswer, options: &[String]) -> Option<Value> {
    if answer.noul || answer.degraded {
        return None;
    }
    let Some(SlotValue::Choice(choice)) = &answer.value else {
        return None;
    };
    let index = options.iter().position(|o| o == choice)?;
    let probabilities = answer.option_probabilities.as_ref()?;
    if probabilities.len() != options.len()
        || probabilities
            .iter()
            .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return None;
    }
    let map: Map<String, Value> = options
        .iter()
        .zip(probabilities)
        .map(|(option, p)| (option.clone(), json!(p)))
        .collect();
    Some(json!({
        "choice": choice,
        "confidence": probabilities[index],
        "probabilities": map,
    }))
}

/// What the Jev client reads as "not answered": no choice, no confidence, nothing invented.
fn unanswered_slot() -> Value {
    json!({"choice": "", "confidence": null, "probabilities": {}})
}

/// Turn the service's reply into this dialect's. Pure, so the whole mapping table is testable.
pub fn reply_for(
    response: &Response,
    options: &BTreeMap<String, Vec<String>>,
) -> (u16, Value, Option<u32>) {
    match response {
        Response::Ok(envelope) => {
            let answers: Map<String, Value> = options
                .iter()
                .map(|(name, opts)| {
                    let reading = if envelope.degraded {
                        None
                    } else {
                        envelope
                            .slots
                            .get(name)
                            .and_then(|a| answered_slot(a, opts))
                    };
                    (name.clone(), reading.unwrap_or_else(unanswered_slot))
                })
                .collect();
            (200, json!({"answers": answers, "usage": {"cost": 0}}), None)
        }
        Response::Refused(envelope) => (
            422,
            json!({"error": {"kind": envelope.refusal.kind()}}),
            None,
        ),
        Response::Error(envelope) => {
            let kind = envelope.error.kind();
            let (status, retry) = match envelope.error {
                BackendError::Overloaded { .. } => (503, Some(1)),
                BackendError::DeadlineExceeded { .. } => (504, None),
                _ => (424, None),
            };
            (status, json!({"error": {"kind": kind}}), retry)
        }
    }
}

// -- one connection ----------------------------------------------------------------------------

fn serve_connection(service: &Service, stream: TcpStream, options: &JevHttpOptions) {
    let deadline_at = Instant::now() + options.request_deadline;
    let _ = stream.set_nodelay(true);
    let Ok(read_half) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(DeadlineStream::new(read_half, deadline_at));
    let mut writer = DeadlineStream::new(stream, deadline_at + REPLY_GRACE);

    let (reply, drain) = match handle(service, &mut reader, options, deadline_at) {
        Some(outcome) => outcome,
        None => return,
    };
    let _ = write_reply(&mut writer, &reply);
    let _ = writer.get_ref().shutdown(Shutdown::Write);
    // Read off what a refused request had still to send, within the one deadline, so closing does
    // not reset the connection before the client has read the refusal.
    let mut left = drain;
    let mut scratch = [0u8; 8192];
    while left > 0 {
        match reader.read(&mut scratch) {
            Ok(0) | Err(_) => break,
            Ok(n) => left = left.saturating_sub(n),
        }
    }
}

/// Read, answer, and report what to send and how much body is left to drain. `None`: nobody to
/// reply to.
fn handle<R: BufRead>(
    service: &Service,
    reader: &mut R,
    options: &JevHttpOptions,
    deadline_at: Instant,
) -> Option<(Reply, usize)> {
    let head = match read_head(reader) {
        Ok(HeadRead::Silent) => return None,
        Ok(HeadRead::Head(head)) => head,
        Err(reject) => return Some((reject.reply, reject.drain)),
    };
    let length = match vet_head(&head, options) {
        Ok(length) => length,
        Err(reject) => return Some((reject.reply, reject.drain)),
    };
    let mut body = vec![0u8; length];
    if let Err(error) = reader.read_exact(&mut body) {
        let reject = if error.kind() == io::ErrorKind::UnexpectedEof {
            Reject::new(400, "body_shorter_than_content_length")
        } else {
            io_reject(&error)
        };
        return Some((reject.reply, 0));
    }

    let translated = match translate(&body) {
        Ok(t) => t,
        Err(BadRequest(kind)) => return Some((Reply::error(400, kind), 0)),
    };
    drop(body);
    let request = match wire::parse_line(&translated.line) {
        Ok(Incoming::Request(request)) => *request,
        // The line was built without an `op`, so this arm is unreachable; refuse rather than
        // guess if that ever changes.
        Ok(Incoming::Op(_)) => return Some((Reply::error(400, "op_not_allowed"), 0)),
        Err(refusal) => {
            let response = service.refuse(refusal);
            let (status, body, retry) = reply_for(&response, &translated.options);
            return Some((finish(status, body, retry), 0));
        }
    };

    let now = Instant::now();
    let service_cap = service.config().request_timeout;
    let at = deadline_at.min(now + service_cap);
    let deadline = Deadline::at(at, at.saturating_duration_since(now));
    let response = service.handle_request_by(&request, deadline);

    if Instant::now() > deadline_at {
        // The answer, if there is one, arrived after the client's budget. It is dropped, not
        // delivered late: a single deadline is a bound, not a hint.
        let limit_ms = options
            .request_deadline
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        let late = Response::failed(BackendError::DeadlineExceeded { limit_ms });
        let (status, body, retry) = reply_for(&late, &translated.options);
        return Some((finish(status, body, retry), 0));
    }
    let (status, body, retry) = reply_for(&response, &translated.options);
    Some((finish(status, body, retry), 0))
}

fn finish(status: u16, body: Value, retry: Option<u32>) -> Reply {
    let mut reply = Reply::json(status, body);
    reply.retry_after = retry;
    reply
}
