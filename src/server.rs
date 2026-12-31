//! # The server
//!
//! Accepts connections, reads each one's request, and answers it from a [`Backend`], on a thread per connection.
//!
//! ```text
//!   GET  /health                   {"status":"ok"}                         (no API key needed)
//!   GET  /v1/models                the backend's models
//!   POST /v1/chat/completions      a chat reply, whole or as server-sent events
//!   POST /v1/completions           a plain completion, whole or as server-sent events
//!   POST /v1/embeddings            one vector for each input, where the backend makes them
//!   POST /v1/rerank                a score for each document against a query (also /rerank, /v1/reranking, /reranking)
//!   GET  /tensrun/v1/info          what the backend says of itself, and the server (not part of OpenAI's API)
//!   POST /tensrun/v1/stop          stops the server, where [`Options::allow_stop`] is set
//!   GET  /                         a page to chat in a browser, where [`Options::chat_page`] is set (no API key needed)
//! ```
//!
//! The `/v1` may be left out (`/chat/completions`), as other local servers allow. With [`Options::api_key`]
//! set, every request but `/health` and the chat page must carry it (`Authorization: Bearer <key>`).
//!
//! **Before a body is read** the request's head is looked at: a request without the key is refused then, and so
//! is one that a web page may have sent, on a server listening on a loopback address (127.0.0.1, `::1`):
//! a `Host` header that names anything but a loopback host, or an `Origin` that is not a loopback origin, is a
//! 403. A page of another site cannot then reach the server, not even through a name of its own that it points at
//! this machine. A Unix socket and a server listening on another address are not checked in this way: they have
//! the API key. At most [`Options::max_connections`] connections are handled at once; one more is answered 503.
//!
//! The endpoints, the shapes of the answers and of the stream are those of OpenAI's API description, with the
//! extensions local servers accept where they do not contradict it.
//!
//! **A streamed answer** begins when its first piece is made: a request the backend refuses before that is
//! answered with its error status, as a whole answer would be. An error after that is an event holding the error
//! object, as local servers send it. **A client that leaves** stops its generation, and the backend is told: for
//! a streamed answer the next piece cannot be sent; for a whole one, the connection is looked at every 16 pieces.
//! A backend that panics does not end the server: its client gets a 500, if nothing was sent to it yet.
//!
//! **Stopping.** [`Server::serve`] returns when [`Server::stopper`] is set (the program's Ctrl-C), or when no
//! request has been answered for [`Options::idle_exit`]: running generations are told to stop and waited for. A
//! whole answer cut short by the stop is a 503 ("the server is stopping"), not a reply that seems complete.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tensapi::chat::{ChatChunk, ChatMessage, ChatRequest, ChatResponse, Content, Delta};
use tensapi::common::{ApiError, ErrorBody, FinishReason, kinds, now};
use tensapi::completion::{CompletionRequest, CompletionResponse};
use tensapi::embeddings::EmbeddingRequest;
use tensapi::models::ModelList;
use tensapi::rerank::{RerankAnswer, RerankRequest};
use tensapi::sse;

use crate::backend::{Backend, Failure, Piece};
use crate::http::{Connection, Listener, Refused, Request};

/// The type of every whole JSON answer. JSON is UTF-8 (RFC 8259), but some clients read an answer whose type names
/// no character set as another: PowerShell 5's Invoke-WebRequest and Invoke-RestMethod, which Windows has built in,
/// showed "fran\u{e7}ais" as "franAais" (2026-12-14). Streams are UTF-8 by their own definition (`text/event-stream`).
const JSON: &str = "application/json; charset=utf-8";

/// How long a client whose request was refused unread may go on sending it ([`Connection::let_go`]): long enough for a
/// request of tens of megabytes on a local network, short enough not to hold a connection for nothing.
const REFUSED_WITHIN: Duration = Duration::from_secs(1);

/// The files of the chat page ([`Options::chat_page`]): path, type and contents.
const PAGE: [(&str, &str, &str); 3] = [
    ("/", "text/html; charset=utf-8", include_str!("page/chat.html")),
    ("/chat.js", "text/javascript; charset=utf-8", include_str!("page/chat.js")),
    ("/chat.css", "text/css; charset=utf-8", include_str!("page/chat.css")),
];

/// What a browser lets the chat page do: run and style itself with this server's files alone, talk to this server alone,
/// show the pictures the user adds, and be in no other page's frame. A browser asks for the files again each time, so
/// that a newer server's page is not mixed with an older one's.
const PAGE_HEADERS: &str = "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; \
     connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n\
     X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nCache-Control: no-cache\r\n";

/// A server's settings.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Options {
    /// The key every request (but `/health`) must carry, as `Authorization: Bearer <key>` (the word `Bearer` in
    /// any case); `None` asks for none. An empty key is never matched: every request but `/health` is refused.
    pub api_key: Option<String>,
    /// Stop serving when no request has been answered for this long; `None` serves until stopped.
    pub idle_exit: Option<Duration>,
    /// The most bytes of a request's body that are read.
    pub max_body: usize,
    /// Whether `POST /tensrun/v1/stop` stops the server: for a server that only its owner can reach (a Unix
    /// socket), which a program started in the background and must be able to end. Off unless set. On a TCP
    /// address the request must still carry the API key where one is set, and pass the check of its host and
    /// origin on a loopback address (see the module's documentation).
    pub allow_stop: bool,
    /// What the server calls itself: sent as every answer's `Server` header and given in `/tensrun/v1/info`
    /// (`server.name`), as `product/version (comment)`, such as `tensrun/0.138.0 (goldnode)`. Characters that a
    /// header cannot hold (control characters) are left out. `None` sends no `Server` header.
    pub server: Option<String>,
    /// The most connections handled at once; one more is answered 503 and closed.
    pub max_connections: usize,
    /// Whether `GET /` answers with a page to chat with the model in a browser (`/chat.js` and `/chat.css` are its
    /// parts). The page uses `/v1/models` and `/v1/chat/completions` as any program does, loads nothing from elsewhere,
    /// and keeps the conversation in the browser's memory alone. It is sent without the API key, which it asks for and
    /// sends with its requests. Off unless set.
    pub chat_page: bool,
}

impl Options {
    /// With [`Options::api_key`] set to `key`.
    #[must_use]
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// With [`Options::idle_exit`] set to `after`.
    #[must_use]
    pub fn with_idle_exit(mut self, after: Duration) -> Self {
        self.idle_exit = Some(after);
        self
    }

    /// With [`Options::max_body`] set to `bytes`.
    #[must_use]
    pub fn with_max_body(mut self, bytes: usize) -> Self {
        self.max_body = bytes;
        self
    }

    /// With [`Options::allow_stop`] set to `allow`.
    #[must_use]
    pub fn with_allow_stop(mut self, allow: bool) -> Self {
        self.allow_stop = allow;
        self
    }

    /// With [`Options::server`] set to `name`.
    #[must_use]
    pub fn with_server(mut self, name: impl Into<String>) -> Self {
        self.server = Some(name.into());
        self
    }

    /// With [`Options::chat_page`] set to `on`.
    #[must_use]
    pub fn with_chat_page(mut self, on: bool) -> Self {
        self.chat_page = on;
        self
    }

    /// With [`Options::max_connections`] set to `count`.
    #[must_use]
    pub fn with_max_connections(mut self, count: usize) -> Self {
        self.max_connections = count;
        self
    }
}

impl Default for Options {
    /// No key, no idle exit, bodies of up to 64 MiB, no stop endpoint, no `Server` header, 64 connections at once, no chat page.
    fn default() -> Self {
        Options {
            api_key: None,
            idle_exit: None,
            max_body: 64 << 20,
            allow_stop: false,
            server: None,
            max_connections: 64,
            chat_page: false,
        }
    }
}

/// Why [`Server::serve`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stopped {
    /// [`Server::stopper`] was set.
    Asked,
    /// No request was answered for [`Options::idle_exit`].
    Idle,
}

/// An OpenAI-compatible server over a [`Backend`].
pub struct Server {
    shared: Arc<Shared>,
}

/// A server kept from being idle while this lives ([`Server::busy`]).
pub struct Busy {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Busy").finish_non_exhaustive()
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        *self.shared.last.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        self.shared.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

struct Shared {
    backend: Arc<dyn Backend>,
    options: Options,
    /// Set to stop serving.
    stop: Arc<AtomicBool>,
    /// Requests being answered now, and work the program marked ([`Server::busy`]).
    in_flight: AtomicUsize,
    /// Connections being handled now.
    connections: AtomicUsize,
    /// When the last request was accepted or answered.
    last: Mutex<Instant>,
    /// Requests answered since the server began.
    answered: AtomicU64,
}

impl std::fmt::Debug for Server {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Server").field("options", &self.shared.options).finish_non_exhaustive()
    }
}

impl Server {
    /// A server answering from `backend`.
    pub fn new(backend: Arc<dyn Backend>, options: Options) -> Self {
        let shared = Shared {
            backend,
            options,
            stop: Arc::new(AtomicBool::new(false)),
            in_flight: AtomicUsize::new(0),
            connections: AtomicUsize::new(0),
            last: Mutex::new(Instant::now()),
            answered: AtomicU64::new(0),
        };
        Server { shared: Arc::new(shared) }
    }

    /// The flag that stops the server when set to true, from any thread (a Ctrl-C handler, say).
    pub fn stopper(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shared.stop)
    }

    /// Marks the server busy until the value returned is dropped: the idle time ([`Options::idle_exit`]) does not
    /// run meanwhile, and starts afresh afterwards. For work the server's program does that is not a request: a
    /// model still loading behind a server that already listens.
    pub fn busy(&self) -> Busy {
        self.shared.in_flight.fetch_add(1, Ordering::Relaxed);
        Busy { shared: Arc::clone(&self.shared) }
    }

    /// Serves `listener`'s clients until stopped or idle for too long; says which.
    ///
    /// # Errors
    ///
    /// The listener's: it can no longer accept.
    pub fn serve(&self, listener: Listener) -> std::io::Result<Stopped> {
        // Between clients the loop looks at the stop flag and the idle time.
        listener.set_nonblocking(true)?;
        *self.shared.last.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        let why = loop {
            if self.shared.stop.load(Ordering::Relaxed) {
                break Stopped::Asked;
            }
            if let Some(idle) = self.shared.options.idle_exit
                && self.shared.in_flight.load(Ordering::Relaxed) == 0
                && self.shared.last.lock().unwrap_or_else(|e| e.into_inner()).elapsed() >= idle
            {
                break Stopped::Idle;
            }
            match listener.accept() {
                Ok(mut connection) => {
                    let shared = Arc::clone(&self.shared);
                    if shared.connections.load(Ordering::Relaxed) >= shared.options.max_connections {
                        let failure = Failure::unavailable(format!(
                            "the server is handling as many connections as it takes ({}): try again later",
                            shared.options.max_connections
                        ));
                        connection.server = shared.server_name();
                        connection.turn_away(failure.status, JSON, &error_body(&failure.error));
                        continue;
                    }
                    shared.in_flight.fetch_add(1, Ordering::Relaxed);
                    shared.connections.fetch_add(1, Ordering::Relaxed);
                    std::thread::spawn(move || {
                        // Counted out however the handling ends, a panic included.
                        let _handling = Handling(Arc::clone(&shared));
                        let handled =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shared.handle(&mut connection)));
                        // Only work counts against the idle time: a look at the server's health or state (a
                        // program listing servers) does not keep an idle one alive.
                        match handled {
                            Ok(false) => {}
                            Ok(true) => *shared.last.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now(),
                            Err(_) => {
                                log::error!("a request's handler panicked");
                                shared.answer_panic(&mut connection);
                                *shared.last.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
                            }
                        }
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(20)),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => {
                    // A client that left between connecting and being accepted, or too many open files: not the
                    // listener's end.
                    log::debug!("accept: {e}");
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        };
        // Running generations see the stop flag at their next piece; give them a moment to end.
        self.shared.stop.store(true, Ordering::Relaxed);
        let waited = Instant::now();
        while self.shared.in_flight.load(Ordering::Relaxed) > 0 && waited.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(20));
        }
        Ok(why)
    }
}

/// A connection being handled: counted out of the requests in flight and the connections when dropped.
struct Handling(Arc<Shared>);

impl Drop for Handling {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
        self.0.connections.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The path of an endpoint without its `/v1`, which may be left out (`/chat/completions`), as other local servers
/// allow.
fn endpoint(path: &str) -> &str {
    path.strip_prefix("/v1").filter(|rest| rest.starts_with('/')).unwrap_or(path)
}

/// Whether `host` (a `Host` header's value, or an origin's host) names this machine's loopback network:
/// `localhost`, an address in 127.0.0.0/8, or `[::1]`, with or without a port.
fn loopback_host(host: &str) -> bool {
    let (name, port) = match host.strip_prefix('[') {
        Some(rest) => match rest.split_once(']') {
            Some((address, port)) => (address, port),
            None => return false,
        },
        // The port keeps its colon, as after a bracketed address.
        None => host.split_at(host.find(':').unwrap_or(host.len())),
    };
    let port_ok = port.is_empty()
        || port
            .strip_prefix(':')
            .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()));
    let name_ok = if host.starts_with('[') {
        name.parse::<std::net::Ipv6Addr>().is_ok_and(|address| address.is_loopback())
    } else {
        name.eq_ignore_ascii_case("localhost") || name.parse::<std::net::Ipv4Addr>().is_ok_and(|a| a.is_loopback())
    };
    port_ok && name_ok
}

/// Whether `origin` (an `Origin` header's value) is a page of this machine's loopback network: `http` or `https`,
/// and a host as [`loopback_host`] takes it. `null` (a page of no site, such as a file) is not.
fn loopback_origin(origin: &str) -> bool {
    let Some((scheme, host)) = origin.split_once("://") else { return false };
    (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")) && loopback_host(host)
}

/// Whether `sent` is `key`, compared in a time that depends on their lengths alone, not on where they first differ.
fn same_key(sent: &[u8], key: &[u8]) -> bool {
    sent.len() == key.len() && sent.iter().zip(key).fold(0u8, |differ, (a, b)| differ | (a ^ b)) == 0
}

/// An id for an answer: `prefix`, the time and a count, so that no two of a server's answers share one.
fn new_id(prefix: &str) -> String {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("{prefix}-{nanos:x}{:04x}", COUNT.fetch_add(1, Ordering::Relaxed) & 0xffff)
}

fn error_body(error: &ApiError) -> Vec<u8> {
    serde_json::to_vec(&ErrorBody { error: error.clone() }).unwrap_or_default()
}

impl Shared {
    /// [`Options::server`] without the characters a header cannot hold.
    fn server_name(&self) -> Option<String> {
        self.options.server.as_ref().map(|name| name.chars().filter(|c| !c.is_control()).collect())
    }

    /// One connection: its request read, routed and answered. A client that leaves is not an error to report.
    /// Returns whether the request was work for the model (a generation, or an attempt at one), not a look at the
    /// server.
    fn handle(&self, connection: &mut Connection) -> bool {
        let started = Instant::now();
        connection.server = self.server_name();
        let refused = |connection: &mut Connection, status: u16, message: String| {
            let failure = Failure::new(status, kinds::INVALID_REQUEST, message);
            let _ = connection.respond(status, JSON, &error_body(&failure.error));
            connection.let_go(REFUSED_WITHIN, u64::MAX);
        };
        let mut request = match connection.read_head() {
            Ok(request) => request,
            Err(Refused::Gone) => return false,
            Err(Refused::Bad(status, message)) => {
                refused(connection, status, message);
                return false;
            }
        };
        // The head decides whether the body is read at all.
        if let Err(failure) = self.admit(&request, connection.loopback) {
            // A 401 says how to authenticate (RFC 9110 section 11.6.1).
            let headers = if failure.status == 401 { "WWW-Authenticate: Bearer\r\n" } else { "" };
            let _ = connection.respond_with(failure.status, JSON, headers, &error_body(&failure.error));
            connection.let_go(REFUSED_WITHIN, u64::MAX);
            self.answered.fetch_add(1, Ordering::Relaxed);
            log::info!("{} {} -> {}", request.method, request.path, failure.status);
            return false;
        }
        match connection.read_body(&mut request, self.options.max_body) {
            Ok(()) => {}
            Err(Refused::Gone) => return false,
            Err(Refused::Bad(status, message)) => {
                refused(connection, status, message);
                return false;
            }
        }
        let status = match self.route(&request, connection) {
            Ok(status) => status,
            Err(failure) => {
                self.answer_failure(connection, &failure);
                failure.status
            }
        };
        self.answered.fetch_add(1, Ordering::Relaxed);
        log::info!("{} {} -> {status} in {:.2} s", request.method, request.path, started.elapsed().as_secs_f64());
        request.method == "POST" && !request.path.ends_with("/stop")
    }

    /// Answers with `failure`: with its status where nothing was sent yet; inside a streamed answer that has
    /// begun, as an event that ends it.
    fn answer_failure(&self, connection: &mut Connection, failure: &Failure) {
        if connection.is_streaming() {
            let _ = connection.send(&sse::event(&ErrorBody { error: (*failure.error).clone() }).unwrap_or_default());
            let _ = connection.end_stream();
        } else if !connection.answered() {
            let _ = connection.respond(failure.status, JSON, &error_body(&failure.error));
        }
    }

    /// Answers a request whose handling panicked (in its backend, most likely): a 500, where the client can still
    /// be told.
    fn answer_panic(&self, connection: &mut Connection) {
        self.answer_failure(connection, &Failure::server("the server failed while answering this request"));
    }

    /// Whether a request may be read further, from its head: a request that a web page may have sent to a server
    /// on a loopback address (`loopback`) is a 403, one without the API key a 401.
    fn admit(&self, request: &Request, loopback: bool) -> Result<(), Failure> {
        if loopback {
            if request.header("host").is_some_and(|host| !loopback_host(host)) {
                return Err(Failure::new(
                    403,
                    kinds::PERMISSION,
                    "this server answers requests sent to this machine's own address (localhost) only",
                ));
            }
            if request.header("origin").is_some_and(|origin| !loopback_origin(origin)) {
                return Err(Failure::new(
                    403,
                    kinds::PERMISSION,
                    "this server answers no requests from web pages of other sites",
                ));
            }
        }
        let open = endpoint(&request.path) == "/health" || self.page(request).is_some();
        if !open && !self.authorized(request) {
            return Err(Failure::new(
                401,
                kinds::AUTHENTICATION,
                "this server needs its API key: Authorization: Bearer <key>",
            ));
        }
        Ok(())
    }

    /// The type and contents of the file of the chat page that `request` asks for, where the page is on.
    fn page(&self, request: &Request) -> Option<(&'static str, &'static str)> {
        let on = self.options.chat_page && request.method == "GET";
        PAGE.iter().find(|(path, ..)| on && *path == request.path).map(|&(_, kind, text)| (kind, text))
    }

    /// Answers `request`; the status answered, or the failure to answer with.
    fn route(&self, request: &Request, connection: &mut Connection) -> Result<u16, Failure> {
        if let Some((kind, text)) = self.page(request) {
            let _ = connection.respond_with(200, kind, PAGE_HEADERS, text.as_bytes());
            return Ok(200);
        }
        let path = endpoint(&request.path);
        let get = request.method == "GET";
        let post = request.method == "POST";
        let json = |value: &Value| serde_json::to_vec(value).unwrap_or_default();
        let whole = |connection: &mut Connection, body: Vec<u8>| {
            // A client that left gets no answer; the request was still answered as far as the server goes.
            let _ = connection.respond(200, JSON, &body);
            Ok(200)
        };
        match path {
            "/health" if get => whole(connection, json(&json!({"status": "ok"}))),
            "/models" if get => {
                whole(connection, serde_json::to_vec(&ModelList::new(self.backend.models())).unwrap_or_default())
            }
            "/tensrun/v1/info" if get => {
                // The backend's own account, and the server's: how long it has been idle and may be.
                let mut info = self.backend.info();
                let server = json!({
                    "requests": self.answered.load(Ordering::Relaxed),
                    "in_flight": self.in_flight.load(Ordering::Relaxed).saturating_sub(1),
                    "idle_seconds": self.last.lock().unwrap_or_else(|e| e.into_inner()).elapsed().as_secs_f64(),
                    "idle_exit_seconds": self.options.idle_exit.map(|d| d.as_secs_f64()),
                    "pid": std::process::id(),
                    "name": self.server_name(),
                });
                match &mut info {
                    Value::Object(fields) => {
                        fields.insert("server".to_string(), server);
                    }
                    _ => info = json!({"server": server}),
                }
                whole(connection, json(&info))
            }
            "/tensrun/v1/stop" if post && self.options.allow_stop => {
                self.stop.store(true, Ordering::Relaxed);
                whole(connection, json(&json!({"status": "stopping"})))
            }
            "/tensrun/v1/stop" if post => {
                Err(Failure::new(403, kinds::PERMISSION, "this server is not stopped by a request"))
            }
            "/chat/completions" if post => self.chat(request, connection),
            "/completions" if post => self.completion(request, connection),
            "/embeddings" if post => self.embeddings(request, connection),
            "/rerank" | "/reranking" if post => self.rerank(request, connection),
            "/health" | "/models" | "/tensrun/v1/info" | "/tensrun/v1/stop" | "/chat/completions" | "/completions"
            | "/embeddings" | "/rerank" | "/reranking" => Err(Failure::new(
                405,
                kinds::INVALID_REQUEST,
                format!("{} is not {}'s method", request.method, request.path),
            )),
            _ => {
                Err(Failure::new(404, kinds::NOT_FOUND, format!("{} is not an endpoint of this server", request.path)))
            }
        }
    }

    /// Whether `request` carries the API key, where one is set: `Authorization: Bearer <key>`, the scheme's name
    /// in any case (RFC 9110 section 11.1). An empty key matches nothing.
    fn authorized(&self, request: &Request) -> bool {
        let Some(key) = &self.options.api_key else { return true };
        let Some((scheme, sent)) = request.header("authorization").and_then(|value| value.split_once([' ', '\t']))
        else {
            return false;
        };
        !key.is_empty() && scheme.eq_ignore_ascii_case("bearer") && same_key(sent.trim().as_bytes(), key.as_bytes())
    }

    /// Whether a whole answer's generation goes on, at its `pieces`th piece: not once the server is stopping, nor
    /// once the client has left, which is looked at every 16 pieces (a look costs a system call or two).
    fn whole_alive(&self, connection: &Connection, pieces: usize) -> bool {
        !self.stop.load(Ordering::Relaxed) && (!pieces.is_multiple_of(16) || !connection.peer_closed())
    }

    /// The model's name in an answer: the request's, else the backend's first.
    fn model_name(&self, asked: &str) -> String {
        if asked.is_empty() {
            self.backend.models().first().map(|m| m.id.clone()).unwrap_or_default()
        } else {
            asked.to_string()
        }
    }

    fn chat(&self, http: &Request, connection: &mut Connection) -> Result<u16, Failure> {
        let request: ChatRequest = serde_json::from_slice(&http.body)
            .map_err(|e| Failure::invalid(None, format!("the request is not a chat completion request: {e}")))?;
        let (id, created, model) = (new_id("chatcmpl"), now(), self.model_name(&request.model));
        // Until the first piece: whether the answer is still wanted, asked from the backend's own thread.
        let waiting = connection.waiting();
        let wanted = || !self.stop.load(Ordering::Relaxed) && waiting.there();
        if !request.streamed() {
            let mut pieces = 0usize;
            let reply = self.backend.chat_while(&request, &wanted, &mut |_| {
                waiting.over();
                pieces += 1;
                self.whole_alive(connection, pieces)
            })?;
            if reply.finish_reason.is_none() && self.stop.load(Ordering::Relaxed) {
                return Err(Failure::unavailable("the server is stopping"));
            }
            let message = ChatMessage {
                role: "assistant".to_string(),
                content: Some(Content::Text(reply.content)),
                reasoning_content: (!reply.reasoning.is_empty()).then_some(reply.reasoning),
                tool_calls: (!reply.tool_calls.is_empty()).then_some(reply.tool_calls),
                ..ChatMessage::default()
            };
            let mut answer =
                ChatResponse::new(&id, &model, message, reply.finish_reason.unwrap_or(FinishReason::Stop), reply.usage);
            answer.created = created;
            if !reply.timings.is_null() {
                answer.other.insert("timings".to_string(), reply.timings);
            }
            let _ = connection.respond(200, JSON, &serde_json::to_vec(&answer).unwrap_or_default());
            return Ok(200);
        }
        // Streamed: begun at the first piece, so that a request refused before it still gets its error status.
        // With stream_options.include_usage, one more chunk comes before [DONE], whose choices is empty and whose
        // usage holds the totals; every other chunk then has usage null. That is OpenAI's shape (llama.cpp's server
        // leaves the member out of the other chunks).
        let with_usage = request.stream_options.as_ref().and_then(|o| o.include_usage) == Some(true);
        let chunk = |delta: Delta, finish: Option<FinishReason>| {
            let chunk = ChatChunk::new(&id, &model, created, delta, finish);
            sse::event(&if with_usage { chunk.without_usage_yet() } else { chunk }).unwrap_or_default()
        };
        let begin = |connection: &mut Connection| {
            connection
                .begin_stream(sse::CONTENT_TYPE)
                .and_then(|()| connection.send(&chunk(Delta::role("assistant"), None)))
                .is_ok()
        };
        let mut alive = true;
        let reply = self.backend.chat_while(&request, &wanted, &mut |piece| {
            waiting.over();
            if !connection.is_streaming() {
                alive = begin(connection);
            }
            // A streamed tool call: an entry with its index, and its id, type and function name when the call first
            // appears, then pieces of its arguments.
            let delta = match piece {
                Piece::Reasoning(text) => Delta::reasoning(text),
                Piece::Answer(text) => Delta::content(text),
                Piece::ToolCall { index, opening, arguments } => Delta::tool_call(index as u32, opening, arguments),
            };
            alive = alive && connection.send(&chunk(delta, None)).is_ok() && !self.stop.load(Ordering::Relaxed);
            alive
        })?;
        if !connection.is_streaming() {
            // A reply of no text at all.
            alive = begin(connection);
        }
        if alive {
            let _ = connection.send(&chunk(Delta::default(), Some(reply.finish_reason.unwrap_or(FinishReason::Stop))));
            if with_usage {
                let mut last = ChatChunk::usage(&id, &model, created, reply.usage);
                if !reply.timings.is_null() {
                    last.other.insert("timings".to_string(), reply.timings);
                }
                let _ = connection.send(&sse::event(&last).unwrap_or_default());
            }
            let _ = connection.send(sse::DONE);
        }
        let _ = connection.end_stream();
        Ok(200)
    }

    fn rerank(&self, http: &Request, connection: &mut Connection) -> Result<u16, Failure> {
        let request: RerankRequest = serde_json::from_slice(&http.body)
            .map_err(|e| Failure::invalid(None, format!("the request is not a rerank request: {e}")))?;
        let mut answer = self.backend.rerank(&request)?;
        if let RerankAnswer::Jina(jina) = &mut answer {
            jina.model = self.model_name(&request.model);
        }
        let _ = connection.respond(200, JSON, &serde_json::to_vec(&answer).unwrap_or_default());
        Ok(200)
    }

    fn embeddings(&self, http: &Request, connection: &mut Connection) -> Result<u16, Failure> {
        let request: EmbeddingRequest = serde_json::from_slice(&http.body)
            .map_err(|e| Failure::invalid(None, format!("the request is not an embeddings request: {e}")))?;
        let mut answer = self.backend.embed(&request)?;
        // The answer repeats the request's model, else names the server's.
        answer.model = self.model_name(&request.model);
        let _ = connection.respond(200, JSON, &serde_json::to_vec(&answer).unwrap_or_default());
        Ok(200)
    }

    fn completion(&self, http: &Request, connection: &mut Connection) -> Result<u16, Failure> {
        let request: CompletionRequest = serde_json::from_slice(&http.body)
            .map_err(|e| Failure::invalid(None, format!("the request is not a completion request: {e}")))?;
        let (id, created, model) = (new_id("cmpl"), now(), self.model_name(&request.model));
        // Until the first piece: whether the answer is still wanted, asked from the backend's own thread.
        let waiting = connection.waiting();
        let wanted = || !self.stop.load(Ordering::Relaxed) && waiting.there();
        if !request.streamed() {
            let mut pieces = 0usize;
            let done = self.backend.complete_while(&request, &wanted, &mut |_| {
                waiting.over();
                pieces += 1;
                self.whole_alive(connection, pieces)
            })?;
            if done.finish_reason.is_none() && self.stop.load(Ordering::Relaxed) {
                return Err(Failure::unavailable("the server is stopping"));
            }
            let mut answer = CompletionResponse::new(
                &id,
                &model,
                created,
                done.text,
                Some(done.finish_reason.unwrap_or(FinishReason::Stop)),
            );
            answer.usage = Some(done.usage);
            if !done.timings.is_null() {
                answer.other.insert("timings".to_string(), done.timings);
            }
            let _ = connection.respond(200, JSON, &serde_json::to_vec(&answer).unwrap_or_default());
            return Ok(200);
        }
        let event = |text: &str, finish: Option<FinishReason>| {
            sse::event(&CompletionResponse::new(&id, &model, created, text, finish)).unwrap_or_default()
        };
        let mut alive = true;
        let done = self.backend.complete_while(&request, &wanted, &mut |text| {
            waiting.over();
            if !connection.is_streaming() {
                alive = connection.begin_stream(sse::CONTENT_TYPE).is_ok();
            }
            alive = alive && connection.send(&event(text, None)).is_ok() && !self.stop.load(Ordering::Relaxed);
            alive
        })?;
        if !connection.is_streaming() {
            alive = connection.begin_stream(sse::CONTENT_TYPE).is_ok();
        }
        if alive {
            let mut last = CompletionResponse::new(
                &id,
                &model,
                created,
                "",
                Some(done.finish_reason.unwrap_or(FinishReason::Stop)),
            );
            last.usage = Some(done.usage);
            if !done.timings.is_null() {
                last.other.insert("timings".to_string(), done.timings);
            }
            let _ = connection.send(&sse::event(&last).unwrap_or_default());
            let _ = connection.send(sse::DONE);
        }
        let _ = connection.end_stream();
        Ok(200)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A loopback host: localhost, 127.0.0.0/8 or [::1], with a port or none; any other name, address or port is not.
    #[test]
    fn loopback_hosts_and_origins_are_known() {
        for host in ["localhost", "LocalHost:8080", "127.0.0.1", "127.1.2.3:80", "[::1]", "[::1]:8080"] {
            assert!(loopback_host(host), "{host}");
        }
        for host in [
            "",
            "example.com",
            "localhost.example.com",
            "evil.localhost",
            "10.0.0.1",
            "128.0.0.1",
            "::1",
            "[::2]",
            "[::1",
            "localhost:",
            "localhost:80a",
            "127.0.0.1:80:80",
            "0.0.0.0",
        ] {
            assert!(!loopback_host(host), "{host}");
        }
        for origin in ["http://localhost:3000", "https://127.0.0.1", "HTTP://[::1]:8080"] {
            assert!(loopback_origin(origin), "{origin}");
        }
        for origin in ["null", "http://example.com", "file://localhost", "localhost", "http://localhost/path"] {
            assert!(!loopback_origin(origin), "{origin}");
        }
    }

    /// The key is matched as a whole, byte for byte.
    #[test]
    fn a_key_is_the_same_or_not() {
        assert!(same_key(b"secret", b"secret") && same_key(b"", b""));
        assert!(!same_key(b"secreT", b"secret") && !same_key(b"secret ", b"secret") && !same_key(b"", b"secret"));
    }
}
