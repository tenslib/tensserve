//! # A small HTTP/1.1 server side
//!
//! What a model server needs of HTTP and no more: listening on a TCP address or a Unix socket, reading one
//! request (its line, its headers, a body by its `Content-Length`), and answering it: whole, or as a stream sent
//! in chunks and flushed piece by piece, so that each event reaches the client as it is made.
//!
//! ```text
//!   Listener::tcp / ::unix --accept--> Connection --read_head, read_body--> Request
//!                                          |
//!                                          +-- respond(status, type, body)                      a whole answer
//!                                          +-- begin_stream(type), send(piece)..., end_stream   a streamed one
//! ```
//!
//! One request per connection: every answer says `Connection: close`. A model server's requests are long (a
//! generation) and few, so keeping connections open would save nothing that matters. A write that fails means
//! the client has gone: the caller takes it as "stop generating". A write that the client does not take within a
//! minute fails too, so a client that stops reading cannot hold the server.
//!
//! A request is read in two steps, its head and then its body, so that the server can look at the head (the API
//! key, the host it was sent to) before it reads a body a client may not be allowed to send. The whole request,
//! head and body, must arrive within a minute of the connection being accepted.
//!
//! The format is RFC 9112 (HTTP/1.1): the request line and headers (sections 3 and 5), a body's length (6.2),
//! and chunked transfer coding (7.1). `Expect: 100-continue` is answered with `100 Continue` before the body is
//! read (RFC 9110 section 10.1.1). A client speaking HTTP/1.0 gets a streamed answer as plain bytes that end when
//! the connection closes, since it does not read chunks. Not done, and answered with an error where a client asks
//! for it: a request body sent in chunks, other expectations, upgrades.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
// Paths name Unix sockets alone.
#[cfg(unix)]
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The most a request's line and headers may take, in bytes.
const MAX_HEAD: usize = 64 << 10;

/// How long a client may take to send its whole request, head and body, from the moment its connection is accepted.
const REQUEST_TIME: Duration = Duration::from_secs(60);

/// How long a write to a client may wait for the client to take it: a client that stops reading is taken as gone.
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// Where a server listens: a TCP address ([`Listener::tcp`]) or, on Unix, a socket file ([`Listener::unix`]).
#[derive(Debug)]
pub struct Listener(Inner);

#[derive(Debug)]
enum Inner {
    /// A TCP address.
    Tcp(TcpListener),
    /// A Unix socket, at this path.
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixListener, PathBuf),
}

impl Listener {
    /// Listens on the TCP address `address` (`127.0.0.1:8080`; port 0 takes a free one).
    ///
    /// # Errors
    ///
    /// The address cannot be bound.
    pub fn tcp(address: &str) -> std::io::Result<Listener> {
        Ok(Listener(Inner::Tcp(TcpListener::bind(address)?)))
    }

    /// Listens on a Unix socket at `path`, which only this user may connect to (mode 0600). A socket left there
    /// by a server that is gone is replaced; one that a server still answers on is an error, and so is any other
    /// kind of file: nothing but a dead server's socket is ever removed.
    ///
    /// # Errors
    ///
    /// The path is in use by a live server or holds another file, or cannot be bound.
    #[cfg(unix)]
    pub fn unix(path: &Path) -> std::io::Result<Listener> {
        use std::os::unix::fs::{FileTypeExt, PermissionsExt};
        if let Ok(found) = std::fs::symlink_metadata(path) {
            let in_use =
                |what: &str| std::io::Error::new(std::io::ErrorKind::AddrInUse, format!("{}: {what}", path.display()));
            if !found.file_type().is_socket() {
                return Err(in_use("a file that is not a socket is there"));
            }
            if std::os::unix::net::UnixStream::connect(path).is_ok() {
                return Err(in_use("a server is already listening there"));
            }
            std::fs::remove_file(path)?;
        }
        let listener = std::os::unix::net::UnixListener::bind(path)?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        Ok(Listener(Inner::Unix(listener, path.to_path_buf())))
    }

    /// Where it listens, as a client's base address: `http://127.0.0.1:8080` or `unix:/path/to/socket`.
    pub fn address(&self) -> String {
        match &self.0 {
            Inner::Tcp(listener) => match listener.local_addr() {
                Ok(address) => format!("http://{address}"),
                Err(_) => "http://?".to_string(),
            },
            #[cfg(unix)]
            Inner::Unix(_, path) => format!("unix:{}", path.display()),
        }
    }

    /// Whether [`Listener::accept`] returns at once when no client is waiting (`WouldBlock`), for a server that
    /// looks at other things between clients.
    ///
    /// # Errors
    ///
    /// The system's.
    pub(crate) fn set_nonblocking(&self, nonblocking: bool) -> std::io::Result<()> {
        match &self.0 {
            Inner::Tcp(listener) => listener.set_nonblocking(nonblocking),
            #[cfg(unix)]
            Inner::Unix(listener, _) => listener.set_nonblocking(nonblocking),
        }
    }

    /// The next client's connection.
    ///
    /// # Errors
    ///
    /// The system's; `WouldBlock` when none is waiting and the listener does not block.
    pub(crate) fn accept(&self) -> std::io::Result<Connection> {
        match &self.0 {
            Inner::Tcp(listener) => {
                let (stream, _) = listener.accept()?;
                // The listener's non-blocking mode is not the connection's.
                stream.set_nonblocking(false)?;
                gone_is_fine(stream.set_write_timeout(Some(WRITE_TIMEOUT)))?;
                // Each event is sent as it is made, not held for a fuller packet.
                gone_is_fine(stream.set_nodelay(true))?;
                // Whether the listener's own address is a loopback one (not the address this client reached: a server
                // listening on every address is reached through 127.0.0.1 too, and is not checked).
                let loopback = listener.local_addr().is_ok_and(|address| address.ip().to_canonical().is_loopback());
                let mut connection = Connection::new(Box::new(stream));
                connection.loopback = loopback;
                Ok(connection)
            }
            #[cfg(unix)]
            Inner::Unix(listener, _) => {
                let (stream, _) = listener.accept()?;
                stream.set_nonblocking(false)?;
                gone_is_fine(stream.set_write_timeout(Some(WRITE_TIMEOUT)))?;
                Ok(Connection::new(Box::new(stream)))
            }
        }
    }
}

/// A socket option set on a connection whose client has already left: macOS (and the other BSDs) refuse it with
/// EINVAL, where Linux sets it. The connection is given all the same, and is seen to be closed at its first read, as
/// on Linux: an error here would make `accept` fail for a client that merely left at once.
fn gone_is_fine(set: std::io::Result<()>) -> std::io::Result<()> {
    match set {
        Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => Ok(()),
        other => other,
    }
}

#[cfg(unix)]
impl Drop for Listener {
    /// A Unix socket's file is removed with its listener.
    fn drop(&mut self) {
        if let Inner::Unix(_, path) = &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// A client's connection: bytes both ways, and the few socket settings the server changes.
trait Stream: Read + Write + Send {
    /// How long a read may wait; `None` for ever.
    fn limit_reads(&self, timeout: Option<Duration>) -> std::io::Result<()>;
    /// How long a write may wait; `None` for ever.
    fn limit_writes(&self, timeout: Option<Duration>) -> std::io::Result<()>;
    /// Ends this side's writing: the client reads the end of the answer.
    fn close_writes(&self) -> std::io::Result<()>;
    /// Whether the client has closed its side (or the connection failed), looked at without waiting. Bytes the
    /// client sent after its request may be taken and dropped in the looking: one request is read per connection.
    fn peer_closed(&self) -> bool;
    /// Another handle to the same connection, to look at it from another thread; `None` where the system gives none.
    /// The looking changes a setting the two share: nothing may be written meanwhile ([`Waiting`]).
    fn another(&self) -> Option<Box<dyn Stream>>;
}

/// A client that waits for the first piece of its answer, looked at from the thread that watches over the work
/// (`Backend::chat_while`). The look sets the connection to not wait for a moment, which a write in another thread
/// would meet: so the looking ends ([`Waiting::over`]) before the first piece is written.
pub(crate) struct Waiting(std::sync::Mutex<Option<Box<dyn Stream>>>);

impl Waiting {
    /// Whether the client is still there, as far as can be seen: true once the waiting is over.
    pub(crate) fn there(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_none_or(|stream| !stream.peer_closed())
    }

    /// Ends the looking; on return no look is under way.
    pub(crate) fn over(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Whether a look at the connection without waiting says it has ended: no bytes and no error is the end, a look
/// that would wait is a connection still open, and any other error is a connection that failed.
fn ended(looked: std::io::Result<usize>) -> bool {
    match looked {
        Ok(n) => n == 0,
        Err(e) => !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted),
    }
}

impl Stream for TcpStream {
    fn limit_reads(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        self.set_read_timeout(timeout)
    }
    fn limit_writes(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        self.set_write_timeout(timeout)
    }
    fn close_writes(&self) -> std::io::Result<()> {
        self.shutdown(std::net::Shutdown::Write)
    }
    fn peer_closed(&self) -> bool {
        // A peek takes nothing from the connection; blocking mode is put back after it.
        if self.set_nonblocking(true).is_err() {
            return false;
        }
        let closed = ended(self.peek(&mut [0u8; 1]));
        let _ = self.set_nonblocking(false);
        closed
    }
    fn another(&self) -> Option<Box<dyn Stream>> {
        self.try_clone().ok().map(|stream| Box::new(stream) as Box<dyn Stream>)
    }
}

#[cfg(unix)]
impl Stream for std::os::unix::net::UnixStream {
    fn limit_reads(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        self.set_read_timeout(timeout)
    }
    fn limit_writes(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        self.set_write_timeout(timeout)
    }
    fn close_writes(&self) -> std::io::Result<()> {
        self.shutdown(std::net::Shutdown::Write)
    }
    fn peer_closed(&self) -> bool {
        // A Unix socket has no stable peek: a read without waiting, whose bytes (sent after the request) are dropped.
        if self.set_nonblocking(true).is_err() {
            return false;
        }
        let closed = ended((&mut &*self).read(&mut [0u8; 64]));
        let _ = self.set_nonblocking(false);
        closed
    }
    fn another(&self) -> Option<Box<dyn Stream>> {
        self.try_clone().ok().map(|stream| Box::new(stream) as Box<dyn Stream>)
    }
}

/// A connection whose reads must end by a deadline: each read waits only for the time left.
struct Timed {
    stream: Box<dyn Stream>,
    /// When the request must have arrived; `None` once it has.
    deadline: Option<Instant>,
}

impl Read for Timed {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if let Some(deadline) = self.deadline {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(std::io::ErrorKind::TimedOut.into());
            }
            self.stream.limit_reads(Some(left))?;
        }
        self.stream.read(buf)
    }
}

impl Write for Timed {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.stream.write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.stream.flush()
    }
}

/// One client's connection, for one request and its answer.
pub struct Connection {
    stream: BufReader<Timed>,
    /// Whether a streamed answer has been begun and not ended.
    streaming: bool,
    /// Whether any of an answer has been written.
    answered: bool,
    /// Whether the client spoke HTTP/1.0: a streamed answer then goes without chunks.
    http10: bool,
    /// The `Server` header's value, sent with every answer when set ([`crate::Options::server`]).
    pub(crate) server: Option<String>,
    /// Whether the connection came to a listener on a TCP address of this machine's own (loopback) network.
    pub(crate) loopback: bool,
}

impl std::fmt::Debug for Connection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Connection").field("streaming", &self.streaming).finish_non_exhaustive()
    }
}

/// A request as read.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Request {
    /// `GET`, `POST`, ...
    pub method: String,
    /// The path, without its query: `/v1/chat/completions`.
    pub path: String,
    /// The query after `?`, or empty.
    pub query: String,
    /// The headers, their names in lower case, in the order sent.
    pub headers: Vec<(String, String)>,
    /// The body.
    pub body: Vec<u8>,
}

impl Request {
    /// The value of the header `name` (in lower case), if it was sent.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, value)| value.as_str())
    }

    /// The body's length as `Content-Length` gives it: 0 without the header. Every value given (in several headers,
    /// or as a list in one) must be the same number, written in digits alone.
    fn content_length(&self) -> Result<usize, Refused> {
        let mut length = None;
        for value in self.headers.iter().filter(|(n, _)| n == "content-length").flat_map(|(_, v)| v.split(',')) {
            let value = value.trim();
            let number = (!value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()))
                .then(|| value.parse::<usize>().ok())
                .flatten()
                .ok_or_else(|| Refused::Bad(400, "Content-Length is not a number".to_string()))?;
            if length.is_some_and(|known| known != number) {
                return Err(Refused::Bad(400, "Content-Length is given twice, with different values".to_string()));
            }
            length = Some(number);
        }
        Ok(length.unwrap_or(0))
    }
}

/// Why a request could not be read: what to answer, where an answer is possible.
#[derive(Debug)]
pub enum Refused {
    /// The client sent nothing, or left: there is no one to answer.
    Gone,
    /// The request is not one this server reads: the status and what to say.
    Bad(u16, String),
}

/// A failed read as a refusal: the request that did not arrive in time is answered (408), a client that left is not.
fn read_failed(error: &std::io::Error) -> Refused {
    match error.kind() {
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => {
            Refused::Bad(408, "the request did not arrive in time".to_string())
        }
        _ => Refused::Gone,
    }
}

impl Connection {
    fn new(stream: Box<dyn Stream>) -> Self {
        let timed = Timed { stream, deadline: Some(Instant::now() + REQUEST_TIME) };
        Connection {
            stream: BufReader::new(timed),
            streaming: false,
            answered: false,
            http10: false,
            server: None,
            loopback: false,
        }
    }

    /// Reads the client's request, its body of at most `max_body` bytes.
    ///
    /// # Errors
    ///
    /// [`Refused`]: the client left, or sent something else than a request this server reads, or did not send it
    /// within a minute.
    #[cfg(test)]
    pub(crate) fn read_request(&mut self, max_body: usize) -> Result<Request, Refused> {
        let mut request = self.read_head()?;
        self.read_body(&mut request, max_body)?;
        Ok(request)
    }

    /// Reads the request's line and headers, and checks what they say of the body: its length, how it is sent,
    /// what the client expects before sending it. The body is left to [`Connection::read_body`].
    pub(crate) fn read_head(&mut self) -> Result<Request, Refused> {
        let bad = |status: u16, what: &str| Refused::Bad(status, what.to_string());
        let mut head = 0usize;
        let mut line = String::new();
        let mut next_line = |stream: &mut BufReader<Timed>, line: &mut String| -> Result<(), Refused> {
            line.clear();
            match stream.take((MAX_HEAD - head) as u64 + 1).read_line(line) {
                Ok(0) => Err(Refused::Gone),
                Err(e) => Err(read_failed(&e)),
                Ok(n) => {
                    head += n;
                    if head > MAX_HEAD { Err(bad(431, "the request's headers are too large")) } else { Ok(()) }
                }
            }
        };
        next_line(&mut self.stream, &mut line)?;
        // "POST /v1/chat/completions?x=1 HTTP/1.1"
        let mut parts = line.split_whitespace();
        let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next()) else {
            return Err(bad(400, "not an HTTP request"));
        };
        if !version.starts_with("HTTP/1.") {
            return Err(bad(505, "only HTTP/1.1 is spoken here"));
        }
        self.http10 = version == "HTTP/1.0";
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut request = Request {
            method: method.to_string(),
            path: path.to_string(),
            query: query.to_string(),
            ..Request::default()
        };
        loop {
            next_line(&mut self.stream, &mut line)?;
            let header = line.trim_end_matches(['\r', '\n']);
            if header.is_empty() {
                break;
            }
            let Some((name, value)) = header.split_once(':') else { return Err(bad(400, "a header without a colon")) };
            request.headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
        if request.header("transfer-encoding").is_some() {
            return Err(bad(501, "a request body sent in chunks is not read: send it with a Content-Length"));
        }
        if request.header("expect").is_some_and(|expect| !expect.eq_ignore_ascii_case("100-continue")) {
            return Err(bad(417, "the only expectation met is 100-continue"));
        }
        request.content_length()?;
        Ok(request)
    }

    /// Reads the body of `request` (whose head [`Connection::read_head`] read), of at most `max_body` bytes. A
    /// client that asked for it (`Expect: 100-continue`) is told to send it first. The body is kept as it arrives,
    /// not made room for at its declared length.
    pub(crate) fn read_body(&mut self, request: &mut Request, max_body: usize) -> Result<(), Refused> {
        let length = request.content_length()?;
        if length > max_body {
            return Err(Refused::Bad(
                413,
                format!("the request's body is {length} bytes; at most {max_body} are read"),
            ));
        }
        // An HTTP/1.0 client expects nothing (RFC 9110 section 10.1.1).
        if length > 0 && !self.http10 && request.header("expect").is_some() {
            let stream = self.stream.get_mut();
            stream
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
                .and_then(|()| stream.flush())
                .map_err(|_| Refused::Gone)?;
        }
        let mut body = Vec::with_capacity(length.min(64 << 10));
        let read = (&mut self.stream).take(length as u64).read_to_end(&mut body);
        read.map_err(|e| read_failed(&e))?;
        if body.len() < length {
            return Err(Refused::Gone);
        }
        request.body = body;
        // The request has arrived: what is read later (a look at whether the client left) has no deadline.
        self.stream.get_mut().deadline = None;
        let _ = self.stream.get_ref().stream.limit_reads(None);
        Ok(())
    }

    /// Whether the client has closed its side of the connection, looked at without waiting: for an answer still
    /// being made, which can then stop. One request is read per connection, so bytes the client sent after its
    /// request may be dropped in the looking.
    pub(crate) fn peer_closed(&self) -> bool {
        self.stream.get_ref().stream.peer_closed()
    }

    /// The client as one that waits for its answer's first piece.
    pub(crate) fn waiting(&self) -> Waiting {
        Waiting(std::sync::Mutex::new(self.stream.get_ref().stream.another()))
    }

    /// Whether any of an answer has been written: when not, an error can still be answered with its status.
    pub(crate) fn answered(&self) -> bool {
        self.answered
    }

    /// Answers with `status` and `body` without waiting on the client long, then closes: for a connection the
    /// server will not take now. What the client sent meanwhile is read and dropped for a moment, so that its
    /// system does not reset the connection before the client reads the answer.
    pub(crate) fn turn_away(&mut self, status: u16, content_type: &str, body: &[u8]) {
        let stream = self.stream.get_ref();
        let _ = stream.stream.limit_writes(Some(Duration::from_secs(1)));
        if self.respond(status, content_type, body).is_ok() {
            self.let_go(Duration::from_millis(200), MAX_HEAD as u64);
        }
    }

    /// Ends an answer given before the whole request was read (a refusal): the client is told that the answer is over,
    /// and what it still sends is read and dropped, for as long as `within` and up to `most` bytes. A connection closed
    /// with bytes unread is reset by the system, and a client that is still sending then sees a broken connection in
    /// place of the answer (on Windows even one that has sent everything).
    pub(crate) fn let_go(&mut self, within: Duration, most: u64) {
        if self.stream.get_ref().stream.close_writes().is_ok() {
            self.stream.get_mut().deadline = Some(Instant::now() + within);
            let _ = std::io::copy(&mut (&mut self.stream).take(most), &mut std::io::sink());
        }
    }

    /// The `Server` header line (RFC 9110 section 10.2.4), or nothing.
    fn server_line(&self) -> String {
        self.server.as_ref().map_or(String::new(), |name| format!("Server: {name}\r\n"))
    }

    /// Answers with `status`, and `body` of `content_type`.
    ///
    /// # Errors
    ///
    /// The client has gone.
    pub fn respond(&mut self, status: u16, content_type: &str, body: &[u8]) -> std::io::Result<()> {
        self.respond_with(status, content_type, "", body)
    }

    /// Answers as [`Connection::respond`] does, with `headers` (whole header lines, each ending in CR LF) besides.
    pub(crate) fn respond_with(
        &mut self,
        status: u16,
        content_type: &str,
        headers: &str,
        body: &[u8],
    ) -> std::io::Result<()> {
        let head = format!(
            "HTTP/1.1 {status} {}\r\n{}{headers}Content-Type: {content_type}\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            reason(status),
            self.server_line(),
            body.len()
        );
        self.answered = true;
        let stream = self.stream.get_mut();
        stream.write_all(head.as_bytes())?;
        stream.write_all(body)?;
        stream.flush()
    }

    /// Begins a streamed answer of `content_type` (status 200): [`Connection::send`] sends each piece, and
    /// [`Connection::end_stream`] ends it. The pieces go in chunks; to a client speaking HTTP/1.0, as they are,
    /// the answer ending when the connection closes.
    ///
    /// # Errors
    ///
    /// The client has gone.
    pub fn begin_stream(&mut self, content_type: &str) -> std::io::Result<()> {
        let chunked = if self.http10 { "" } else { "Transfer-Encoding: chunked\r\n" };
        let head = format!(
            "HTTP/1.1 200 OK\r\n{}Content-Type: {content_type}\r\nCache-Control: no-cache\r\n{chunked}\
             Connection: close\r\n\r\n",
            self.server_line()
        );
        self.streaming = true;
        self.answered = true;
        let stream = self.stream.get_mut();
        stream.write_all(head.as_bytes())?;
        stream.flush()
    }

    /// Sends `piece` of a streamed answer now, as one chunk.
    ///
    /// # Errors
    ///
    /// The client has gone: stop making the answer.
    pub fn send(&mut self, piece: &str) -> std::io::Result<()> {
        if piece.is_empty() {
            // A chunk of no bytes would end the stream.
            return Ok(());
        }
        let http10 = self.http10;
        let stream = self.stream.get_mut();
        if http10 {
            stream.write_all(piece.as_bytes())?;
        } else {
            write!(stream, "{:x}\r\n", piece.len())?;
            stream.write_all(piece.as_bytes())?;
            stream.write_all(b"\r\n")?;
        }
        stream.flush()
    }

    /// Ends a streamed answer.
    ///
    /// # Errors
    ///
    /// The client has gone.
    pub fn end_stream(&mut self) -> std::io::Result<()> {
        self.streaming = false;
        let http10 = self.http10;
        let stream = self.stream.get_mut();
        if !http10 {
            stream.write_all(b"0\r\n\r\n")?;
        }
        stream.flush()
    }

    /// Whether a streamed answer has been begun and not ended: an error can then only be sent inside it.
    pub fn is_streaming(&self) -> bool {
        self.streaming
    }
}

/// The reason phrase of a status (RFC 9110 section 15).
fn reason(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        417 => "Expectation Failed",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A connection to a listener of this machine, as the server's side and the client's.
    fn pair() -> (Connection, TcpStream) {
        let listener = Listener::tcp("127.0.0.1:0").unwrap();
        // Its address as it reports it ("http://127.0.0.1:<port>"), the same code on every system (a look inside at
        // the kind of listener is a different lint's complaint on Windows, where TCP is the only kind, and on Unix).
        let address = listener.address();
        let client = TcpStream::connect(address.trim_start_matches("http://")).unwrap();
        (listener.accept().unwrap(), client)
    }

    /// A request is read with its query, headers and body; its answer, whole and streamed, is what a client reads.
    #[test]
    fn a_request_is_read_and_answered() {
        let (mut server, mut client) = pair();
        client.write_all(b"POST /v1/chat/completions?a=1 HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nAuthorization:  Bearer k \r\nContent-Length: 7\r\n\r\n{\"a\":1}").unwrap();
        let request = server.read_request(1 << 20).unwrap();
        assert_eq!(
            (request.method.as_str(), request.path.as_str(), request.query.as_str()),
            ("POST", "/v1/chat/completions", "a=1")
        );
        assert_eq!((request.header("authorization"), request.header("missing")), (Some("Bearer k"), None));
        assert_eq!(request.body, b"{\"a\":1}");
        server.respond(404, "application/json", b"{}").unwrap();
        drop(server);
        let mut answer = String::new();
        client.read_to_string(&mut answer).unwrap();
        assert_eq!(
            answer,
            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
        );

        let (mut server, mut client) = pair();
        client.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
        assert_eq!(server.read_request(0).unwrap().path, "/health");
        server.begin_stream("text/event-stream").unwrap();
        assert!(server.is_streaming());
        server.send("data: one\n\n").unwrap();
        server.send("").unwrap();
        server.send("data: [DONE]\n\n").unwrap();
        server.end_stream().unwrap();
        drop(server);
        let mut answer = String::new();
        client.read_to_string(&mut answer).unwrap();
        let body = answer.split_once("\r\n\r\n").unwrap().1;
        assert_eq!(body, "b\r\ndata: one\n\n\r\ne\r\ndata: [DONE]\n\n\r\n0\r\n\r\n");
        assert!(answer.contains("Transfer-Encoding: chunked\r\n"));
    }

    /// What is not a request this server reads is refused with a status; a client that leaves is gone.
    #[test]
    fn other_requests_are_refused() {
        let refused = |sent: &[u8], max_body: usize| {
            let (mut server, mut client) = pair();
            client.write_all(sent).unwrap();
            client.shutdown(std::net::Shutdown::Write).unwrap();
            server.read_request(max_body)
        };
        assert!(matches!(refused(b"", 10), Err(Refused::Gone)));
        assert!(matches!(refused(b"hello\r\n\r\n", 10), Err(Refused::Bad(400, _))));
        assert!(matches!(refused(b"GET / HTTP/2\r\n\r\n", 10), Err(Refused::Bad(505, _))));
        assert!(matches!(
            refused(b"POST / HTTP/1.1\r\nContent-Length: 11\r\n\r\nhello world", 10),
            Err(Refused::Bad(413, _))
        ));
        assert!(matches!(refused(b"POST / HTTP/1.1\r\nContent-Length: 11\r\n\r\nhello", 100), Err(Refused::Gone)));
        assert!(matches!(
            refused(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", 10),
            Err(Refused::Bad(501, _))
        ));
        let long = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_HEAD));
        assert!(matches!(refused(long.as_bytes(), 10), Err(Refused::Bad(431, _))));
    }

    /// Content-Length must be digits alone, and the same wherever it is given; an expectation but 100-continue is
    /// refused.
    #[test]
    fn a_bodys_length_is_one_number() {
        let head = |sent: &str| {
            let (mut server, mut client) = pair();
            client.write_all(sent.as_bytes()).unwrap();
            server.read_head().map(|request| request.content_length().unwrap())
        };
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n").unwrap(), 5);
        assert_eq!(head("POST / HTTP/1.1\r\nContent-Length: 5, 5\r\n\r\n").unwrap(), 5);
        assert_eq!(head("POST / HTTP/1.1\r\n\r\n").unwrap(), 0);
        for sent in [
            "POST / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n",
            "POST / HTTP/1.1\r\nContent-Length: +5\r\n\r\n",
            "POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
            "POST / HTTP/1.1\r\nContent-Length: \r\n\r\n",
            "POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n",
        ] {
            assert!(matches!(head(sent), Err(Refused::Bad(400, _))), "{sent:?}");
        }
        assert!(matches!(head("POST / HTTP/1.1\r\nExpect: something\r\n\r\n"), Err(Refused::Bad(417, _))));
        assert_eq!(
            (reason(403), reason(408), reason(429), reason(503)),
            ("Forbidden", "Request Timeout", "Too Many Requests", "Service Unavailable")
        );
    }

    /// A client that expects 100-continue is told to send its body, and then sends it.
    #[test]
    fn a_client_waiting_to_send_its_body_is_told_to() {
        let (mut server, mut client) = pair();
        let reading = std::thread::spawn(move || server.read_request(100).map(|request| request.body));
        client.write_all(b"POST / HTTP/1.1\r\nExpect: 100-Continue\r\nContent-Length: 5\r\n\r\n").unwrap();
        let mut continued = [0u8; 25];
        client.read_exact(&mut continued).unwrap();
        assert_eq!(&continued, b"HTTP/1.1 100 Continue\r\n\r\n");
        client.write_all(b"hello").unwrap();
        assert_eq!(reading.join().unwrap().unwrap(), b"hello");
    }

    /// A request that has not arrived by its deadline is answered 408, however its bytes trickle in.
    #[test]
    fn a_slow_request_runs_out_of_time() {
        let (mut server, mut client) = pair();
        server.stream.get_mut().deadline = Some(Instant::now() + Duration::from_millis(300));
        let reading = std::thread::spawn(move || server.read_request(100));
        client.write_all(b"POST / HTTP/1.1\r\n").unwrap();
        for _ in 0..10 {
            std::thread::sleep(Duration::from_millis(50));
            let _ = client.write_all(b"X: y\r\n");
        }
        assert!(matches!(reading.join().unwrap(), Err(Refused::Bad(408, _))));
    }

    /// A client speaking HTTP/1.0 gets a streamed answer as plain bytes, without chunks.
    #[test]
    fn an_http10_client_gets_a_stream_without_chunks() {
        let (mut server, mut client) = pair();
        client.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
        server.read_request(0).unwrap();
        server.begin_stream("text/event-stream").unwrap();
        server.send("data: one\n\n").unwrap();
        server.send("data: two\n\n").unwrap();
        server.end_stream().unwrap();
        drop(server);
        let mut answer = String::new();
        client.read_to_string(&mut answer).unwrap();
        let (head, body) = answer.split_once("\r\n\r\n").unwrap();
        assert!(!head.contains("Transfer-Encoding"), "{head}");
        assert_eq!(body, "data: one\n\ndata: two\n\n");
    }

    /// A client that closes its side is seen to have left, looked at without waiting; one still there is not.
    #[test]
    fn a_client_that_leaves_is_seen() {
        let (mut server, mut client) = pair();
        client.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
        server.read_request(0).unwrap();
        assert!(server.loopback && !server.peer_closed());
        drop(client);
        std::thread::sleep(Duration::from_millis(50));
        assert!(server.peer_closed());
    }

    /// A Unix socket is for its user alone, replaces a dead server's file, and is removed with its listener.
    #[cfg(unix)]
    #[test]
    fn a_unix_socket_is_private_and_cleaned_up() {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!("tensserve-http-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        // An ordinary file is never removed.
        std::fs::write(&path, b"someone's file").unwrap();
        assert_eq!(Listener::unix(&path).unwrap_err().kind(), std::io::ErrorKind::AddrInUse);
        assert_eq!(std::fs::read(&path).unwrap(), b"someone's file");
        std::fs::remove_file(&path).unwrap();
        // A socket whose server is gone (std leaves the file when a listener is dropped) is replaced.
        drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
        assert!(path.exists());
        let listener = Listener::unix(&path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(listener.address(), format!("unix:{}", path.display()));
        assert_eq!(Listener::unix(&path).unwrap_err().kind(), std::io::ErrorKind::AddrInUse);
        // A client that leaves is seen to have left over a Unix socket too: the look above at whether a server is
        // there was a client that connected and left at once.
        assert!(listener.accept().unwrap().peer_closed());
        let client = std::os::unix::net::UnixStream::connect(&path).unwrap();
        let server = listener.accept().unwrap();
        assert!(!server.peer_closed() && !server.loopback);
        drop(client);
        std::thread::sleep(Duration::from_millis(50));
        assert!(server.peer_closed());
        drop(listener);
        assert!(!path.exists());
    }
}
