//! The server end to end, with a stand-in for the model: a client (tensapi's) talks to a server on a TCP port
//! and on a Unix socket of this machine, whole answers and streamed ones, errors, the API key, the check of a
//! request's host and origin, a client that leaves, a backend that panics, too many connections, and the two ways
//! a server stops.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tensapi::chat::{ChatChunk, ChatMessage, ChatRequest, ToolCall};
use tensapi::client::Client;
use tensapi::common::{FinishReason, Usage};
use tensapi::completion::CompletionRequest;
use tensapi::embeddings::{EmbeddingInput, EmbeddingRequest, EmbeddingResponse};
use tensapi::models::Model;
use tensapi::rerank::{RerankAnswer, RerankRequest};
use tensapi::{Error, Result};
use tensserve::backend::{Backend, Completed, Failure, Piece, Reply};
use tensserve::{Listener, Options, Server, Stopped};

/// A stand-in for a model: thinks "Hm.", then answers with the last message's words one at a time; refuses a
/// request whose last message is "refuse", fails part-way on "break", and panics on "panic".
#[derive(Default)]
struct Echo {
    /// How many pieces were given to clients, and whether a client left.
    pieces: AtomicUsize,
    left: AtomicBool,
    /// The last request seen.
    seen: Mutex<Option<ChatRequest>>,
}

impl Backend for Echo {
    fn models(&self) -> Vec<Model> {
        vec![Model::new("echo", "test")]
    }

    fn chat(&self, request: &ChatRequest, event: &mut dyn FnMut(Piece) -> bool) -> std::result::Result<Reply, Failure> {
        *self.seen.lock().unwrap() = Some(request.clone());
        let last = request.messages.last().map(ChatMessage::text).unwrap_or_default();
        if last == "refuse" {
            return Err(Failure::unsupported("messages", "this request is refused"));
        }
        if last == "panic" {
            panic!("the stand-in panics, as asked");
        }
        let mut reply = Reply::default();
        reply.reasoning = "Hm.".into();
        reply.usage = Usage::new(7, 3, 0);
        reply.timings = json!({"predicted_n": 2});
        let mut alive = event(Piece::Reasoning("Hm."));
        if last == "call" {
            // A tool call, in three pieces: its opening, then its arguments in two.
            alive = alive && event(Piece::ToolCall { index: 0, opening: Some(("id1", "lookup")), arguments: "" });
            for arguments in ["{\"q\":", " 1}"] {
                alive = alive && event(Piece::ToolCall { index: 0, opening: None, arguments });
            }
            reply.tool_calls.push(ToolCall::new("id1", "lookup", "{\"q\": 1}"));
            reply.finish_reason = Some(FinishReason::ToolCalls);
            return Ok(reply);
        }
        for word in last.split_inclusive(' ') {
            if !alive {
                self.left.store(true, Ordering::Relaxed);
                return Ok(reply);
            }
            if word.trim() == "break" {
                return Err(Failure::server("the model broke"));
            }
            if word.trim() == "slowly" {
                std::thread::sleep(Duration::from_millis(30));
            }
            reply.content.push_str(word);
            reply.usage.completion_tokens += 1;
            self.pieces.fetch_add(1, Ordering::Relaxed);
            alive = event(Piece::Answer(word));
        }
        reply.finish_reason = Some(FinishReason::Stop);
        Ok(reply)
    }

    fn complete(
        &self,
        request: &CompletionRequest,
        event: &mut dyn FnMut(&str) -> bool,
    ) -> std::result::Result<Completed, Failure> {
        let tensapi::completion::Prompt::Text(prompt) = &request.prompt else {
            return Err(Failure::unsupported("prompt", "text only"));
        };
        let text = format!("{prompt}!");
        event(&text);
        let mut completed = Completed::default();
        completed.text = text;
        completed.finish_reason = Some(FinishReason::Length);
        completed.usage = Usage::new(1, 0, 1);
        completed.timings = Value::Null;
        Ok(completed)
    }

    fn embed(&self, request: &EmbeddingRequest) -> std::result::Result<EmbeddingResponse, Failure> {
        // One vector for each text: its length and its first byte.
        let texts = match &request.input {
            EmbeddingInput::Text(text) => vec![text.clone()],
            EmbeddingInput::Texts(texts) => texts.clone(),
            _ => return Err(Failure::unsupported("input", "texts only")),
        };
        let tokens = texts.iter().map(|t| t.len() as u64).sum();
        let vectors =
            texts.iter().map(|t| vec![t.len() as f32, f32::from(t.as_bytes().first().copied().unwrap_or(0))]).collect();
        Ok(EmbeddingResponse::new(request, vectors, tokens))
    }

    fn rerank(&self, request: &RerankRequest) -> std::result::Result<RerankAnswer, Failure> {
        // A document scores its length.
        let documents = request.document_texts().ok_or_else(|| Failure::unsupported("documents", "texts only"))?;
        let scores: Vec<f32> = documents.iter().map(|d| d.len() as f32).collect();
        Ok(RerankAnswer::new(request, &scores, 7))
    }

    fn info(&self) -> Value {
        json!({"model": "echo"})
    }
}

/// A server over `backend` on a free TCP port of this machine; its base address, its stop flag, and its thread.
fn serve(backend: Arc<Echo>, options: Options) -> (String, Arc<AtomicBool>, std::thread::JoinHandle<Stopped>) {
    let listener = Listener::tcp("127.0.0.1:0").unwrap();
    let base = listener.address();
    let server = Server::new(backend, options);
    let stop = server.stopper();
    (base, stop, std::thread::spawn(move || server.serve(listener).unwrap()))
}

/// What a server at `base` answers to `request`, sent as it is over TCP: the whole answer, head and body.
fn exchange(base: &str, request: &str) -> String {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(base.trim_start_matches("http://")).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    answer
}

/// A chat request of `text`, whole, as HTTP with `headers` (lines ending in CR LF).
fn chat_http(text: &str, headers: &str) -> String {
    let body = json!({"messages": [{"role": "user", "content": text}]}).to_string();
    format!("POST /v1/chat/completions HTTP/1.1\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len())
}

fn ask(text: &str) -> ChatRequest {
    ChatRequest::new("", vec![ChatMessage::system("Be brief."), ChatMessage::user(text)])
}

#[test]
fn a_client_gets_whole_and_streamed_answers() {
    let backend = Arc::new(Echo::default());
    let (base, stop, thread) = serve(Arc::clone(&backend), Options::default());
    let client = Client::new(&format!("{base}/v1"));

    assert_eq!(client.models().unwrap().data[0].id, "echo");
    assert_eq!(client.get::<Value>("/health").unwrap(), json!({"status": "ok"}));
    // The paths without /v1, and the server's own endpoint.
    assert_eq!(Client::new(&base).models().unwrap().data[0].id, "echo");
    assert_eq!(Client::new(&base).get::<Value>("/tensrun/v1/info").unwrap()["model"], "echo");

    // A whole answer: the reasoning apart, the model named after the backend's when the request names none.
    let mut request = ask("to be or not");
    request.sampling.temperature = Some(0.5);
    request.max_tokens = Some(9);
    let answer = client.chat(&request).unwrap();
    assert_eq!(
        (answer.text().as_str(), answer.model.as_str(), answer.object.as_str()),
        ("to be or not", "echo", "chat.completion")
    );
    assert_eq!(answer.choices[0].message.reasoning_content.as_deref(), Some("Hm."));
    assert_eq!(answer.choices[0].finish_reason, Some(FinishReason::Stop));
    let usage = answer.usage.unwrap();
    assert_eq!(
        (usage.prompt_tokens, usage.completion_tokens, usage.prompt_tokens_details.unwrap().cached_tokens),
        (7, 4, 3)
    );
    assert_eq!(answer.other["timings"]["predicted_n"], 2);
    let seen = backend.seen.lock().unwrap().clone().unwrap();
    assert_eq!((seen.sampling.temperature, seen.limit(), seen.messages.len()), (Some(0.5), Some(9), 2));

    // Streamed: the role, the reasoning, the answer's pieces, the end with its reason, the usage, [DONE].
    let chunks: Vec<ChatChunk> = client.chat_stream(&ask("to be or not")).unwrap().collect::<Result<_>>().unwrap();
    assert_eq!(chunks[0].choices[0].delta.role.as_deref(), Some("assistant"));
    assert_eq!(chunks.iter().map(ChatChunk::reasoning).collect::<String>(), "Hm.");
    assert_eq!(chunks.iter().map(ChatChunk::text).collect::<String>(), "to be or not");
    let end = &chunks[chunks.len() - 2];
    assert_eq!((end.finish_reason(), end.text()), (Some(FinishReason::Stop), ""));
    let last = chunks.last().unwrap();
    assert!(last.choices.is_empty() && last.counts().unwrap().completion_tokens == 4);
    // The usage was asked for (the client asks): every chunk before the last says null, as OpenAI's API has it.
    assert!(chunks[..chunks.len() - 1].iter().all(|c| c.usage == Some(None)), "{chunks:?}");
    // Not asked for: no usage member at all, and no chunk of counts.
    let mut plain = ask("to be");
    plain.stream = Some(true);
    let quiet: Vec<ChatChunk> =
        client.post_stream("/chat/completions", &plain).unwrap().collect::<Result<_>>().unwrap();
    assert!(quiet.iter().all(|c| c.usage.is_none() && !c.choices.is_empty()), "{quiet:?}");
    assert!(chunks.iter().all(|c| c.id == chunks[0].id && c.id.starts_with("chatcmpl-") && c.model == "echo"));

    // A tool call: whole in the message, and streamed as its opening (index, id, type, name) and then pieces of
    // its arguments, both ending with the reason tool_calls.
    let called = client.chat(&ask("call")).unwrap();
    let message = &called.choices[0].message;
    assert_eq!(message.tool_calls.as_deref(), Some(&[ToolCall::new("id1", "lookup", "{\"q\": 1}")][..]));
    assert_eq!((message.text().as_str(), called.choices[0].finish_reason), ("", Some(FinishReason::ToolCalls)));
    let chunks: Vec<ChatChunk> = client.chat_stream(&ask("call")).unwrap().collect::<Result<_>>().unwrap();
    let pieces: Vec<_> = chunks.iter().flat_map(|c| &c.choices).filter_map(|c| c.delta.tool_calls.as_ref()).collect();
    let first = serde_json::to_value(pieces[0]).unwrap();
    assert_eq!(
        first,
        json!([{"index": 0, "id": "id1", "type": "function", "function": {"name": "lookup", "arguments": ""}}])
    );
    assert_eq!(serde_json::to_value(pieces[1]).unwrap(), json!([{"index": 0, "function": {"arguments": "{\"q\":"}}]));
    let arguments: String = pieces.iter().filter_map(|p| p[0].function.as_ref()?.arguments.clone()).collect();
    assert_eq!((pieces.len(), arguments.as_str()), (3, "{\"q\": 1}"));
    assert_eq!(chunks[chunks.len() - 2].finish_reason(), Some(FinishReason::ToolCalls));

    // A plain completion, whole and streamed.
    let done = client.complete(&CompletionRequest::new("m", "Once")).unwrap();
    assert_eq!(
        (done.text(), done.choices[0].finish_reason, done.model.as_str()),
        ("Once!", Some(FinishReason::Length), "m")
    );
    let events: Vec<_> =
        client.complete_stream(&CompletionRequest::new("m", "Once")).unwrap().collect::<Result<_>>().unwrap();
    assert_eq!(events.iter().map(|e| e.text()).collect::<String>(), "Once!");
    assert_eq!(events.last().unwrap().choices[0].finish_reason, Some(FinishReason::Length));

    stop.store(true, Ordering::Relaxed);
    assert_eq!(thread.join().unwrap(), Stopped::Asked);
}

#[test]
fn errors_come_with_their_status_or_inside_the_stream() {
    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default());
    let client = Client::new(&format!("{base}/v1"));
    let status = |result: Error| match result {
        Error::Api { status, error } => (status, error.kind.clone(), error.message.clone()),
        other => panic!("{other:?}"),
    };

    // Refused before anything was generated: the status, streamed or not.
    let (code, kind, message) = status(client.chat(&ask("refuse")).unwrap_err());
    assert_eq!((code, kind.as_str(), message.as_str()), (400, "invalid_request_error", "this request is refused"));
    // An error in OpenAI's shape: param and code are there, null when there is none.
    let raw = client.post::<Value>("/chat/completions", &ask("refuse"));
    let Err(Error::Api { error, .. }) = raw else { panic!("an error") };
    assert_eq!((error.param.as_deref(), &error.code), (Some("messages"), &None));
    assert_eq!(status(client.chat_stream(&ask("refuse")).unwrap_err()).0, 400);
    // Failed part-way: whole, the status; streamed, the pieces so far and then the error.
    assert_eq!(status(client.chat(&ask("it will break now")).unwrap_err()).0, 500);
    let items: Vec<Result<ChatChunk>> = client.chat_stream(&ask("it will break now")).unwrap().collect();
    let text: String = items.iter().filter_map(|i| i.as_ref().ok()).map(ChatChunk::text).collect();
    assert_eq!(text, "it will ");
    assert!(matches!(items.last().unwrap(), Err(Error::Stream { error }) if error.message == "the model broke"));

    // What is not a request, an endpoint, or its method.
    assert_eq!(status(client.post::<Value>("/chat/completions", &json!({"messages": "none"})).unwrap_err()).0, 400);
    assert_eq!(status(client.get::<Value>("/nothing").unwrap_err()).0, 404);
    assert_eq!(status(client.get::<Value>("/chat/completions").unwrap_err()).0, 405);

    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

/// A whole answer names its character set: some clients (PowerShell 5's, on Windows) read one that does not as
/// another than UTF-8.
#[test]
fn a_whole_answer_says_it_is_utf8() {
    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default());
    let answer = exchange(&base, &chat_http("caf\u{e9}", ""));
    assert!(answer.contains("\r\nContent-Type: application/json; charset=utf-8\r\n"), "{answer}");
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

#[test]
fn a_key_is_asked_for_when_set() {
    let options = Options::default().with_api_key("secret");
    let (base, stop, thread) = serve(Arc::new(Echo::default()), options);
    let base = format!("{base}/v1");
    assert!(matches!(Client::new(&base).models(), Err(Error::Api { status: 401, .. })));
    assert!(matches!(Client::new(&base).api_key("wrong").chat(&ask("hi")), Err(Error::Api { status: 401, .. })));
    assert_eq!(Client::new(&base).api_key("secret").chat(&ask("hi")).unwrap().text(), "hi");
    // The health check needs none.
    assert_eq!(Client::new(&base).get::<Value>("/health").unwrap()["status"], "ok");
    // The scheme's name in any case; a refusal says how to authenticate.
    let root = base.trim_end_matches("/v1");
    let lower = exchange(root, &chat_http("hi", "Authorization: bearer secret\r\n"));
    assert!(lower.starts_with("HTTP/1.1 200 OK\r\n"), "{lower}");
    let refused = exchange(root, &chat_http("hi", "Authorization: Basic secret\r\n"));
    assert!(refused.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{refused}");
    assert!(refused.contains("\r\nWWW-Authenticate: Bearer\r\n"), "{refused}");
    // A request without the key is refused from its head: its body is not waited for.
    let started = std::time::Instant::now();
    let unread = exchange(root, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 1000000\r\n\r\n");
    assert!(unread.starts_with("HTTP/1.1 401 ") && started.elapsed() < Duration::from_secs(5), "{unread}");
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();

    // An empty key matches nothing, not even an empty one.
    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default().with_api_key(""));
    let empty = exchange(&base, &chat_http("hi", "Authorization: Bearer \r\n"));
    assert!(empty.starts_with("HTTP/1.1 401 "), "{empty}");
    assert!(matches!(Client::new(&base).api_key("").chat(&ask("hi")), Err(Error::Api { status: 401, .. })));
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

/// A client that sends its whole request before it reads gets the refusal it was given early, not a broken connection:
/// more bytes than the system holds for a connection, refused for the key and for their count.
#[test]
fn a_refusal_reaches_a_client_that_is_still_sending() {
    let keyed = Options::default().with_api_key("secret");
    for (options, status) in [(keyed, "HTTP/1.1 401 "), (Options::default().with_max_body(1000), "HTTP/1.1 413 ")] {
        let (base, stop, thread) = serve(Arc::new(Echo::default()), options);
        let answer = exchange(&base, &chat_http(&"a".repeat(16 << 20), ""));
        assert!(answer.starts_with(status), "{answer}");
        stop.store(true, Ordering::Relaxed);
        thread.join().unwrap();
    }
}

/// The chat page: only where it is turned on, without the key (which its requests need), held to this server by its
/// headers, and refused to other sites as everything is.
#[test]
fn the_chat_page_is_served_where_it_is_on() {
    let get = |base: &str, path: &str, headers: &str| exchange(base, &format!("GET {path} HTTP/1.1\r\n{headers}\r\n"));
    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default());
    assert!(get(&base, "/", "").starts_with("HTTP/1.1 404 "));
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();

    let options = Options::default().with_chat_page(true).with_api_key("secret");
    let (base, stop, thread) = serve(Arc::new(Echo::default()), options);
    for (path, kind, inside) in [
        ("/", "text/html", "chat.js"),
        ("/?a=1", "text/html", "chat.css"),
        ("/chat.js", "text/javascript", "v1/chat/completions"),
        ("/chat.css", "text/css", "body"),
    ] {
        let answer = get(&base, path, "");
        assert!(answer.starts_with("HTTP/1.1 200 "), "{path}: {answer}");
        assert!(answer.contains(&format!("\r\nContent-Type: {kind}; charset=utf-8\r\n")), "{path}");
        assert!(answer.contains("\r\nContent-Security-Policy: default-src 'none'; script-src 'self';"), "{path}");
        assert!(answer.contains(inside), "{path}");
    }
    assert!(get(&base, "/v1/models", "").starts_with("HTTP/1.1 401 "));
    assert!(get(&base, "/v1/", "").starts_with("HTTP/1.1 401 "));
    assert!(get(&base, "/", "Host: example.com\r\n").starts_with("HTTP/1.1 403 "));
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

/// On a loopback address, a request sent to another host or from a page of another site is refused before
/// anything else; this machine's own names and pages are not. A Unix socket is not checked.
#[test]
fn web_pages_of_other_sites_are_refused() {
    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default());
    let status = |headers: &str| exchange(&base, &chat_http("hi", headers)).split(' ').nth(1).unwrap().to_string();
    for headers in [
        "",
        "Host: localhost\r\n",
        "Host: 127.0.0.1:8080\r\n",
        "Host: [::1]:80\r\nOrigin: http://localhost:3000\r\n",
        "Origin: https://127.0.0.1\r\n",
    ] {
        assert_eq!(status(headers), "200", "{headers}");
    }
    for headers in [
        "Host: example.com\r\n",
        "Host: attacker.example:8080\r\n",
        "Host: localhost\r\nOrigin: https://example.com\r\n",
        "Origin: null\r\n",
    ] {
        assert_eq!(status(headers), "403", "{headers}");
    }
    let refused = exchange(&base, "GET /health HTTP/1.1\r\nHost: example.com\r\n\r\n");
    assert!(refused.starts_with("HTTP/1.1 403 Forbidden\r\n") && refused.contains("permission_error"), "{refused}");
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();

    #[cfg(unix)]
    {
        use std::io::{Read, Write};
        let path = std::env::temp_dir().join(format!("tensserve-host-{}.sock", std::process::id()));
        let listener = Listener::unix(&path).unwrap();
        let server = Server::new(Arc::new(Echo::default()), Options::default());
        let stop = server.stopper();
        let thread = std::thread::spawn(move || server.serve(listener).unwrap());
        let mut stream = std::os::unix::net::UnixStream::connect(&path).unwrap();
        stream.write_all(chat_http("hi", "Host: example.com\r\nOrigin: null\r\n").as_bytes()).unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 200 OK\r\n"), "{answer}");
        stop.store(true, Ordering::Relaxed);
        thread.join().unwrap();
    }
}

/// Beyond the connections the server takes at once, one more is answered 503; once one ends, the next is taken.
#[test]
fn too_many_connections_are_turned_away() {
    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default().with_max_connections(1));
    let waiting = std::net::TcpStream::connect(base.trim_start_matches("http://")).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    match Client::new(&base).models() {
        Err(Error::Api { status, error }) => assert_eq!((status, error.kind.as_str()), (503, "unavailable_error")),
        other => panic!("{other:?}"),
    }
    drop(waiting);
    let mut models = Client::new(&base).models();
    for _ in 0..50 {
        if models.is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
        models = Client::new(&base).models();
    }
    assert_eq!(models.unwrap().data[0].id, "echo");
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

/// A backend that panics gets its client a 500, and the server goes on, counting the request out.
#[test]
fn a_panic_in_the_backend_is_a_500() {
    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default());
    let client = Client::new(&base);
    match client.chat(&ask("panic")) {
        Err(Error::Api { status, error }) => assert_eq!((status, error.kind.as_str()), (500, "server_error")),
        other => panic!("{other:?}"),
    }
    assert_eq!(client.chat(&ask("still here")).unwrap().text(), "still here");
    assert_eq!(client.get::<Value>("/tensrun/v1/info").unwrap()["server"]["in_flight"], 0);
    stop.store(true, Ordering::Relaxed);
    assert_eq!(thread.join().unwrap(), Stopped::Asked);
}

/// A whole answer cut short because the server is stopping is a 503, not a reply that seems complete.
#[test]
fn a_whole_answer_cut_by_the_stop_is_a_503() {
    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default());
    let asking = std::thread::spawn(move || Client::new(&base).chat(&ask(&"slowly ".repeat(100))));
    std::thread::sleep(Duration::from_millis(200));
    stop.store(true, Ordering::Relaxed);
    match asking.join().unwrap() {
        Err(Error::Api { status, error }) => {
            assert_eq!((status, error.message.as_str()), (503, "the server is stopping"));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(thread.join().unwrap(), Stopped::Asked);
}

/// The server's name, where the program gives one, heads every answer (whole and streamed) as its `Server` header,
/// without characters a header cannot hold, and is in `/tensrun/v1/info`; without one no `Server` header is sent.
#[test]
fn the_server_names_itself_where_told() {
    use std::io::{Read, Write};
    let head = |base: &str, request: &str| -> String {
        let address = base.trim_start_matches("http://");
        let mut stream = std::net::TcpStream::connect(address).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        answer.split("\r\n\r\n").next().unwrap().to_string()
    };
    let named = Options::default().with_server("tensrun/0.1.0 (goldnode)\r\nX: y");
    let (base, stop, thread) = serve(Arc::new(Echo::default()), named);
    let whole = head(&base, "GET /health HTTP/1.1\r\n\r\n");
    assert!(whole.contains("\r\nServer: tensrun/0.1.0 (goldnode)X: y\r\n"), "{whole}");
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let streamed =
        head(&base, &format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    assert!(
        streamed.contains("Transfer-Encoding: chunked") && streamed.contains("\r\nServer: tensrun/0.1.0"),
        "{streamed}"
    );
    let info = Client::new(&base).get::<Value>("/tensrun/v1/info").unwrap();
    assert_eq!(info["server"]["name"], "tensrun/0.1.0 (goldnode)X: y");
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();

    let (base, stop, thread) = serve(Arc::new(Echo::default()), Options::default());
    assert!(!head(&base, "GET /health HTTP/1.1\r\n\r\n").contains("Server:"));
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

#[test]
fn a_client_that_leaves_stops_its_generation() {
    let backend = Arc::new(Echo::default());
    let (base, stop, thread) = serve(Arc::clone(&backend), Options::default());
    let long = "slowly ".repeat(200);
    let mut stream = Client::new(&format!("{base}/v1")).chat_stream(&ask(&long)).unwrap();
    // The role, the reasoning and a first word arrive; then the client hangs up.
    for _ in 0..3 {
        stream.next().unwrap().unwrap();
    }
    drop(stream);
    for _ in 0..200 {
        if backend.left.load(Ordering::Relaxed) {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(backend.left.load(Ordering::Relaxed), "the backend was not told");
    assert!(backend.pieces.load(Ordering::Relaxed) < 200, "the whole reply was generated");
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

/// A client that leaves before its whole answer is made stops the generation too, within a few pieces.
#[test]
fn a_client_that_leaves_a_whole_answer_stops_its_generation() {
    use std::io::Write;
    let backend = Arc::new(Echo::default());
    let (base, stop, thread) = serve(Arc::clone(&backend), Options::default());
    let mut stream = std::net::TcpStream::connect(base.trim_start_matches("http://")).unwrap();
    stream.write_all(chat_http(&"slowly ".repeat(200), "").as_bytes()).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    drop(stream);
    for _ in 0..200 {
        if backend.left.load(Ordering::Relaxed) {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(backend.left.load(Ordering::Relaxed), "the backend was not told");
    assert!(backend.pieces.load(Ordering::Relaxed) < 100, "the whole reply was generated");
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

#[cfg(unix)]
#[test]
fn a_unix_socket_serves_and_an_idle_server_stops() {
    let path = std::env::temp_dir().join(format!("tensserve-test-{}.sock", std::process::id()));
    let listener = Listener::unix(&path).unwrap();
    // Two seconds idle: long enough that the requests below all come first, even on a slow machine (300 ms did not
    // always, on GitHub's macOS runners).
    let options = Options::default().with_idle_exit(Duration::from_secs(2));
    let server = Server::new(Arc::new(Echo::default()), options);
    let thread = std::thread::spawn(move || server.serve(listener).unwrap());
    let client = Client::unix(&path);
    assert_eq!(client.chat(&ask("over a socket")).unwrap().text(), "over a socket");
    let text: String =
        client.chat_stream(&ask("and streamed")).unwrap().map(|c| c.unwrap().text().to_string()).collect();
    assert_eq!(text, "and streamed");
    // Looking at the server does not keep it alive: it says how long it has been idle, and may be.
    std::thread::sleep(Duration::from_millis(150));
    let info: Value = client.get("/tensrun/v1/info").unwrap();
    assert_eq!((&info["model"], &info["server"]["idle_exit_seconds"]), (&json!("echo"), &json!(2.0)));
    assert!(
        info["server"]["idle_seconds"].as_f64().unwrap() >= 0.1 && info["server"]["requests"].as_u64().unwrap() >= 2,
        "{info}"
    );
    // A server is not stopped by a request unless its program allowed that.
    let refused = client.post::<Value>("/tensrun/v1/stop", &json!({}));
    assert!(matches!(refused, Err(Error::Api { status: 403, .. })), "{refused:?}");
    // No more work: it stops by itself, and its socket goes with it.
    assert_eq!(thread.join().unwrap(), Stopped::Idle);
    assert!(!path.exists());
}

/// A server marked busy does not leave for being idle; it does once that ends.
#[test]
fn a_busy_server_is_not_idle() {
    let listener = Listener::tcp("127.0.0.1:0").unwrap();
    let server = Server::new(Arc::new(Echo::default()), Options::default().with_idle_exit(Duration::from_millis(150)));
    let busy = server.busy();
    let thread = std::thread::spawn(move || server.serve(listener).unwrap());
    std::thread::sleep(Duration::from_millis(500));
    assert!(!thread.is_finished(), "it left while busy");
    drop(busy);
    assert_eq!(thread.join().unwrap(), Stopped::Idle);
}

#[cfg(unix)]
#[test]
fn a_server_that_allows_it_is_stopped_by_a_request() {
    let path = std::env::temp_dir().join(format!("tensserve-stop-{}.sock", std::process::id()));
    let listener = Listener::unix(&path).unwrap();
    let server = Server::new(Arc::new(Echo::default()), Options::default().with_allow_stop(true));
    let thread = std::thread::spawn(move || server.serve(listener).unwrap());
    let answer: Value = Client::unix(&path).post("/tensrun/v1/stop", &json!({})).unwrap();
    assert_eq!(answer["status"], "stopping");
    assert_eq!(thread.join().unwrap(), Stopped::Asked);
}

#[test]
fn embeddings_are_answered_whole_and_as_base64() {
    let backend = Arc::new(Echo::default());
    let (base, stop, thread) = serve(backend, Options::default());
    let client = Client::new(&format!("{base}/v1"));

    let request = EmbeddingRequest::new("", EmbeddingInput::Texts(vec!["abc".into(), "de".into()]));
    let answer = client.embeddings(&request).unwrap();
    assert_eq!(answer.object, "list");
    // The request names no model: the server's.
    assert_eq!(answer.model, "echo");
    assert_eq!((answer.usage.prompt_tokens, answer.usage.total_tokens), (5, 5));
    assert_eq!(answer.data.iter().map(|d| d.index).collect::<Vec<_>>(), [0, 1]);
    assert_eq!(answer.data[0].embedding.values(), Some(vec![3.0, 97.0]));

    let mut base64 = request.clone();
    base64.model = "mine".into();
    base64.encoding_format = Some("base64".into());
    let answer = client.embeddings(&base64).unwrap();
    assert_eq!(answer.model, "mine");
    assert_eq!(answer.data[1].encoding_format.as_deref(), Some("base64"));
    assert_eq!(answer.data[1].embedding.values(), Some(vec![2.0, 100.0]));

    // A backend's refusal is its status and error.
    let refused = client.embeddings(&EmbeddingRequest::new("", EmbeddingInput::Tokens(vec![1]))).unwrap_err();
    assert!(matches!(refused, Error::Api { status: 400, .. }), "{refused:?}");
    // Without the /v1, as llama.cpp's server allows.
    let bare = Client::new(&base);
    assert_eq!(bare.embeddings(&request).unwrap().data.len(), 2);
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

/// A backend that does not override `embed` answers as a server not started to make embeddings: 501.
#[test]
fn a_backend_without_embeddings_answers_501() {
    struct Chat;
    impl Backend for Chat {
        fn models(&self) -> Vec<Model> {
            vec![Model::new("chat", "test")]
        }
        fn chat(&self, _: &ChatRequest, _: &mut dyn FnMut(Piece) -> bool) -> std::result::Result<Reply, Failure> {
            Err(Failure::server("not here"))
        }
        fn complete(
            &self,
            _: &CompletionRequest,
            _: &mut dyn FnMut(&str) -> bool,
        ) -> std::result::Result<Completed, Failure> {
            Err(Failure::server("not here"))
        }
    }
    let listener = Listener::tcp("127.0.0.1:0").unwrap();
    let base = listener.address();
    let server = Server::new(Arc::new(Chat), Options::default());
    let stop = server.stopper();
    let thread = std::thread::spawn(move || server.serve(listener).unwrap());
    let client = Client::new(&format!("{base}/v1"));
    let error = client.embeddings(&EmbeddingRequest::new("", EmbeddingInput::Text("a".into()))).unwrap_err();
    match error {
        Error::Api { status, error } => {
            assert_eq!(status, 501);
            assert_eq!(error.kind, "not_supported_error");
            assert!(error.message.contains("not started to make them"), "{}", error.message);
        }
        other => panic!("{other:?}"),
    }
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

#[test]
fn documents_are_reranked_in_both_forms() {
    let backend = Arc::new(Echo::default());
    let (base, stop, thread) = serve(backend, Options::default());
    let client = Client::new(&format!("{base}/v1"));

    let mut request = RerankRequest::new("", "q", vec!["aa".into(), "a".into(), "aaa".into()]);
    let RerankAnswer::Jina(jina) = client.rerank(&request).unwrap() else { panic!("Jina's form") };
    assert_eq!((jina.object.as_str(), jina.model.as_str(), jina.usage.total_tokens), ("list", "echo", 7));
    assert_eq!(jina.results.iter().map(|r| r.index).collect::<Vec<_>>(), [2, 0, 1]);
    request.top_n = Some(1);
    let RerankAnswer::Jina(cut) = client.rerank(&request).unwrap() else { panic!() };
    assert_eq!(cut.results.len(), 1);
    // TEI's form: texts, a bare array.
    let tei: RerankRequest =
        serde_json::from_value(json!({"query": "q", "texts": ["a", "bbb"], "return_text": true})).unwrap();
    let RerankAnswer::Tei(results) = client.rerank(&tei).unwrap() else { panic!("TEI's form") };
    assert_eq!((results[0].index, results[0].text.as_deref()), (1, Some("bbb")));
    // The refusals come from the engine of a real backend; this stand-in has none, but the route and the 501 do.
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

#[test]
fn a_backend_without_reranking_answers_501() {
    struct Plain;
    impl Backend for Plain {
        fn models(&self) -> Vec<Model> {
            vec![Model::new("plain", "test")]
        }
        fn chat(&self, _: &ChatRequest, _: &mut dyn FnMut(Piece) -> bool) -> std::result::Result<Reply, Failure> {
            Err(Failure::server("not here"))
        }
        fn complete(
            &self,
            _: &CompletionRequest,
            _: &mut dyn FnMut(&str) -> bool,
        ) -> std::result::Result<Completed, Failure> {
            Err(Failure::server("not here"))
        }
    }
    let listener = Listener::tcp("127.0.0.1:0").unwrap();
    let base = listener.address();
    let server = Server::new(Arc::new(Plain), Options::default());
    let stop = server.stopper();
    let thread = std::thread::spawn(move || server.serve(listener).unwrap());
    let client = Client::new(&format!("{base}/v1"));
    let error = client.rerank(&RerankRequest::new("", "q", vec!["a".into()])).unwrap_err();
    match error {
        Error::Api { status, error } => {
            assert_eq!(status, 501);
            assert!(error.message.contains("not started to rerank"), "{}", error.message);
        }
        other => panic!("{other:?}"),
    }
    stop.store(true, Ordering::Relaxed);
    thread.join().unwrap();
}

/// A stand-in that "reads a long prompt": no piece until `reads` looks (10 ms apart) have been made, or until the answer
/// is no longer wanted, which it notes with the looks it took.
struct Reader {
    reads: usize,
    ended_after: Mutex<Option<(bool, usize)>>,
}

impl Reader {
    fn read(&self, wanted: &(dyn Fn() -> bool + Sync)) -> bool {
        let mut looks = 0;
        while looks < self.reads && wanted() {
            std::thread::sleep(Duration::from_millis(10));
            looks += 1;
        }
        *self.ended_after.lock().unwrap() = Some((looks == self.reads, looks));
        looks == self.reads
    }
}

impl Backend for Reader {
    fn models(&self) -> Vec<Model> {
        vec![Model::new("reader", "test")]
    }
    fn chat(&self, _: &ChatRequest, _: &mut dyn FnMut(Piece) -> bool) -> std::result::Result<Reply, Failure> {
        Err(Failure::server("the server asks with chat_while"))
    }
    fn complete(
        &self,
        _: &CompletionRequest,
        _: &mut dyn FnMut(&str) -> bool,
    ) -> std::result::Result<Completed, Failure> {
        Err(Failure::server("the server asks with complete_while"))
    }
    fn chat_while(
        &self,
        _: &ChatRequest,
        wanted: &(dyn Fn() -> bool + Sync),
        event: &mut dyn FnMut(Piece) -> bool,
    ) -> std::result::Result<Reply, Failure> {
        let mut reply = Reply::default();
        if self.read(wanted) {
            for _ in 0..40 {
                if !event(Piece::Answer("word ")) {
                    return Ok(reply);
                }
                reply.content.push_str("word ");
            }
            reply.finish_reason = Some(FinishReason::Stop);
        }
        Ok(reply)
    }
    fn complete_while(
        &self,
        _: &CompletionRequest,
        wanted: &(dyn Fn() -> bool + Sync),
        event: &mut dyn FnMut(&str) -> bool,
    ) -> std::result::Result<Completed, Failure> {
        let mut done = Completed::default();
        if self.read(wanted) && event("words") {
            done.text = "words".into();
            done.finish_reason = Some(FinishReason::Stop);
        }
        Ok(done)
    }
}

/// A client that leaves while its prompt is read ends the reading; so does stopping the server. One that waits gets its
/// whole answer, however often it was looked at.
#[test]
fn a_prompt_is_not_read_to_the_end_for_nobody() {
    use std::io::{Read as _, Write as _};
    for (path, body) in [
        ("chat/completions", r#"{"model":"reader","messages":[{"role":"user","content":"x"}]}"#),
        ("chat/completions", r#"{"model":"reader","messages":[{"role":"user","content":"x"}],"stream":true}"#),
        ("completions", r#"{"model":"reader","prompt":"x"}"#),
        ("completions", r#"{"model":"reader","prompt":"x","stream":true}"#),
    ] {
        let head =
            format!("POST /v1/{path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        let start = |reads: usize| {
            let backend = Arc::new(Reader { reads, ended_after: Mutex::new(None) });
            let listener = Listener::tcp("127.0.0.1:0").unwrap();
            let address = listener.address().trim_start_matches("http://").to_string();
            let server = Server::new(Arc::clone(&backend) as Arc<dyn Backend>, Options::default());
            let stop = server.stopper();
            let thread = std::thread::spawn(move || server.serve(listener).unwrap());
            let mut client = std::net::TcpStream::connect(address).unwrap();
            client.write_all(head.as_bytes()).unwrap();
            (backend, client, stop, thread)
        };
        let ended = |backend: &Reader| {
            for _ in 0..500 {
                if let Some(ended) = *backend.ended_after.lock().unwrap() {
                    return ended;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("the prompt was not asked for, or is still being read");
        };
        // Left after a moment: 20 seconds of reading end.
        let (backend, client, stop, thread) = start(2000);
        std::thread::sleep(Duration::from_millis(100));
        drop(client);
        assert!(!ended(&backend).0, "{body}: read to the end for nobody");
        stop.store(true, Ordering::Relaxed);
        thread.join().unwrap();
        // The server stops.
        let (backend, client, stop, thread) = start(2000);
        std::thread::sleep(Duration::from_millis(100));
        stop.store(true, Ordering::Relaxed);
        assert!(!ended(&backend).0, "{body}: read to the end by a server that stops");
        thread.join().unwrap();
        drop(client);
        // Still there: read to the end, and answered whole.
        let (backend, mut client, stop, thread) = start(50);
        let mut answer = String::new();
        client.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        client.read_to_string(&mut answer).unwrap();
        assert_eq!(ended(&backend), (true, 50), "{body}");
        assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
        assert_eq!(answer.matches("word").count(), if path == "completions" { 1 } else { 40 }, "{answer}");
        assert_eq!(answer.contains("[DONE]"), body.contains("stream"), "{answer}");
        stop.store(true, Ordering::Relaxed);
        thread.join().unwrap();
    }
}
