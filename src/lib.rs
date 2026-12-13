//! # tensserve: an OpenAI-compatible model server, as a library
//!
//! A small HTTP server that answers the API OpenAI's services speak (chat completions, completions, embeddings,
//! reranking, models) from
//! a model run by tenslib, so that any program written for that API can use a model on this machine. It is the
//! server behind `tensrun serve`; another program can embed it the same way.
//!
//! ```text
//!   client --HTTP (TCP or a Unix socket)--> Server --> Backend --> Engine --> tenslib's Session
//!          <-- JSON, or server-sent events --+            (or a backend of your own)
//! ```
//!
//! ```no_run
//! use std::path::Path;
//! use std::sync::Arc;
//!
//! use tenslib::session::{Session, SessionOptions};
//! use tensserve::{Engine, Listener, Options, Server};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let session = Session::open(Path::new("model.gguf"), SessionOptions::default())?;
//! let server = Server::new(Arc::new(Engine::new(session, "my-model")), Options::default());
//! // Reachable from this machine only; `Listener::unix(path)` for this user only.
//! server.serve(Listener::tcp("127.0.0.1:8080")?)?;
//! # Ok(())
//! # }
//! ```
//!
//! Then, from anywhere on the machine: `curl http://127.0.0.1:8080/v1/chat/completions -d
//! '{"messages":[{"role":"user","content":"Hi"}]}'`, or OpenAI's own libraries with their base address set to
//! `http://127.0.0.1:8080/v1`.
//!
//! ## What it is and is not
//!
//! - **One model, one request at a time, for an [`Engine`].** Requests wait their turn; each is its own
//!   conversation, and the next turn of the same conversation reuses the cache of the one before. A program serves
//!   several models with a [`Backend`] of its own that routes each request to an engine by its `model`.
//! - **No async runtime:** a thread per connection, blocking I/O, an HTTP side written for this purpose: a model
//!   server answers few, long requests.
//! - **Safe by default:** it listens where the program says and nowhere else; the examples and `tensrun serve`
//!   use this machine's own address or a Unix socket. On a loopback address it refuses (403) a request whose
//!   `Host` or `Origin` header names another site, so a web page of another site cannot call it, nor reach it
//!   through a name of its own that points at this machine; it sends no cross-origin headers either. An API key
//!   can be required ([`Options::api_key`]); the key and that check are made on a request's head, before its body
//!   is read. A client has a minute to send its request, a write that a client does not take within a minute
//!   ends its answer, and at most [`Options::max_connections`] connections are handled at once.
//! - **The same replies as the library:** the engine calls `Session::generate`, so in tenslib's exact mode a
//!   request's reply is the same bits as the same request made in-process, on any device.
//! - **Tool calls:** a request's `tools` reach the model through its chat template, and its calls come back as
//!   `tool_calls`, whole or streamed.
//! - **Structured output:** OpenAI's `response_format` (a JSON schema, or any JSON object) and the `json_schema` and
//!   `grammar` (GBNF) fields hold a reply to a form, by tenslib's grammars; a model that reasons still reasons first.
//! - **Pictures, embeddings and reranking** for the models that take or make them ([`embedder`]).
//! - **Not yet:** log probabilities, several requests computed together (a request asking for log probabilities is
//!   refused with a message saying so).
//!
//! ## Modules
//!
//! | module | what |
//! |---|---|
//! | [`server`] | the server: routing, the API key, streaming, stopping |
//! | [`backend`] | what answers the requests: the [`Backend`] trait |
//! | [`engine`] | the backend over a tenslib session |
//! | [`embedder`] | embeddings and reranking, and the backend of a model that makes embeddings only |
//!
//! The API's types are tensapi's, re-exported as [`tensapi`] so that a program names the same version. The structs
//! and enums a program builds or matches ([`Options`], [`Reply`], [`Completed`], [`Failure`], [`Piece`], [`Stopped`])
//! are `#[non_exhaustive]`, so that later versions can add fields and cases: build them from `default()` or their
//! constructors, and match them with a `_` arm. The comments in this crate follow `COMMENTING.md` at the repository
//! root.

pub mod backend;
pub mod embedder;
pub mod engine;
mod http;
pub mod server;

pub use backend::{Backend, Completed, Failure, Piece, Reply};
pub use embedder::EmbeddingEngine;
pub use engine::Engine;
pub use http::Listener;
pub use server::{Busy, Options, Server, Stopped};
pub use tensapi;
