//! # What answers the requests
//!
//! The server ([`crate::server`]) reads requests and writes answers; a [`Backend`] makes the answers.
//! [`crate::engine::Engine`] is the one this crate brings, over a tenslib session; a program may bring another (a
//! test's stand-in, a router over several engines) and keep the HTTP side.
//!
//! A backend checks a request before it generates anything: a request it will not take is a [`Failure`] with the
//! status to answer, returned before the first event, so that the server can still answer with that status.
//! What a backend cannot do it refuses with an `invalid_request_error`, rather than answering as if it had not been
//! asked: a client then knows the answer is not what it asked for.

use serde_json::Value;
use tensapi::chat::{ChatRequest, ToolCall};
use tensapi::common::{ApiError, FinishReason, Usage, kinds};
use tensapi::completion::CompletionRequest;
use tensapi::embeddings::{EmbeddingRequest, EmbeddingResponse};
use tensapi::models::Model;
use tensapi::rerank::{RerankAnswer, RerankRequest};

/// A piece of a chat reply, as it is generated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Piece<'a> {
    /// More of the reasoning.
    Reasoning(&'a str),
    /// More of the answer.
    Answer(&'a str),
    /// More of a tool call.
    ToolCall {
        /// The call's place among the reply's calls.
        index: usize,
        /// The call's id and its function's name, when the call first appears.
        opening: Option<(&'a str, &'a str)>,
        /// More of the arguments' JSON text.
        arguments: &'a str,
    },
}

/// A request that cannot be answered: the HTTP status and the error object.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Failure {
    /// The status to answer with.
    pub status: u16,
    /// What to say. Boxed, so that an `Err` stays small.
    pub error: Box<ApiError>,
}

impl Failure {
    /// 400: the request is wrong; `param` names the field at fault, when one is.
    pub fn invalid(param: Option<&str>, message: impl Into<String>) -> Self {
        let error = ApiError::new(kinds::INVALID_REQUEST, message);
        Failure { status: 400, error: Box::new(if let Some(param) = param { error.param(param) } else { error }) }
    }

    /// 400: the request asks for something this server does not do (yet); `param` is the field that asks.
    pub fn unsupported(param: &str, message: impl Into<String>) -> Self {
        Failure::invalid(Some(param), message)
    }

    /// 500: the server failed.
    pub fn server(message: impl Into<String>) -> Self {
        Failure { status: 500, error: Box::new(ApiError::new(kinds::SERVER, message)) }
    }

    /// 503: not now (a model that is still loading).
    pub fn unavailable(message: impl Into<String>) -> Self {
        Failure { status: 503, error: Box::new(ApiError::new(kinds::UNAVAILABLE, message)) }
    }

    /// A failure of `status` and `kind` (one of tensapi's `common::kinds`, the error types and the status each goes
    /// with).
    pub fn new(status: u16, kind: &str, message: impl Into<String>) -> Self {
        Failure { status, error: Box::new(ApiError::new(kind, message)) }
    }
}

/// A chat request's whole answer.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct Reply {
    /// The reasoning, apart from the answer; empty when the model gave none.
    pub reasoning: String,
    /// The answer.
    pub content: String,
    /// The tool calls the model made.
    pub tool_calls: Vec<ToolCall>,
    /// Why it ended; `None` when the client left before it did.
    pub finish_reason: Option<FinishReason>,
    /// Token counts.
    pub usage: Usage,
    /// Times and speeds (`timings`: the tokens and milliseconds of the prompt and of the generation, tokens from the
    /// cache), as local servers report them beside `usage`; `Null` for none.
    pub timings: Value,
}

/// A plain completion's whole answer.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct Completed {
    /// The text generated.
    pub text: String,
    /// Why it ended; `None` when the client left before it did.
    pub finish_reason: Option<FinishReason>,
    /// Token counts.
    pub usage: Usage,
    /// Times and speeds (`timings`); `Null` for none.
    pub timings: Value,
}

/// What makes a server's answers. Called from the server's threads, one per connection; a backend with one model
/// takes one request at a time and lets the others wait.
pub trait Backend: Send + Sync {
    /// The models offered (`GET /v1/models`).
    fn models(&self) -> Vec<Model>;

    /// Answers a chat request. `event` is called with each piece of the reply as it is generated (reasoning,
    /// answer, or more of a tool call), and returns false when the client has gone (seen at once for a streamed
    /// answer, within 16 pieces for a whole one) or the server is stopping: the generation then stops, and what
    /// was made so far is returned, with no finish reason.
    ///
    /// # Errors
    ///
    /// A [`Failure`]: before any event for a request that is not taken, after some for a generation that failed.
    fn chat(&self, request: &ChatRequest, event: &mut dyn FnMut(Piece) -> bool) -> Result<Reply, Failure>;

    /// Answers a plain completion request; `event` as for [`Backend::chat`], with each piece of the text.
    ///
    /// # Errors
    ///
    /// As [`Backend::chat`].
    fn complete(&self, request: &CompletionRequest, event: &mut dyn FnMut(&str) -> bool) -> Result<Completed, Failure>;

    /// [`Backend::chat`], where the server can also say, before the first piece, whether the answer is still wanted:
    /// `wanted` is false once the client has gone or the server is stopping. A long prompt can take many seconds to read
    /// with no piece to give, so a backend that can stop meanwhile asks it now and then (it costs a few system calls),
    /// from any thread, and returns what it has with no finish reason. After the first piece `wanted` no longer looks at
    /// the client: what `event` returns says it.
    ///
    /// A backend that does not override this answers as [`Backend::chat`]; one that passes requests on to another
    /// passes this on too.
    ///
    /// # Errors
    ///
    /// As [`Backend::chat`].
    fn chat_while(
        &self,
        request: &ChatRequest,
        _wanted: &(dyn Fn() -> bool + Sync),
        event: &mut dyn FnMut(Piece) -> bool,
    ) -> Result<Reply, Failure> {
        self.chat(request, event)
    }

    /// [`Backend::complete`], with `wanted` as for [`Backend::chat_while`].
    ///
    /// # Errors
    ///
    /// As [`Backend::chat`].
    fn complete_while(
        &self,
        request: &CompletionRequest,
        _wanted: &(dyn Fn() -> bool + Sync),
        event: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Completed, Failure> {
        self.complete(request, event)
    }

    /// Answers an embeddings request: one vector for each input.
    ///
    /// A backend that does not override this answers as a server not started to make embeddings: 501, a
    /// `not_supported_error` ("This server does not support embeddings: it was not started to make them").
    ///
    /// # Errors
    ///
    /// A [`Failure`], before anything is computed for a request that is not taken.
    fn embed(&self, _request: &EmbeddingRequest) -> Result<EmbeddingResponse, Failure> {
        Err(no_embeddings())
    }

    /// Scores a request's documents against its query, best first.
    ///
    /// A backend that does not override this answers as a server not started to rerank: 501, a `not_supported_error`
    /// ("This server does not support reranking: it was not started to rerank").
    ///
    /// # Errors
    ///
    /// A [`Failure`], before anything is computed for a request that is not taken.
    fn rerank(&self, _request: &RerankRequest) -> Result<RerankAnswer, Failure> {
        Err(no_reranking())
    }

    /// What the backend says of itself, for `GET /tensrun/v1/info`: the model, where it runs, its memory.
    fn info(&self) -> Value {
        Value::Null
    }
}

/// The refusal of embeddings by a server not started to make them: 501, a `not_supported_error`.
pub(crate) fn no_embeddings() -> Failure {
    Failure::new(501, kinds::NOT_SUPPORTED, "This server does not support embeddings: it was not started to make them")
}

/// The refusal of reranking by a server not started to rerank: 501, a `not_supported_error`.
pub(crate) fn no_reranking() -> Failure {
    Failure::new(501, kinds::NOT_SUPPORTED, "This server does not support reranking: it was not started to rerank")
}
