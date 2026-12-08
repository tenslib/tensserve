//! # Embeddings: the answer to `POST /v1/embeddings`
//!
//! What a request for embeddings asks, checked and answered over any [`Embedder`]: a tenslib session of a decoder made
//! for embeddings (Qwen3-Embedding) or a BERT [`tenslib::encoder::Encoder`]. [`crate::engine::Engine`] answers with it
//! when started with embeddings on; [`EmbeddingEngine`] is the backend of a model that makes embeddings and nothing
//! else.
//!
//! The request and its answer are the shape OpenAI's API gives them: `input` a text, a list of texts or of token ids,
//! `encoding_format` float or base64, `dimensions` for a model that can shorten its vectors; one vector for each
//! input, in order.

use std::sync::Mutex;

use serde_json::Value;
use tensapi::chat::ChatRequest;
use tensapi::common::kinds;
use tensapi::completion::CompletionRequest;
use tensapi::embeddings::{EmbeddingInput, EmbeddingRequest, EmbeddingResponse};
use tensapi::models::Model;
use tensapi::rerank::{RerankAnswer, RerankRequest};
use tenslib::embedding::{Embedder, Pooling};

use crate::backend::{Backend, Completed, Failure, Piece, Reply};

/// The answer to `request`, made by `embedder`, the model named `model_id`.
///
/// # Errors
///
/// A [`Failure`], before anything is computed for a request that is not taken: a wrong `encoding_format`, an empty
/// `input` or one that has no tokens, `dimensions` for a model whose publisher documents no shortened vectors (any
/// model whose `model_id` does not hold `qwen3-embedding`, in any case), a model that does not pool, an input
/// longer than the context.
pub fn answer(
    embedder: &mut dyn Embedder,
    model_id: &str,
    request: &EmbeddingRequest,
) -> Result<EmbeddingResponse, Failure> {
    // encoding_format is float or base64; an empty list of inputs is refused.
    if let Some(format) = &request.encoding_format
        && format != "float"
        && format != "base64"
    {
        return Err(Failure::invalid(
            Some("encoding_format"),
            "The format to return the embeddings in. Can be either float or base64",
        ));
    }
    if request.input.is_empty() {
        return Err(Failure::invalid(Some("input"), "\"input\" must not be empty"));
    }
    if matches!(embedder.pooling(), Pooling::None | Pooling::Rank) {
        return Err(Failure::invalid(
            None,
            format!(
                "Pooling type '{}' is not OAI compatible. Please use a different pooling type",
                embedder.pooling().name()
            ),
        ));
    }
    // `dimensions` shortens the vector for a model whose publisher documents that it can be shortened
    // (Qwen3-Embedding, matryoshka representation) and is refused for any other, rather than ignored. What decides
    // it is the name the model is served as (`model_id`, given to `Engine::new` or `EmbeddingEngine::new`): one that
    // holds `qwen3-embedding`, in any case. The model itself cannot say: an `Embedder` tells its pooling, tokens and
    // context only, tenslib does not give a file's name (`general.name`), and Qwen3-Embedding's architecture
    // (qwen3) and pooling (the last token) are those of other models too.
    let dimensions = match request.dimensions {
        None => None,
        Some(n) if model_id.to_lowercase().contains("qwen3-embedding") && n >= 1 => Some(n as usize),
        Some(_) => {
            return Err(Failure::invalid(
                Some("dimensions"),
                "this model's publisher does not document shortened vectors, or dimensions is not a whole number \
                     of at least 1: the whole vector is not returned in place of the one asked for",
            ));
        }
    };
    let normalize = match request.embd_normalize {
        None => tenslib::embedding::DEFAULT_NORMALIZE,
        Some(mode) => i32::try_from(mode).map_err(|_| Failure::invalid(Some("embd_normalize"), "out of range"))?,
    };
    // Each input to its tokens: a text with the vocabulary's special tokens read as such, ids as they are given.
    let tokens: Vec<Vec<u32>> = match &request.input {
        EmbeddingInput::Text(text) => vec![embedder.embedding_tokens(text).map_err(|e| crate::engine::failure(&e))?],
        EmbeddingInput::Texts(texts) => texts
            .iter()
            .map(|t| embedder.embedding_tokens(t))
            .collect::<Result<_, _>>()
            .map_err(|e| crate::engine::failure(&e))?,
        EmbeddingInput::Tokens(ids) => vec![ids.clone()],
        EmbeddingInput::TokenLists(lists) => lists.clone(),
    };
    let mut vectors = Vec::with_capacity(tokens.len());
    let mut total = 0u64;
    for ids in &tokens {
        if ids.is_empty() {
            return Err(Failure::invalid(Some("input"), "Input content cannot be empty"));
        }
        if ids.len() > embedder.n_ctx() {
            return Err(Failure::new(
                400,
                kinds::EXCEED_CONTEXT_SIZE,
                format!(
                    "request ({} tokens) exceeds the available context size ({} tokens), try increasing it",
                    ids.len(),
                    embedder.n_ctx()
                ),
            ));
        }
        // Pooled without normalising, so that a shortened vector is normalised after it is cut.
        let mut vector = embedder.embed(ids, -1).map_err(|e| crate::engine::failure(&e))?;
        if let Some(n) = dimensions {
            if n > vector.len() {
                return Err(Failure::invalid(
                    Some("dimensions"),
                    format!("dimensions {n} is more than the vector's {} values", vector.len()),
                ));
            }
            vector.truncate(n);
        }
        tenslib::embedding::normalize(&mut vector, normalize).map_err(|e| crate::engine::failure(&e))?;
        total += ids.len() as u64;
        vectors.push(vector);
    }
    Ok(EmbeddingResponse::new(request, vectors, total))
}

/// The answer to a rerank request, made by `embedder`.
///
/// A request without a query ('"query" must be provided'), with no documents ('"documents" must be a non-empty array
/// of strings or objects') or with `top_n` below 0 is refused: an `invalid_request_error`, 400.
///
/// # Errors
///
/// A [`Failure`] for a request that is not taken, or a model that does not rerank.
pub fn rerank_answer(embedder: &mut dyn Embedder, request: &RerankRequest) -> Result<RerankAnswer, Failure> {
    let Some(query) = request.query_text() else {
        return Err(Failure::invalid(Some("query"), "\"query\" must be provided"));
    };
    let documents = match request.document_texts() {
        Some(documents) if !documents.is_empty() => documents,
        _ => {
            return Err(Failure::invalid(
                Some("documents"),
                "\"documents\" must be a non-empty array of strings or objects",
            ));
        }
    };
    if request.top_n.is_some_and(|n| n < 0) {
        return Err(Failure::invalid(Some("top_n"), "top_n must not be below 0"));
    }
    let ranked = embedder.rerank(&query, &documents).map_err(|e| crate::engine::failure(&e))?;
    Ok(RerankAnswer::new(request, &ranked.scores, ranked.tokens as u64))
}

/// A model that makes embeddings and nothing else (a BERT encoder): chat and completions are refused.
pub struct EmbeddingEngine {
    embedder: Mutex<Box<dyn Embedder + Send>>,
    model: Model,
    /// Whether `/v1/rerank` is answered.
    reranking: bool,
}

impl std::fmt::Debug for EmbeddingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingEngine").field("model", &self.model.id).finish_non_exhaustive()
    }
}

impl EmbeddingEngine {
    /// An engine over `embedder`, offering it as the model `id`.
    pub fn new(embedder: impl Embedder + Send + 'static, id: &str) -> Self {
        EmbeddingEngine {
            embedder: Mutex::new(Box::new(embedder)),
            model: Model::new(id, "tensserve"),
            reranking: false,
        }
    }

    /// Whether the engine answers `/v1/rerank`: off by default; a program turns it on for a model that reranks.
    #[must_use]
    pub fn reranking(mut self, enabled: bool) -> Self {
        self.reranking = enabled;
        self
    }
}

/// The refusal of a chat or a completion by a model that only makes embeddings.
fn embeddings_only() -> Failure {
    Failure::invalid(None, "this model makes embeddings only: ask /v1/embeddings")
}

impl Backend for EmbeddingEngine {
    fn models(&self) -> Vec<Model> {
        vec![self.model.clone()]
    }

    fn chat(&self, _request: &ChatRequest, _event: &mut dyn FnMut(Piece) -> bool) -> Result<Reply, Failure> {
        Err(embeddings_only())
    }

    fn complete(
        &self,
        _request: &CompletionRequest,
        _event: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Completed, Failure> {
        Err(embeddings_only())
    }

    fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse, Failure> {
        let mut embedder = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
        answer(&mut **embedder, &self.model.id, request)
    }

    fn rerank(&self, request: &RerankRequest) -> Result<RerankAnswer, Failure> {
        if !self.reranking {
            return Err(crate::backend::no_reranking());
        }
        let mut embedder = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
        rerank_answer(&mut **embedder, request)
    }

    fn info(&self) -> Value {
        serde_json::json!({"model": self.model.id, "embeddings_only": true})
    }
}
