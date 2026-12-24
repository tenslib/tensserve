//! # The engine: a [`Backend`] over one tenslib session
//!
//! One model, loaded once, answering one request at a time (the others wait their turn). Each request is its own
//! conversation: `Session::generate` with the request's messages, sampler settings, limit and stop texts. Where
//! a request's prompt starts with the tokens of the one before (the next turn of the same chat), their results
//! are reused from the session's cache.
//!
//! ```text
//!   ChatRequest --check--> messages, tools, form --Session::prepare_chat--> prompt, Format (grammar, parser)
//!                                                                              |
//!                          sampler, limit, stop texts --> Session::generate <--+
//!                                                                | pieces of text
//!   Reply { reasoning, content, tool_calls, finish_reason, usage } <--ReplyStream (the format's parser)
//! ```
//!
//! A chat request is made ready for the model's chat template: the template gets the messages, the tools and
//! `enable_thinking` (where the request says, or the program that made the engine: [`Engine::thinking`]; where
//! neither does, the template's own default), and the model's family decides the form of its reply: where its
//! reasoning stands, how it writes a tool call, what grammar holds it.
//!
//! ## What a request may ask
//!
//! - **Taken:** `messages` (text, or parts that are all text; an assistant's `tool_calls` and the `tool` messages
//!   that answer them), `tools`, `tool_choice` (`auto`, `none`, `required`, one function by name, which the model
//!   then must call, or `allowed_tools`), `parallel_tool_calls`, `max_tokens` / `max_completion_tokens`, `stop`,
//!   `temperature`, `top_p`, `seed`, `presence_penalty`, `frequency_penalty`, and the samplers local servers add:
//!   `top_k`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `mirostat`, `mirostat_tau`, `mirostat_eta`.
//!   A setting left out is the session's: the model file's recommendation, or what the program that opened the
//!   session chose.
//! - **Also taken, as local servers take them:** `n_predict` (the limit, before the other two),
//!   `chat_template_kwargs` (variables for the chat template, such as `{"enable_thinking": false}`),
//!   `reasoning_effort` (the template's variable of that name; `none` turns thinking off), `reasoning_budget_tokens`
//!   (the reasoning is ended after so many tokens), `reasoning_format` `none` (the reply as the model wrote it, in
//!   `content`).
//! - **Held to a form** (below): `response_format` of a chat, and the `json_schema` and `grammar` fields.
//! - **Refused, with a message saying so,** because they would change what the answer means: more than one reply
//!   (`n`), log probabilities, parts that are neither text nor an image, an image for a model without a vision tower
//!   or one to be fetched from an address, the older `functions`; for a plain completion `echo`, `best_of` above 1 and
//!   `suffix` too.
//! - **Passed over:** everything else (`user`, `metadata`, `cache_prompt`, ...).
//! - **Brought into range:** a temperature below 0 is 0, `top_p` is kept within 0 to 1.
//!
//! ## Reasoning and tool calls
//!
//! A model whose chat template has no place for tools gets them in tenslib's generic form
//! (`tenslib::chat::generic`: the tools in the system message, the reply an envelope that is a call or the
//! answer); the request and the reply are the same to the client.
//!
//! A reply is read by its format's parser as it is generated (`tenslib::chat::format::ReplyStream`): the reasoning
//! goes to `reasoning_content`, the answer to `content`, and each tool call to `tool_calls` with its arguments as
//! JSON text. A call keeps the id the model wrote, or gets one of 32 random letters and digits; a reply with calls
//! ends with the finish reason `tool_calls`. A reply the model ended that is not in its format (a call cut short by a
//! stop text, say) is a server error.
//!
//! ## A reply held to a form
//!
//! - **A JSON schema** (`response_format` of type `json_schema` or `json_object`, or the `json_schema` field): the
//!   answer is JSON that fits it, its properties in the schema's order. In a chat the model may reason first, and its
//!   family's format says how the JSON stands (in most, with or without a code fence, which is left out of
//!   `content`). In a plain completion the schema's grammar holds the whole text. A schema together with tools that
//!   may be called is refused; with `tool_choice` `none` the schema holds the reply.
//! - **A grammar** (the `grammar` field, GBNF): the whole reply, from its first token, on either path; refused
//!   together with tools.
//! - A schema or grammar that cannot be used and a `response_format` of an unknown type are refused (400, with
//!   the field). So are both together in a chat; a plain completion given both uses the grammar.

// UPSTREAM llama.cpp a9d9b7e28652 tools/server: how a request is made ready, the extensions it takes (`n_predict`,
// `chat_template_kwargs`, `reasoning_format`, `json_schema`, `grammar`, the samplers), what it passes over, and the
// reply's form (common/chat: the families' formats and parsers, the generic form for tools). The engine follows it
// but where its documentation says otherwise: `enable_thinking` is the template's default where nothing says (the
// server's is true); what the engine cannot do is refused where the server ignores it (`echo`, `best_of`, `suffix`);
// tools reach a template without a place for them through the generic form, where the server drops them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tensapi::chat::{ChatMessage, ChatRequest, Content, ContentPart, KnownPart, ToolCall};
use tensapi::common::{FinishReason, Sampling, Usage, kinds};
use tensapi::completion::{CompletionRequest, Prompt};
use tensapi::embeddings::{EmbeddingRequest, EmbeddingResponse};
use tensapi::models::Model;
use tensapi::rerank::{RerankAnswer, RerankRequest};
use tenslib::chat::format::{Delta, ReplyStream, ToolChoice};
use tenslib::chat::request::ChatInputs;
use tenslib::grammar::Grammar;
use tenslib::sampling::SamplerParams;
use tenslib::session::{Completion, Finish, Input, Request, Session};
use tenslib::vision::image::Image;

use crate::backend::{Backend, Completed, Failure, Piece, Reply};

/// A model server's engine: one session, one request at a time.
#[derive(Debug)]
pub struct Engine {
    session: Mutex<Session>,
    model: Model,
    /// What [`Backend::info`] last said of the model with the session in hand: given again, marked busy, while a
    /// request has the session.
    known: Mutex<Value>,
    /// The template's `enable_thinking` for a request that does not say: see [`Engine::thinking`].
    thinking: Option<bool>,
    /// Whether `/v1/embeddings` is answered: see [`Engine::embeddings`].
    embeddings: bool,
    /// Whether `/v1/rerank` is answered: see [`Engine::reranking`].
    reranking: bool,
}

impl Engine {
    /// An engine over `session`, offering it as the model `id`.
    pub fn new(mut session: Session, id: &str) -> Self {
        let known = describe(&mut session, id);
        Engine {
            session: Mutex::new(session),
            model: Model::new(id, "tensserve"),
            known: Mutex::new(known),
            thinking: None,
            embeddings: false,
            reranking: false,
        }
    }

    /// Sets what the chat template's `enable_thinking` is for a request that does not say
    /// (`chat_template_kwargs`). `None`, the default, leaves the variable undefined, so that the template's own
    /// default holds: whether a model reasons unasked is its publisher's choice, as with transformers and with
    /// tenslib's `Session::reply`. `Some(true)` makes every model reason unless a request says otherwise, including
    /// one whose template reasons only when asked (a small Qwen3.5).
    // DECISION: the template's default, where llama.cpp's server gives true unless told otherwise: a model then
    // answers the same through a server as in the process that loaded it, and as its publisher set it up.
    #[must_use]
    pub fn thinking(mut self, enable_thinking: Option<bool>) -> Self {
        self.thinking = enable_thinking;
        self
    }

    /// Whether the engine answers `/v1/embeddings`. Off by default: a model made for chat then gives no vectors by a
    /// request that asks for them. The model must pool its hidden states ([`Session::pooling`]).
    // UPSTREAM llama.cpp a9d9b7e28652 tools/server: embeddings are answered only by a server started with
    // `--embeddings`; the refusal has that server's status and error type, and says it in this server's terms.
    #[must_use]
    pub fn embeddings(mut self, enabled: bool) -> Self {
        self.embeddings = enabled;
        self
    }

    /// Whether the engine answers `/v1/rerank`. Off by default. The model must be a decoder that reranks (a Qwen3
    /// reranker: rank pooling, `cls.output` and a `rerank` template).
    #[must_use]
    pub fn reranking(mut self, enabled: bool) -> Self {
        self.reranking = enabled;
        self
    }

    /// The session, for the one request that has it; a panic in an earlier request does not end the server.
    fn session(&self) -> std::sync::MutexGuard<'_, Session> {
        self.session.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The conversation of a chat request as the JSON a chat template reads, and its pictures in their order: each
/// message's role, its content, and an assistant's reasoning and tool calls and a tool's call id where it has
/// them. Content of text alone is one text. Content with images is a list of parts, each image a part
/// `{"type": "image"}`, which the template of a model that takes pictures writes as the picture's place.
fn messages(request: &ChatRequest) -> Result<(Value, Vec<Arc<Image>>), Failure> {
    let mut pictures = Vec::new();
    let list: Result<Vec<Value>, Failure> = (request.messages.iter().enumerate())
        .map(|(i, m)| message(m, &mut pictures).map_err(|why| Failure::unsupported(&format!("messages[{i}]"), why)))
        .collect();
    Ok((Value::Array(list?), pictures))
}

/// The picture of an `image_url` part: a `data:` URL holding a PNG or JPEG file in base64. Addresses to fetch
/// from, and files of the server's own machine, are not read: a server does not open what a request points at.
fn picture(url: &str) -> Result<Arc<Image>, String> {
    let data = (url.strip_prefix("data:").and_then(|rest| rest.split_once(',')))
        .filter(|(kind, _)| kind.ends_with(";base64"))
        .map(|(_, data)| data)
        .ok_or("an image is read from a data: URL in base64 only (data:image/png;base64,...), not fetched")?;
    let bytes = base64(data).ok_or("the image's data: URL is not base64")?;
    Image::decode(&bytes).map(Arc::new).map_err(|e| e.to_string())
}

/// Base64 (the standard alphabet, padding or none, white space passed over) as bytes; `None` for anything else.
fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut count) = (0u32, 0u32);
    for c in text.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        (bits, count) = (bits << 6 | u32::from(value), count + 6);
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    Some(out)
}

fn message(message: &ChatMessage, pictures: &mut Vec<Arc<Image>>) -> Result<Value, String> {
    if !matches!(message.role.as_str(), "system" | "developer" | "user" | "assistant" | "tool") {
        return Err(format!("the role {:?} is not one of system, developer, user, assistant, tool", message.role));
    }
    let mut converted = serde_json::Map::new();
    converted.insert("role".into(), message.role.clone().into());
    match &message.content {
        Some(Content::Text(text)) => {
            converted.insert("content".into(), text.clone().into());
        }
        Some(Content::Parts(parts)) if parts.iter().all(|part| part.text().is_some()) => {
            converted.insert("content".into(), parts.iter().filter_map(|part| part.text()).collect::<String>().into());
        }
        Some(Content::Parts(parts)) => {
            let listed: Result<Vec<Value>, String> = (parts.iter())
                .map(|part| match part {
                    ContentPart::Known(KnownPart::Text { text, .. }) => Ok(json!({"type": "text", "text": text})),
                    ContentPart::Known(KnownPart::ImageUrl { image_url, .. }) => {
                        pictures.push(picture(&image_url.url)?);
                        Ok(json!({"type": "image"}))
                    }
                    _ => Err("parts that are neither text nor an image are not supported".to_string()),
                })
                .collect();
            converted.insert("content".into(), listed?.into());
        }
        None => {}
    }
    if let Some(reasoning) = &message.reasoning_content {
        converted.insert("reasoning_content".into(), reasoning.clone().into());
    }
    if let Some(calls) = &message.tool_calls {
        converted.insert("tool_calls".into(), serde_json::to_value(calls).map_err(|e| e.to_string())?);
    }
    if let Some(id) = &message.tool_call_id {
        converted.insert("tool_call_id".into(), id.clone().into());
    }
    if let Some(name) = message.other.get("name") {
        converted.insert("name".into(), name.clone());
    }
    Ok(Value::Object(converted))
}

/// What a chat request says of its tools.
#[derive(Debug, Clone, PartialEq)]
struct ToolUse {
    /// The tools: an array of functions, or null.
    tools: Value,
    /// Whether a call may, must or must not come.
    choice: ToolChoice,
    /// The functions that may be called, where the request names them (a function, or `allowed_tools`); every tool
    /// when `None`.
    allowed: Option<Vec<String>>,
    /// Whether several calls may come in one reply; `None` when the request does not say.
    parallel: Option<bool>,
}

impl ToolUse {
    /// Whether the reply may hold tool calls.
    fn calls(&self) -> bool {
        self.tools.as_array().is_some_and(|tools| !tools.is_empty()) && self.choice != ToolChoice::None
    }
}

/// Reads what a chat request says of its tools.
///
/// `tool_choice` is `auto` (the default), `none`, `required`, a named function (`{"type": "function", "function":
/// {"name": N}}`), or `{"type": "allowed_tools", "allowed_tools": {"mode": "auto" or "required", "tools": [...]}}`.
/// A named function is `required` restricted to N; `allowed_tools` is its mode restricted to the listed names (an
/// empty list: `none` for auto, an error for required). Every name must match exactly one supplied tool; any other
/// value is an error.
// UPSTREAM llama.cpp a9d9b7e28652 common/chat.cpp common_chat_tool_choice_parse_oaicompat: the messages.
fn tool_use(request: &ChatRequest) -> Result<ToolUse, Failure> {
    let asked = |field: &str| request.other.get(field).filter(|value| !value.is_null());
    if asked("functions").is_some() {
        return Err(Failure::unsupported("functions", "the older functions field is not supported: use tools"));
    }
    let tools = match asked("tools") {
        None => Value::Null,
        Some(tools @ Value::Array(_)) => tools.clone(),
        Some(_) => return Err(Failure::invalid(Some("tools"), "tools is an array of functions")),
    };
    let mut allowed = None;
    let invalid = |detail: &str| Failure::invalid(Some("tool_choice"), detail.to_string());
    let choice = match asked("tool_choice") {
        None => ToolChoice::Auto,
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            other => {
                return Err(Failure::invalid(
                    Some("tool_choice"),
                    format!("tool_choice must be one of \"auto\", \"none\" or \"required\", but got: {other}"),
                ));
            }
        },
        Some(object) => {
            let (choice, names) = match object["type"].as_str() {
                Some("function") => match object["function"]["name"].as_str() {
                    Some(name) => (ToolChoice::Required, vec![name.to_string()]),
                    None => return Err(invalid("a named tool_choice has function.name")),
                },
                Some("allowed_tools") => {
                    let given = &object["allowed_tools"];
                    let mode = match given["mode"].as_str() {
                        Some("auto") => ToolChoice::Auto,
                        Some("required") => ToolChoice::Required,
                        _ => return Err(invalid("allowed_tools requires mode auto or required and a tools array")),
                    };
                    let Some(listed) = given["tools"].as_array() else {
                        return Err(invalid("allowed_tools requires mode auto or required and a tools array"));
                    };
                    let mut names = Vec::new();
                    for tool in listed {
                        match (tool["type"].as_str(), tool["function"]["name"].as_str()) {
                            (Some("function"), Some(name)) => names.push(name.to_string()),
                            _ => return Err(invalid("allowed_tools entries must have type function")),
                        }
                    }
                    if names.is_empty() {
                        if mode == ToolChoice::Required {
                            return Err(invalid("Required allowed_tools must contain at least one function"));
                        }
                        (ToolChoice::None, names)
                    } else {
                        (mode, names)
                    }
                }
                _ => return Err(invalid(&format!("Invalid tool_choice: {object}"))),
            };
            let all = tools.as_array().map(Vec::as_slice).unwrap_or_default();
            for name in &names {
                let matching = all.iter().filter(|tool| tool["function"]["name"].as_str() == Some(name)).count();
                if name.is_empty() || matching != 1 {
                    return Err(invalid(&format!(
                        "tool_choice function name must match exactly one supplied tool: {name}"
                    )));
                }
            }
            if !names.is_empty() {
                allowed = Some(names);
            }
            choice
        }
    };
    let parallel = asked("parallel_tool_calls").and_then(Value::as_bool);
    Ok(ToolUse { tools, choice, allowed, parallel })
}

/// A chat request's fields that this engine refuses: they would change what the answer means.
fn refuse_unsupported(request: &ChatRequest) -> Result<(), Failure> {
    let asked = |field: &str| request.other.get(field).filter(|value| !value.is_null());
    if request.n.is_some_and(|n| n != 1) {
        return Err(Failure::unsupported("n", "one reply a request: n must be 1"));
    }
    if asked("logprobs").is_some_and(|value| value.as_bool() != Some(false)) {
        return Err(Failure::unsupported("logprobs", "log probabilities are not supported yet"));
    }
    // top_logprobs without logprobs is a 400 error; with it, the line above has refused already.
    if asked("top_logprobs").is_some() {
        return Err(Failure::unsupported("top_logprobs", "log probabilities are not supported yet"));
    }
    // Every message but an assistant's needs content.
    for (i, message) in request.messages.iter().enumerate() {
        if message.content.is_none() && message.role != "assistant" {
            return Err(Failure::invalid(
                Some(&format!("messages[{i}]")),
                format!("a {} message needs content", message.role),
            ));
        }
    }
    Ok(())
}

/// A plain completion request's fields that this engine refuses with an invalid_request_error, as they would change
/// the answer: echo, best_of above 1 and suffix (llama.cpp's server accepts them and ignores them).
fn refuse_unsupported_completion(request: &CompletionRequest) -> Result<(), Failure> {
    let asked = |field: &str| request.other.get(field).filter(|value| !value.is_null());
    if asked("echo").is_some_and(|value| value.as_bool() != Some(false)) {
        return Err(Failure::unsupported("echo", "echo is not supported: the answer holds the completion alone"));
    }
    if asked("best_of").is_some_and(|value| value.as_u64() != Some(1)) {
        return Err(Failure::unsupported("best_of", "one completion a request: best_of must be 1"));
    }
    if asked("suffix").is_some() {
        return Err(Failure::unsupported("suffix", "a suffix (text after the completion) is not supported yet"));
    }
    if asked("n").is_some_and(|value| value.as_u64() != Some(1)) {
        return Err(Failure::unsupported("n", "one completion a request: n must be 1"));
    }
    if asked("logprobs").is_some_and(|value| value.as_u64() != Some(0)) {
        return Err(Failure::unsupported("logprobs", "log probabilities are not supported yet"));
    }
    Ok(())
}

/// What a request holds its reply to.
#[derive(Debug, PartialEq)]
enum Held {
    Nothing,
    /// A grammar, as its text (llama.cpp's `grammar` field), and the field it came in.
    Grammar(String),
    /// A JSON schema, and the field it came in.
    Schema(Value, &'static str),
}

/// What a request's fields hold its reply to: llama.cpp's `grammar` (GBNF) and `json_schema`, and for a chat
/// OpenAI's `response_format` (`chat`: whether the request is one).
///
/// A schema comes from the `json_schema` field, or from `response_format`: one of type `json_schema` gives its
/// `json_schema.schema` (or its own `schema`), one of type `json_object` its `schema` or `{}`; an empty schema is
/// `{"type": "object"}`, and any type but those and `text` is refused. Where both `json_schema` and `grammar` are
/// given, a chat request is refused ("Cannot use both json_schema and grammar"); a plain completion uses the grammar.
// UPSTREAM llama.cpp 7bcbc04fb tools/server/server-common.cpp: response_format and the two fields.
fn held(other: &tensapi::common::Other, chat: bool) -> Result<Held, Failure> {
    let asked = |field: &str| other.get(field).filter(|value| !value.is_null());
    let grammar = match asked("grammar") {
        None => "",
        Some(Value::String(grammar)) => grammar.as_str(),
        Some(_) => return Err(Failure::invalid(Some("grammar"), "grammar is a text in GBNF")),
    };
    let mut schema = asked("json_schema").map(|schema| (schema.clone(), "json_schema"));
    if let Some(format) = asked("response_format").filter(|_| chat) {
        let member = |of: &Value, name: &str| of.get(name).cloned().unwrap_or_else(|| json!({}));
        match format.get("type").and_then(Value::as_str).unwrap_or("") {
            "" | "text" => {}
            "json_object" => {
                if format.get("schema").is_some() || schema.is_none() {
                    schema = Some((member(format, "schema"), "response_format"));
                }
            }
            "json_schema" => {
                let wrapped = match format.get("json_schema") {
                    Some(wrapper) => member(wrapper, "schema"),
                    None => member(format, "schema"),
                };
                schema = Some((wrapped, "response_format"));
            }
            other => {
                return Err(Failure::invalid(
                    Some("response_format"),
                    format!(
                        "response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: {other}"
                    ),
                ));
            }
        }
    }
    match schema {
        Some(_) if !grammar.is_empty() && chat => {
            Err(Failure::invalid(Some("grammar"), "Cannot use both json_schema and grammar"))
        }
        // A plain completion: the grammar is used and the schema is not.
        Some(_) if !grammar.is_empty() => Ok(Held::Grammar(grammar.to_string())),
        // "an absent or empty schema means any object"
        Some((Value::Object(members), field)) if members.is_empty() => {
            Ok(Held::Schema(json!({"type": "object"}), field))
        }
        Some((schema, field)) => Ok(Held::Schema(schema, field)),
        None if grammar.is_empty() => Ok(Held::Nothing),
        None => Ok(Held::Grammar(grammar.to_string())),
    }
}

/// An id for a tool call the model gave none: 32 letters and digits.
fn call_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    // A hasher's random keys are this process's source of chance: no number that matters depends on it.
    let state = std::collections::hash_map::RandomState::new();
    let mut id = String::with_capacity(32);
    let mut n = 0u64;
    while id.len() < 32 {
        let mut hasher = state.build_hasher();
        hasher.write_u64(n);
        n += 1;
        let mut bits = hasher.finish();
        for _ in 0..8 {
            id.push(ALPHABET[(bits % 62) as usize] as char);
            bits /= 62;
        }
    }
    id.truncate(32);
    id
}

/// A grammar's own error (tensgrammar's) as tenslib's, with the same message.
fn grammar_error(error: &tenslib::grammar::Error) -> tenslib::Error {
    tenslib::Error::Grammar { detail: error.to_string() }
}

/// A grammar or schema that cannot be used is the request's fault: the reason, for a schema as the conversion gives
/// it ("JSON schema conversion failed: ...").
fn unusable(field: &str, error: &tenslib::Error) -> Failure {
    let message = match error {
        tenslib::Error::Grammar { detail } if field != "grammar" => detail.clone(),
        other => other.to_string(),
    };
    Failure::invalid(Some(field), message)
}

/// A chat request's variables for the chat template (`chat_template_kwargs`, an object), and what the request says of
/// thinking beside them (`None`: nothing). An `enable_thinking` that is a string is refused; a `reasoning_effort` of
/// `none` turns thinking off and is no variable, any other is the variable `reasoning_effort`.
// UPSTREAM llama.cpp 7bcbc04fb tools/server/server-common.cpp: chat_template_kwargs and reasoning_effort.
fn template_variables(request: &ChatRequest) -> Result<(serde_json::Map<String, Value>, Option<bool>), Failure> {
    let mut variables = match request.other.get("chat_template_kwargs") {
        None | Some(Value::Null) => serde_json::Map::new(),
        Some(Value::Object(variables)) => variables.clone(),
        Some(_) => {
            return Err(Failure::invalid(
                Some("chat_template_kwargs"),
                "chat_template_kwargs is an object of variables",
            ));
        }
    };
    if variables.get("enable_thinking").is_some_and(Value::is_string) {
        return Err(Failure::invalid(
            Some("chat_template_kwargs"),
            "invalid type for \"enable_thinking\" (expected boolean, got string)",
        ));
    }
    // What the request itself says of thinking: its variable, which a reasoning_effort of none then overrides
    // (the template still gets the variable as the request wrote it).
    let mut thinking = variables.get("enable_thinking").and_then(Value::as_bool);
    match request.other.get("reasoning_effort").and_then(Value::as_str) {
        // "off" as well, as llama.cpp a9d9b7e28652 takes it.
        Some("none" | "off") => {
            thinking = Some(false);
            variables.remove("reasoning_effort");
        }
        Some(effort) if !effort.is_empty() => {
            variables.insert("reasoning_effort".into(), effort.into());
        }
        _ => {}
    }
    Ok((variables, thinking))
}

/// How many tokens a chat request lets the model reason (llama.cpp's `reasoning_budget_tokens`, or
/// `thinking_budget_tokens`): `None` when it does not say, or says -1.
///
/// The budget has an effect for a model whose reply format has reasoning tags; it is then the reasoning's end that is
/// generated when the tokens are spent.
// UPSTREAM llama.cpp 7bcbc04fb tools/server/server-common.cpp: reasoning_budget_tokens.
fn reasoning_budget(request: &ChatRequest) -> Result<Option<usize>, Failure> {
    let given = ["reasoning_budget_tokens", "thinking_budget_tokens"]
        .into_iter()
        .find_map(|field| request.other.get(field).filter(|value| !value.is_null()).map(|value| (field, value)));
    match given {
        None => Ok(None),
        Some((field, value)) => match value.as_i64() {
            Some(-1) => Ok(None),
            Some(tokens) if tokens >= 0 => Ok(Some(tokens as usize)),
            _ => Err(Failure::invalid(Some(field), format!("{field} is a number of tokens, or -1 for no limit"))),
        },
    }
}

/// The sampler settings of a request: `base` (the session's) with every field the request gives. A request with
/// no seed, or a negative one, draws a new one, as llama.cpp's server does for its default seed of -1.
fn sampler(base: &SamplerParams, asked: &Sampling) -> SamplerParams {
    let mut p = base.clone();
    let set = |field: &mut f32, value: Option<f64>| {
        if let Some(value) = value {
            *field = value as f32;
        }
    };
    // A temperature below 0 is 0 (no upper limit); top_p is kept within 0 to 1.
    set(&mut p.temperature, asked.temperature.map(|t| t.max(0.0)));
    set(&mut p.top_p, asked.top_p.map(|p| p.clamp(0.0, 1.0)));
    set(&mut p.min_p, asked.min_p);
    set(&mut p.typ_p, asked.typical_p);
    set(&mut p.penalty_repeat, asked.repeat_penalty);
    set(&mut p.penalty_presence, asked.presence_penalty);
    set(&mut p.penalty_frequency, asked.frequency_penalty);
    set(&mut p.mirostat_tau, asked.mirostat_tau);
    set(&mut p.mirostat_eta, asked.mirostat_eta);
    p.top_k = asked.top_k.unwrap_or(p.top_k);
    p.penalty_last_n = asked.repeat_last_n.unwrap_or(p.penalty_last_n);
    p.mirostat = asked.mirostat.unwrap_or(p.mirostat);
    p.seed = match asked.seed {
        Some(seed) if seed >= 0 => seed as u64,
        // Different each request: the clock's nanoseconds are enough for that.
        _ => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64),
    };
    p
}

/// A generation's end, as the API names it; `None` when it was stopped because the client left.
fn finish_reason(finish: Finish) -> Option<FinishReason> {
    match finish {
        Finish::Stop | Finish::StopText(_) => Some(FinishReason::Stop),
        Finish::Length => Some(FinishReason::Length),
        _ => None,
    }
}

/// The token counts and the times of a generation, as the API and llama.cpp's server (`timings`) give them.
fn usage_and_timings(done: &Completion) -> (Usage, Value) {
    let s = &done.stats;
    let per_second = |n: usize, seconds: f64| if seconds > 0.0 { n as f64 / seconds } else { 0.0 };
    // The token that ended the model's turn is counted with the generated ones, as llama.cpp's server counts it (a
    // reply of 9 tokens that ends its turn has completion_tokens 10); tenslib's count is of the tokens of the text.
    let generated = s.generated_tokens + usize::from(done.finish == Finish::Stop);
    let usage = Usage::new((s.prompt_tokens + s.cached_tokens) as u64, s.cached_tokens as u64, generated as u64);
    let timings = json!({
        "cache_n": s.cached_tokens,
        "prompt_n": s.prompt_tokens,
        "prompt_ms": s.prompt_seconds * 1000.0,
        "prompt_per_second": per_second(s.prompt_tokens, s.prompt_seconds),
        "predicted_n": generated,
        "predicted_ms": s.generate_seconds * 1000.0,
        "predicted_per_second": per_second(generated, s.generate_seconds),
        "draft_n": s.proposed_tokens,
        "draft_n_accepted": s.accepted_tokens,
    });
    (usage, timings)
}

/// A tenslib error as a failure: what the request asked for that cannot be done is the request's fault (a full
/// context, an empty prompt), the rest the server's. A full context is an `exceed_context_size_error`, 400, as local
/// servers answer it.
pub(crate) fn failure(error: &tenslib::Error) -> Failure {
    match error {
        tenslib::Error::Unsupported { detail, .. } if detail.contains("the context is full") => {
            Failure::new(400, kinds::EXCEED_CONTEXT_SIZE, error.to_string())
        }
        tenslib::Error::Unsupported { .. } => Failure::invalid(None, error.to_string()),
        _ => Failure::server(error.to_string()),
    }
}

impl Engine {
    /// [`Backend::chat_while`]'s answer, which `cancel` stops: while the prompt is read, or at the next piece.
    fn answer_chat(
        &self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        event: &mut dyn FnMut(Piece) -> bool,
    ) -> Result<Reply, Failure> {
        refuse_unsupported(request)?;
        let (messages, pictures) = messages(request)?;
        if messages.as_array().is_none_or(Vec::is_empty) {
            return Err(Failure::invalid(Some("messages"), "there are no messages to answer"));
        }
        let (variables, thinking) = template_variables(request)?;
        let held = held(&request.other, true)?;
        let tool_use = tool_use(request)?;
        let has_tools = tool_use.calls();
        // A grammar field together with tools (and a tool_choice other than none) is refused.
        if has_tools && matches!(held, Held::Grammar(_)) {
            return Err(Failure::invalid(Some("grammar"), "Cannot use custom grammar constraints with tools."));
        }
        // A response_format or json_schema with tools in use is refused too, as llama.cpp a9d9b7e28652 refuses it (with
        // tool_choice none the schema holds the reply).
        if has_tools && let Held::Schema(_, field) = &held {
            return Err(Failure::invalid(Some(field), "Cannot use response_format or json_schema with tools."));
        }
        // reasoning_format none: the reply as the model wrote it, all of it content.
        let split = request.other.get("reasoning_format").and_then(Value::as_str) != Some("none");
        let mut session = self.session();
        // Another request may have had the session for long.
        if cancel.load(Ordering::Relaxed) {
            return Ok(Reply::default());
        }
        if !pictures.is_empty() && !session.takes_pictures() {
            let why = "this model was started without its projector file (its vision tower), so it cannot take images";
            return Err(Failure::unsupported("messages", why.to_string()));
        }
        let inputs = ChatInputs {
            messages: &messages,
            tools: &tool_use.tools,
            tool_choice: tool_use.choice,
            allowed_tools: tool_use.allowed.as_deref(),
            parallel_tool_calls: tool_use.parallel,
            json_schema: match &held {
                Held::Schema(schema, _) => Some(schema),
                _ => None,
            },
            extract_reasoning: split,
            // The template gets enable_thinking where the engine or the request says (a request's own
            // value is among its variables, which come after); else the template's default holds.
            enable_thinking: thinking.or(self.thinking),
            variables: &variables,
        };
        let field = match &held {
            Held::Schema(_, field) => field,
            _ => "tools",
        };
        let prepared = session.prepare_chat(&inputs).map_err(|e| match &e {
            tenslib::Error::Grammar { .. } => unusable(field, &e),
            _ => failure(&e),
        })?;
        let mut generate = session.chat_request(&prepared).map_err(|e| unusable(field, &e))?;
        generate.sampling = Some(sampler(session.sampling(), &request.sampling));
        generate.max_tokens = request.limit().map(|n| n as usize);
        generate.reasoning_budget = reasoning_budget(request)?;
        generate.images = pictures;
        generate.stop.extend(request.stop.as_ref().map(|stop| stop.texts()).unwrap_or_default());
        // A grammar of the request's own holds the whole reply, from its first generated token.
        if let Held::Grammar(text) = &held {
            let grammar =
                Grammar::parse(text, Some(session.tokenizer())).map_err(|e| unusable("grammar", &grammar_error(&e)))?;
            (generate.grammar, generate.grammar_prefill, generate.grammar_triggers) =
                (Some(Arc::new(grammar)), String::new(), None);
        }
        let mut reply = Reply::default();
        let mut stream = ReplyStream::new(&prepared.format);
        let mut wrong = None;
        // What the reply gained, given on and gathered.
        let mut give = |deltas: Vec<Delta>, reply: &mut Reply| {
            for delta in deltas {
                let mut alive = true;
                if !delta.reasoning.is_empty() {
                    reply.reasoning.push_str(&delta.reasoning);
                    alive &= event(Piece::Reasoning(&delta.reasoning));
                }
                if !delta.content.is_empty() {
                    reply.content.push_str(&delta.content);
                    alive &= event(Piece::Answer(&delta.content));
                }
                if let Some(call) = delta.tool_call {
                    // A call keeps the id the model wrote when its format has one; otherwise it gets 32 random letters
                    // and digits (no `call_` prefix), the same in every piece of the stream.
                    let opening = if call.index == reply.tool_calls.len() {
                        let id = if call.id.is_empty() { call_id() } else { call.id.clone() };
                        reply.tool_calls.push(ToolCall::new(&id, &call.name, ""));
                        true
                    } else {
                        false
                    };
                    let Some(known) = reply.tool_calls.get_mut(call.index) else { continue };
                    if !call.name.is_empty() {
                        known.function.name = call.name.clone();
                    }
                    if let Value::String(arguments) = &mut known.function.arguments {
                        arguments.push_str(&call.arguments);
                    }
                    let opening =
                        (opening || !call.name.is_empty()).then(|| (known.id.clone(), known.function.name.clone()));
                    let opening = opening.as_ref().map(|(id, name)| (id.as_str(), name.as_str()));
                    alive &= event(Piece::ToolCall { index: call.index, opening, arguments: &call.arguments });
                }
                if !alive {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
        };
        let done = session
            .generate(&generate, cancel, |piece| match stream.feed(piece.as_bytes()) {
                Ok(deltas) => give(deltas, &mut reply),
                Err(error) => {
                    wrong.get_or_insert(error);
                    cancel.store(true, Ordering::Relaxed);
                }
            })
            .map_err(|e| failure(&e))?;
        if let Some(error) = wrong {
            return Err(Failure::server(error));
        }
        // The end: a reply the model ended is read as whole, one that was cut as far as it goes.
        let cut = matches!(done.finish, Finish::Length | Finish::Cancelled);
        let last = if cut { stream.feed(b"") } else { stream.finish(b"") };
        give(last.map_err(Failure::server)?, &mut reply);
        (reply.usage, reply.timings) = usage_and_timings(&done);
        // finish_reason is tool_calls when the final message has calls.
        reply.finish_reason = match finish_reason(done.finish) {
            Some(FinishReason::Stop) if !reply.tool_calls.is_empty() => Some(FinishReason::ToolCalls),
            reason => reason,
        };
        Ok(reply)
    }

    /// [`Backend::complete_while`]'s answer, which `cancel` stops as in [`Engine::answer_chat`].
    fn answer_completion(
        &self,
        request: &CompletionRequest,
        cancel: &AtomicBool,
        event: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Completed, Failure> {
        refuse_unsupported_completion(request)?;
        let input = match &request.prompt {
            // A plain text gets what the model's tokenizer adds to one (its start token), as llama.cpp's server adds.
            Prompt::Text(text) => Input::Text { text: text.clone(), add_special: true },
            Prompt::Tokens(tokens) => Input::Tokens(tokens.clone()),
            Prompt::Many(_) => {
                return Err(Failure::unsupported("prompt", "one prompt a request: a text, or token ids"));
            }
        };
        let held = held(&request.other, false)?;
        let mut session = self.session();
        // Another request may have had the session for long.
        if cancel.load(Ordering::Relaxed) {
            return Ok(Completed::default());
        }
        let mut generate = Request::new(input);
        generate.grammar = match &held {
            Held::Nothing => None,
            Held::Grammar(text) => Some(Arc::new(
                Grammar::parse(text, Some(session.tokenizer())).map_err(|e| unusable("grammar", &grammar_error(&e)))?,
            )),
            Held::Schema(schema, field) => {
                Some(Arc::new(Grammar::from_json_schema(schema).map_err(|e| unusable(field, &grammar_error(&e)))?.0))
            }
        };
        generate.sampling = Some(sampler(session.sampling(), &request.sampling));
        generate.max_tokens = request.limit().map(|n| n as usize);
        generate.stop = request.stop.as_ref().map(|stop| stop.texts()).unwrap_or_default();
        let done = session
            .generate(&generate, cancel, |piece| {
                if !piece.is_empty() && !event(piece) {
                    cancel.store(true, Ordering::Relaxed);
                }
            })
            .map_err(|e| failure(&e))?;
        let (usage, timings) = usage_and_timings(&done);
        Ok(Completed { finish_reason: finish_reason(done.finish), text: done.text, usage, timings })
    }
}

/// How often [`watched`] asks whether the answer is still wanted.
const LOOK_EVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// Does `work` while a thread asks `wanted` every [`LOOK_EVERY`], and sets `cancel` once it is false.
fn watched<R>(wanted: &(dyn Fn() -> bool + Sync), cancel: &AtomicBool, work: impl FnOnce() -> R) -> R {
    // The work has ended when `ended` is dropped, however it ends: the thread's wait then returns at once.
    let (ended, end) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            while end.recv_timeout(LOOK_EVERY) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                if !wanted() {
                    cancel.store(true, Ordering::Relaxed);
                    return;
                }
            }
        });
        let _ended = ended;
        work()
    })
}

impl Backend for Engine {
    fn models(&self) -> Vec<Model> {
        vec![self.model.clone()]
    }

    fn chat(&self, request: &ChatRequest, event: &mut dyn FnMut(Piece) -> bool) -> Result<Reply, Failure> {
        self.chat_while(request, &|| true, event)
    }

    fn chat_while(
        &self,
        request: &ChatRequest,
        wanted: &(dyn Fn() -> bool + Sync),
        event: &mut dyn FnMut(Piece) -> bool,
    ) -> Result<Reply, Failure> {
        let cancel = AtomicBool::new(false);
        watched(wanted, &cancel, || self.answer_chat(request, &cancel, event))
    }

    fn complete(&self, request: &CompletionRequest, event: &mut dyn FnMut(&str) -> bool) -> Result<Completed, Failure> {
        self.complete_while(request, &|| true, event)
    }

    fn complete_while(
        &self,
        request: &CompletionRequest,
        wanted: &(dyn Fn() -> bool + Sync),
        event: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Completed, Failure> {
        let cancel = AtomicBool::new(false);
        watched(wanted, &cancel, || self.answer_completion(request, &cancel, event))
    }

    fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse, Failure> {
        if !self.embeddings {
            return Err(crate::backend::no_embeddings());
        }
        crate::embedder::answer(&mut *self.session(), &self.model.id, request)
    }

    fn rerank(&self, request: &RerankRequest) -> Result<RerankAnswer, Failure> {
        if !self.reranking {
            return Err(crate::backend::no_reranking());
        }
        crate::embedder::rerank_answer(&mut *self.session(), request)
    }

    /// The model, where it runs and its memory. While a request has the session, what was last known of it, with
    /// `"busy": true`: a look at the server does not wait for a generation to end.
    fn info(&self) -> Value {
        let session = match self.session.try_lock() {
            Ok(session) => Some(session),
            // A panic in an earlier request left the session as it was: it is still read.
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        let busy = session.is_none();
        let mut known = self.known.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut session) = session {
            *known = describe(&mut session, &self.model.id);
        }
        let mut info = known.clone();
        info["busy"] = json!(busy);
        info
    }
}

/// What the engine says of its model, `id`, and of `session`: the model's shape, where it runs, its context and
/// memory.
fn describe(session: &mut Session, id: &str) -> Value {
    let memory = session.memory();
    let c = session.model().config();
    let model_memory = |m: &tenslib::session::ModelMemory| {
        json!({
            "weights_gpu": m.weights_gpu, "weights_cpu": m.weights_cpu, "weights_streamed": m.weights_streamed,
            "cache": m.cache, "cache_on_gpu": m.cache_on_gpu,
        })
    };
    json!({
        "model": id,
        "architecture": c.arch.name(),
        "layers": c.n_layer,
        "width": c.n_embd,
        "vocabulary": c.n_vocab,
        "context": session.n_ctx(),
        "context_trained": c.n_ctx_train,
        "context_used": session.n_cached(),
        "device": session.device(),
        "mode": match session.model().precision() {
            tenslib::model::Precision::Exact => "exact",
            tenslib::model::Precision::Fast => "fast",
        },
        "warnings": session.warnings(),
        "plan": session.plan().map(|plan| plan.to_string()),
        "memory": {
            "model": model_memory(&memory.model),
            "draft": memory.draft.as_ref().map(model_memory),
            "gpu": memory.gpu.as_ref().map(|g| json!({
                "device": g.device.to_string(), "name": g.name, "lasting": g.lasting, "held": g.held,
                "pools": g.pools, "total": g.total, "free": g.free,
            })),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The watching ends with the work, whether it returns or panics, and cancels it once the answer is not wanted.
    #[test]
    fn work_nobody_wants_is_cancelled() {
        let cancel = AtomicBool::new(false);
        assert_eq!(watched(&|| true, &cancel, || 7), 7);
        assert!(!cancel.load(Ordering::Relaxed));
        let start = std::time::Instant::now();
        watched(&|| false, &cancel, || {
            while !cancel.load(Ordering::Relaxed) && start.elapsed().as_secs() < 10 {
                std::thread::yield_now();
            }
        });
        assert!(cancel.load(Ordering::Relaxed) && start.elapsed().as_secs() < 5);
        let panicked = std::panic::catch_unwind(|| watched(&|| true, &AtomicBool::new(false), || panic!("as asked")));
        assert!(panicked.is_err());
    }

    fn request(json: &str) -> ChatRequest {
        serde_json::from_str(json).unwrap()
    }

    /// Messages become what a chat template reads: roles kept, text parts joined, reasoning, tool calls and a
    /// tool's call id carried; an image that is no base64 data: URL, a part of another kind, and a role that is
    /// none, are refused with the field at fault.
    #[test]
    fn messages_are_converted_or_refused() {
        let r = request(
            r#"{"messages": [{"role": "developer", "content": "Be brief."},
                             {"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]},
                             {"role": "assistant", "content": "Hello.", "reasoning_content": "Greet."},
                             {"role": "assistant", "content": null, "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]},
                             {"role": "tool", "tool_call_id": "c1", "content": "2"}]}"#,
        );
        let (m, pictures) = messages(&r).unwrap();
        assert!(pictures.is_empty());
        assert_eq!(m[0], json!({"role": "developer", "content": "Be brief."}));
        assert_eq!(m[1]["content"], "Hi there");
        assert_eq!(m[2], json!({"role": "assistant", "content": "Hello.", "reasoning_content": "Greet."}));
        assert_eq!(
            m[3],
            json!({"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]})
        );
        assert_eq!(m[4], json!({"role": "tool", "content": "2", "tool_call_id": "c1"}));

        for (json, param, says) in [
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]}"#,
                "messages[0]",
                "base64",
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]}"#,
                "messages[0]",
                "not fetched",
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}]}]}"#,
                "messages[0]",
                "neither text nor an image",
            ),
            (r#"{"messages": [{"role": "wizard", "content": "a"}]}"#, "messages[0]", "wizard"),
        ] {
            let failure = messages(&request(json)).unwrap_err();
            assert_eq!((failure.status, failure.error.param.as_deref()), (400, Some(param)));
            assert!(failure.error.message.contains(says), "{}", failure.error.message);
        }
    }

    /// A message with an image keeps its parts: the text as it is, the image as a part the template reads as a
    /// picture's place, and the picture itself beside the messages (here a PNG of one red pixel).
    #[test]
    fn an_image_part_becomes_a_picture() {
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP4z8AAAAMBAQD3A0FDAAAAAElFTkSuQmCC";
        let json = format!(
            r#"{{"messages": [{{"role": "user", "content": [
                {{"type": "image_url", "image_url": {{"url": "data:image/png;base64,{png}"}}}},
                {{"type": "text", "text": "What is this?"}}]}}]}}"#
        );
        let (m, pictures) = messages(&request(&json)).unwrap();
        assert_eq!(m[0]["content"], json!([{"type": "image"}, {"type": "text", "text": "What is this?"}]));
        assert_eq!(pictures.len(), 1);
        assert_eq!((pictures[0].width(), pictures[0].height(), pictures[0].rgb()), (1, 1, &[255u8, 0, 0][..]));
        assert_eq!(base64("aGk=").as_deref(), Some(&b"hi"[..]));
        assert_eq!(base64("a GkK\n").as_deref(), Some(&b"hi\n"[..]));
        assert_eq!(base64("a-b"), None);
    }

    /// What a request says of its tools: the choice as one of three words (auto when left out), a function's
    /// name (then required of it) or `allowed_tools`; a name that is no tool's and the older `functions` refused;
    /// an id of 32 letters and digits for a call that has none.
    #[test]
    fn tools_and_the_choice_are_read() {
        let tools = r#"[{"type": "function", "function": {"name": "f"}}]"#;
        let read = |rest: &str| tool_use(&request(&format!(r#"{{"messages": [], "tools": {tools}{rest}}}"#)));
        let plain = read("").unwrap();
        assert_eq!(plain.tools[0]["function"]["name"], "f");
        assert_eq!(
            (plain.choice, plain.allowed.as_deref(), plain.parallel, plain.calls()),
            (ToolChoice::Auto, None, None, true)
        );
        let none = read(r#", "tool_choice": "none""#).unwrap();
        assert_eq!((none.choice, none.calls()), (ToolChoice::None, false));
        let required = read(r#", "tool_choice": "required", "parallel_tool_calls": false"#).unwrap();
        assert_eq!((required.choice, required.parallel), (ToolChoice::Required, Some(false)));
        let named = read(r#", "tool_choice": {"type": "function", "function": {"name": "f"}}"#).unwrap();
        assert_eq!((named.choice, named.allowed), (ToolChoice::Required, Some(vec!["f".to_string()])));
        let allowed = read(
            r#", "tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "f"}}]}}"#,
        )
        .unwrap();
        assert_eq!((allowed.choice, allowed.allowed), (ToolChoice::Auto, Some(vec!["f".to_string()])));
        // "an empty list: 'none' for auto, an error for required".
        let empty =
            read(r#", "tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}}"#);
        assert_eq!(empty.unwrap().choice, ToolChoice::None);
        let without = tool_use(&request(r#"{"messages": []}"#)).unwrap();
        assert!(without.tools.is_null() && !without.calls());
        for (rest, param) in [
            (r#", "tool_choice": "any""#, "tool_choice"),
            (r#", "tool_choice": {"type": "function", "function": {"name": "g"}}"#, "tool_choice"),
            (r#", "tool_choice": {"name": "f"}"#, "tool_choice"),
            (
                r#", "tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": []}}"#,
                "tool_choice",
            ),
            (r#", "functions": [{"name": "f"}]"#, "functions"),
        ] {
            let refused = read(rest).unwrap_err();
            assert_eq!((refused.status, refused.error.param.as_deref()), (400, Some(param)), "{rest}");
        }
        assert_eq!(
            tool_use(&request(r#"{"messages": [], "tools": {}}"#)).unwrap_err().error.param.as_deref(),
            Some("tools")
        );
        let (one, other) = (call_id(), call_id());
        assert!(one.len() == 32 && one.chars().all(|c| c.is_ascii_alphanumeric()) && one != other, "{one} {other}");
    }

    /// What holds a reply: llama.cpp's fields and OpenAI's response_format, an empty schema as any object; both
    /// a grammar and a schema, or a format of no known type, are refused.
    #[test]
    fn a_reply_is_held_to_a_grammar_or_a_schema() {
        let held = |json: &str, chat: bool| {
            let other: tensapi::common::Other = serde_json::from_str(json).unwrap();
            held(&other, chat)
        };
        let schema = json!({"type": "object", "properties": {"b": {}, "a": {}}});
        let any_object = json!({"type": "object"});
        assert_eq!(held("{}", true).unwrap(), Held::Nothing);
        assert_eq!(held(r#"{"response_format": {"type": "text"}, "grammar": null}"#, true).unwrap(), Held::Nothing);
        assert_eq!(held(r#"{"grammar": "root ::= \"a\""}"#, false).unwrap(), Held::Grammar("root ::= \"a\"".into()));
        let direct = format!(r#"{{"json_schema": {schema}}}"#);
        assert_eq!(held(&direct, false).unwrap(), Held::Schema(schema.clone(), "json_schema"));
        let wrapped = format!(
            r#"{{"response_format": {{"type": "json_schema", "json_schema": {{"name": "x", "schema": {schema}}}}}}}"#
        );
        assert_eq!(held(&wrapped, true).unwrap(), Held::Schema(schema.clone(), "response_format"));
        // The schema's keys stay in the order they were written: its properties are generated in that order.
        let Held::Schema(kept, _) = held(&wrapped, true).unwrap() else { unreachable!() };
        assert_eq!(kept["properties"].as_object().unwrap().keys().collect::<Vec<_>>(), ["b", "a"]);
        let object = r#"{"response_format": {"type": "json_object"}}"#;
        assert_eq!(held(object, true).unwrap(), Held::Schema(any_object.clone(), "response_format"));
        assert_eq!(held(r#"{"json_schema": {}}"#, true).unwrap(), Held::Schema(any_object, "json_schema"));
        let with_schema = format!(r#"{{"response_format": {{"type": "json_object", "schema": {schema}}}}}"#);
        assert_eq!(held(&with_schema, true).unwrap(), Held::Schema(schema.clone(), "response_format"));
        // A plain completion has no response_format: it is passed over there, as other fields of the chat API are.
        assert_eq!(held(object, false).unwrap(), Held::Nothing);
        // And with both a grammar and a schema it uses the grammar, where a chat refuses.
        let both = r#"{"grammar": "root ::= \"a\"", "json_schema": {}}"#;
        assert_eq!(held(both, false).unwrap(), Held::Grammar("root ::= \"a\"".into()));
        for (json, param) in [
            (r#"{"grammar": "root ::= \"a\"", "json_schema": {}}"#, "grammar"),
            (r#"{"grammar": "root ::= \"a\"", "response_format": {"type": "json_object"}}"#, "grammar"),
            (r#"{"response_format": {"type": "xml"}}"#, "response_format"),
            (r#"{"grammar": 3}"#, "grammar"),
        ] {
            let refused = held(json, true).unwrap_err();
            assert_eq!((refused.status, refused.error.param.as_deref()), (400, Some(param)), "{json}");
        }
    }

    /// What would change the answer's meaning is refused; what is harmless, or empty, is passed over.
    #[test]
    fn requests_this_engine_cannot_honour_are_refused() {
        for (json, param) in
            [(r#"{"messages": [], "n": 2}"#, "n"), (r#"{"messages": [], "logprobs": true}"#, "logprobs")]
        {
            assert_eq!(refuse_unsupported(&request(json)).unwrap_err().error.param.as_deref(), Some(param), "{json}");
        }
        let fine = r#"{"messages": [], "tools": [], "tool_choice": null, "response_format": {"type": "text"}, "n": 1,
                       "logprobs": false, "user": "u", "metadata": {"a": "b"}, "cache_prompt": false}"#;
        assert!(refuse_unsupported(&request(fine)).is_ok());
        // The request's own rules: top_logprobs alone, and a message that needs content.
        let alone = refuse_unsupported(&request(r#"{"messages": [], "top_logprobs": 2}"#)).unwrap_err();
        assert_eq!(alone.error.param.as_deref(), Some("top_logprobs"));
        let empty =
            refuse_unsupported(&request(r#"{"messages": [{"role": "user"}, {"role": "assistant"}]}"#)).unwrap_err();
        assert_eq!((empty.status, empty.error.param.as_deref()), (400, Some("messages[0]")));

        // A plain completion: what would change the answer is refused (llama.cpp's server ignores it).
        let completion = |json: &str| refuse_unsupported_completion(&serde_json::from_str(json).unwrap());
        for (json, param) in [
            (r#"{"prompt": "a", "echo": true}"#, "echo"),
            (r#"{"prompt": "a", "best_of": 3}"#, "best_of"),
            (r#"{"prompt": "a", "suffix": " end"}"#, "suffix"),
            (r#"{"prompt": "a", "n": 2}"#, "n"),
            (r#"{"prompt": "a", "logprobs": 2}"#, "logprobs"),
        ] {
            let refused = completion(json).unwrap_err();
            assert_eq!(
                (refused.status, refused.error.kind.as_str(), refused.error.param.as_deref()),
                (400, "invalid_request_error", Some(param))
            );
        }
        assert!(
            completion(
                r#"{"prompt": "a", "echo": false, "best_of": 1, "suffix": null, "n": 1, "logprobs": 0, "user": "u"}"#
            )
            .is_ok()
        );

        // Variables for the template are an object; reasoning_effort is one of them, but for none, which
        // turns thinking off.
        let variables = |json: &str| template_variables(&request(json));
        let (given, thinking) =
            variables(r#"{"messages": [], "chat_template_kwargs": {"enable_thinking": false}}"#).unwrap();
        assert_eq!((&given["enable_thinking"], thinking), (&json!(false), Some(false)));
        assert!(variables(r#"{"messages": []}"#).unwrap().0.is_empty());
        assert!(variables(r#"{"messages": [], "chat_template_kwargs": [1]}"#).is_err());
        assert!(variables(r#"{"messages": [], "chat_template_kwargs": {"enable_thinking": "false"}}"#).is_err());
        // A budget for the reasoning: a number of tokens, -1 for none.
        let budget = |json: &str| reasoning_budget(&request(json));
        assert_eq!(budget(r#"{"messages": [], "reasoning_budget_tokens": 64}"#).unwrap(), Some(64));
        assert_eq!(budget(r#"{"messages": [], "thinking_budget_tokens": 0}"#).unwrap(), Some(0));
        assert_eq!(budget(r#"{"messages": [], "reasoning_budget_tokens": -1}"#).unwrap(), None);
        assert_eq!(budget(r#"{"messages": []}"#).unwrap(), None);
        assert_eq!(
            budget(r#"{"messages": [], "reasoning_budget_tokens": "few"}"#).unwrap_err().error.param.as_deref(),
            Some("reasoning_budget_tokens")
        );
        let (given, thinking) = variables(r#"{"messages": [], "reasoning_effort": "low"}"#).unwrap();
        assert_eq!((&given["reasoning_effort"], thinking), (&json!("low"), None));
        let (given, thinking) = variables(r#"{"messages": [], "reasoning_effort": "off"}"#).unwrap();
        assert_eq!((given.get("reasoning_effort"), thinking), (None, Some(false)));
        let none =
            r#"{"messages": [], "reasoning_effort": "none", "chat_template_kwargs": {"reasoning_effort": "high"}}"#;
        let (given, thinking) = variables(none).unwrap();
        assert_eq!((given.get("reasoning_effort"), thinking), (None, Some(false)));

        // A full context has llama.cpp's error type; another refusal is the request's, the rest the server's.
        let unsupported =
            |detail: &str| tenslib::Error::Unsupported { path: Default::default(), detail: detail.into() };
        let full = failure(&unsupported("the context is full (8192 tokens); start a new conversation or raise --ctx"));
        assert_eq!((full.status, full.error.kind.as_str()), (400, "exceed_context_size_error"));
        assert_eq!(failure(&unsupported("the prompt is empty")).error.kind, "invalid_request_error");
    }

    /// A request's sampler: the session's settings but for the fields the request gives; a seed given is kept, one
    /// left out or negative is drawn.
    #[test]
    fn a_requests_sampler_starts_from_the_sessions() {
        let mut base = SamplerParams::default();
        (base.temperature, base.top_k, base.seed) = (0.6, 20, 1);
        let asked: Sampling = serde_json::from_str(
            r#"{"temperature": 0, "top_p": 0.5, "seed": 42, "min_p": 0.1, "typical_p": 0.9, "repeat_penalty": 1.2,
                "repeat_last_n": 32, "presence_penalty": 0.3, "frequency_penalty": 0.4, "mirostat": 2,
                "mirostat_tau": 4.0, "mirostat_eta": 0.2}"#,
        )
        .unwrap();
        let p = sampler(&base, &asked);
        assert_eq!((p.temperature, p.top_p, p.seed, p.top_k), (0.0, 0.5, 42, 20));
        assert_eq!((p.min_p, p.typ_p, p.penalty_repeat, p.penalty_last_n), (0.1, 0.9, 1.2, 32));
        assert_eq!(
            (p.penalty_presence, p.penalty_frequency, p.mirostat, p.mirostat_tau, p.mirostat_eta),
            (0.3, 0.4, 2, 4.0, 0.2)
        );
        // Out of range: brought in.
        let odd = sampler(&base, &Sampling { temperature: Some(-1.0), top_p: Some(1.5), ..Sampling::default() });
        assert_eq!((odd.temperature, odd.top_p), (0.0, 1.0));
        let unset = sampler(&base, &Sampling::default());
        assert_eq!((unset.temperature, unset.top_k), (0.6, 20));
        assert_ne!(sampler(&base, &Sampling { seed: Some(-1), ..Sampling::default() }).seed, u64::MAX);
    }

    #[test]
    fn a_generations_end_has_its_api_name() {
        assert_eq!(finish_reason(Finish::Stop), Some(FinishReason::Stop));
        assert_eq!(finish_reason(Finish::StopText(1)), Some(FinishReason::Stop));
        assert_eq!(finish_reason(Finish::Length), Some(FinishReason::Length));
        assert_eq!(finish_reason(Finish::Cancelled), None);
    }
}
