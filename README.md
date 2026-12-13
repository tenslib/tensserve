# tensserve

An OpenAI-compatible model server, as a Rust library: a small HTTP server that answers the API OpenAI's services
speak from a model run by [tenslib](https://github.com/tenslib/tenslib), so that programs written for that API
(OpenAI's own libraries, chat front ends, editors, scripts with `curl`) can use a model on this machine. It is the
server behind `tensrun serve`, and another program can embed it the same way.

To run a server without writing any code, use [tensrun](https://github.com/goldnode/tensrun): `pip install tensrun`
(or `npm install -g tensrun`, or `cargo install tensrun`), then `tensrun serve`. It is this library with a command
line: it finds and downloads models, keeps several loaded, and serves them over the same API.

Part of the tens libraries: [the map](https://github.com/tenslib/tenslib#the-tens-libraries) (tenslib's README, "The
tens libraries") shows how they fit together.

- **Endpoints:** `POST /v1/chat/completions` and `POST /v1/completions`, whole or streamed (server-sent events),
  `POST /v1/embeddings` for a model made for embeddings (`Engine::embeddings(true)`; 501 otherwise, saying the
  server was not started to make them; `EmbeddingEngine` serves a model that makes embeddings only, a BERT
  encoder), `POST /v1/rerank` (Jina's and TEI's forms; `Engine::reranking(true)` or
  `EmbeddingEngine::reranking(true)`, else 501), `GET /v1/models`, `GET /health`; and `GET /tensrun/v1/info` (the
  model, where it runs, its memory; while a generation runs, what was last known, marked `"busy": true`).
- **Reasoning apart from the answer:** a reply's reasoning (`<think>` blocks, gpt-oss's analysis channel) comes in
  `reasoning_content`, the answer in `content`, as other local servers give them.
- **The cache carries over:** the next turn of a conversation reuses the results of the one before; `usage` says
  how many prompt tokens came from the cache.
- **A client that leaves stops its generation:** at once for a streamed answer, within 16 pieces for a whole one.
  A client that stops reading is taken as gone after a minute.
- **Says what it is, where told:** `Options::server` names the server in every answer's `Server` header and in
  `/tensrun/v1/info` (`tensrun serve` gives `tensrun/<version> (goldnode)`); without it no `Server` header is sent.
- **Safe by default:** it listens only where the program says (the examples: this machine's own address, or a Unix
  socket only its user can open) and can require an API key. On a loopback address it refuses (403) a request
  whose `Host` or `Origin` header names another site, so web pages of other sites cannot call it; it sends no
  cross-origin headers. The key and that check are made before a request's body is read; a request must arrive
  within a minute, and at most `Options::max_connections` connections are handled at once (one more gets a 503).
- **Small:** no async runtime; a thread per connection and an HTTP side written for the purpose.
- **The same replies as the library:** in tenslib's exact mode a request's reply is the same bits as the same
  request made in-process, on any device.
- **Tool calling:** a request's `tools` reach the model through its own chat template, and its calls come back as
  `tool_calls`, whole or streamed, in each model family's own form (Qwen, Llama, Gemma 4, gpt-oss, LFM2, Granite,
  Mistral, DeepSeek, K2 Horizon, Ling, Kimi and the many whose form is read from the template itself).
- **Structured output:** a reply held to a JSON schema (`response_format`) or to a grammar, as below.

Several models: an `Engine` serves one; a program serves many with a `Backend` of its own that routes each request
to an engine by its `model` (`tensrun serve` loads each model a request names, keeping several in memory where they
fit). Not yet: log probabilities, several requests computed together. A request that asks for log probabilities is
refused with a message saying so, rather than answered as if it had not asked.

## Using it

```toml
[dependencies]
tensserve = { version = "0.1", features = ["cuda"] }
tenslib = { version = "0.1", features = ["cuda"] }
```

```rust no_run
use std::path::Path;
use std::sync::Arc;

use tenslib::session::{Session, SessionOptions};
use tensserve::{Engine, Listener, Options, Server};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let session = Session::open(Path::new("model.gguf"), SessionOptions::default())?;
    let server = Server::new(Arc::new(Engine::new(session, "my-model")), Options::default());
    // Or Listener::unix(Path::new("/run/user/1000/model.sock")), for this user only.
    server.serve(Listener::tcp("127.0.0.1:8080")?)?;
    Ok(())
}
```

```bash
cargo run --release --features cuda --example serve -- model.gguf 8080
curl http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Why is the sky blue?"}],"stream":true}'
```

With OpenAI's Python library: `OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")`.

`Options` sets an API key (`api_key`; an empty key refuses every request but `/health`), an idle time after which
`serve` returns (`idle_exit`), the largest request body (`max_body`), whether `POST /tensrun/v1/stop` stops the
server (`allow_stop`), the name sent in the `Server` header (`server`), and how many connections are handled at
once (`max_connections`). `Server::stopper()` gives a flag that stops the server from another thread. A program
that wants the HTTP side with something else behind it (several engines, a stand-in for tests) implements
`Backend`.

## Requests

- **Read:** `messages` (text, or parts that are all text; an assistant's `tool_calls` and the `tool` messages that
  answer them), `max_tokens` / `max_completion_tokens` / `n_predict`, `stop`, `stream`,
  `stream_options.include_usage`, `temperature`, `top_p`, `seed`, `presence_penalty`, `frequency_penalty`, and
  the samplers local servers add: `top_k`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `mirostat`,
  `mirostat_tau`, `mirostat_eta`. A sampler setting left out is the session's: the model file's recommendation, or
  what the program chose. A request with no `seed` draws one.
- **Tools:**
  - `tools` (OpenAI's function objects) with `tool_choice` `auto` (the default), `none`, `required`, or one function
    by name (`{"type": "function", "function": {"name": ...}}`), which the model then must call; and
    `parallel_tool_calls` (left out: what the model's template can write).
  - The reply's calls are in `message.tool_calls`, each with an `id`, the function's `name` and its `arguments` as
    JSON text that fits the tool's parameters; the finish reason is then `tool_calls`. In a stream a call opens
    with its index, id and name, and its arguments follow in pieces.
  - With `auto` the model is free until it starts a call, and from there is held to a call that fits a tool (a
    grammar that wakes at the call's first marker). With `required` or a named function it is held from the
    start. A few families let text come before a required call (LFM2): a model that keeps writing reaches the
    token limit without calling.
  - The next request carries the call and its result back: the assistant message with its `tool_calls`, then a
    `tool` message with `tool_call_id` and the result as `content`.
  - A model whose chat template has no place for tools (many small models' files) is served all the same, in a
    generic form: the tools are written into the system message, and the reply is held to a small JSON envelope
    that is either a call or the answer, which the server takes apart. The request and the answer look the same
    to the client.
  - A `grammar` together with tools is refused.
- **Pictures:** an `image_url` part of a user message, as a `data:` URL holding a PNG or JPEG file in base64
  (`data:image/png;base64,...`), for a model started with its projector file (`Session`'s `projector` option;
  `tensrun serve --mmproj`). An address to fetch an image from is refused: the server opens nothing a request
  points at. The models whose projector tenslib reads: Qwen 3.5, Qwen3-VL, Qwen2.5-VL and Gemma 4.
- **Held to a form:**
  - `response_format` of a chat: `{"type": "json_schema", "json_schema": {"schema": ...}}` gives an answer that is
    JSON fitting the schema, with its properties in the schema's order; `{"type": "json_object"}` gives any JSON
    object. A model that reasons still reasons first (`reasoning_content`); `content` is the JSON alone. Given
    with tools that may be called, a response format (or the `json_schema` field) is refused; with `tool_choice`
    `none` the schema holds the reply.
  - The `json_schema` field (a schema) and `grammar` (a grammar in GBNF), on chats and plain completions. A grammar
    holds the whole reply from its first token. Given both, a chat refuses the request and a plain completion uses
    the grammar.
  - The schema keywords read: types, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `$ref` within the
    schema, `properties`, `required`, `additionalProperties`, `items`, `prefixItems`, item and length counts,
    `pattern` (anchored with `^` and `$`), the formats `date`, `time`, `date-time` and `uuid`, integer bounds.
    Others are passed over. A schema that cannot be read is refused.
  - A reply stopped by `max_tokens` can end before the JSON does.
- **Answers add** `timings` (tokens and milliseconds of the prompt and of the generation, tokens from the
  cache) beside OpenAI's `usage`.

## Compatibility

The endpoints and the shapes of answers, errors and streams are OpenAI's, as its published API description has them
(github.com/openai/openai-openapi), through [tensapi](https://github.com/tenslib/tensapi)'s types. What local model
servers add to that API is taken as llama.cpp's server takes it, since that is what clients written for local models
send: `n_predict`, `chat_template_kwargs` (for example `{"enable_thinking": false}`), `reasoning_effort` (given to the
template; `"none"` turns thinking off), `reasoning_budget_tokens` (the model's reasoning is ended after so many
tokens), `reasoning_format: "none"`, `json_schema`, `grammar` and the extra samplers; and answers carry
`reasoning_content` and `timings` beside OpenAI's members. Where the two differ, an answer has OpenAI's shape: an error
has `param` and `code`; a stream's chunks say `usage: null` until the last when the usage was asked for.

Where this server answers otherwise than that one: whether a model reasons when a request does not say is the choice
of its chat template (that server asks every model to reason unless told otherwise; `chat_template_kwargs:
{"enable_thinking": true}` in a request, or `Engine::thinking`, gives that); a `tool_choice` naming a function forces
that call, as OpenAI defines it, where that server takes it as `auto`; tools work for a chat template that has no
place for them, through the generic form above, and a template that renders calls but never shows the tools gets them
listed in its system message; and what this server cannot do it refuses with `invalid_request_error` rather than
ignoring: for a plain completion `echo`, `best_of` and `suffix`. `usage.completion_tokens` counts the token that ends
the model's turn, as that server's does.

A structured reply stands in each family's own form: most allow a ` ```json ` fence around the JSON, which is left out
of `content`; Gemma 4 requires it; LFM2 and Qwen3.5 take bare JSON only.

## Working on it

```bash
make check      # fmt, clippy (without GPU support and with it), docs, tests
```

The tests put a stand-in in the model's place and talk to the server over a TCP port and a Unix socket of the
machine itself. It needs Rust 1.99 or later. The comment standard is in [COMMENTING.md](COMMENTING.md).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
