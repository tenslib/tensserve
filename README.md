# tensserve

A model server you can put inside your own Rust program. It speaks the same API as OpenAI's services, so anything written for that
(chat apps, editors, OpenAI's own libraries, `curl`) can use a model on your own computer. The model is run by
[tenslib](https://github.com/tenslib/tenslib).

**Just want a server?** Use [tensrun](https://github.com/goldnode/tensrun) and type `tensrun serve`. It's this library with a command
line. It also finds and downloads models for you, and keeps several loaded.

It's one of the [tenslib](https://github.com/tenslib) libraries, a spare time project I started to learn how language models work.
It works on its own too.

- **Chat and plain completions,** whole or streamed.
- **Tools, JSON answers and pictures.**
- **Embeddings and reranking,** with models made for them.
- **Thinking kept apart from the answer,** in `reasoning_content`.
- **Quick follow-ups:** the next turn of a conversation doesn't read the whole thing again.
- **Stops when you leave:** if a program closes the connection, the model stops working for it, even if it's still reading a long
  prompt. For a reply that's being written, that's straight away if it's streamed, and within 16 pieces if not. A program that stops
  reading is given a minute.
- **Small:** no async, just a thread for each connection.

Each `Engine` has one model, and answers one request at a time. To serve several models, write a `Backend` that sends each request to
the right engine (`tensrun serve` does this). Log probabilities aren't supported yet, and a request that asks for them is told so.

## Using it

```toml
[dependencies]
tensserve = { version = "0.5", features = ["cuda"] }
tenslib = { version = "0.6", features = ["cuda"] }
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

There's an example to try it with:

```bash
cargo run --release --features cuda --example serve -- model.gguf 8080
curl http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Why is the sky blue?"}],"stream":true}'
```

With OpenAI's Python library, that's `OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")`.

These are in `Options`:

| Option | What it does |
|---|---|
| `api_key` | asks for this key. An empty one refuses everything but `/health` |
| `idle_exit` | stops the server when nobody has used it for this long |
| `max_body` | the largest request it takes |
| `max_connections` | how many connections at once. One more gets a 503 |
| `allow_stop` | lets `POST /tensrun/v1/stop` stop the server |
| `chat_page` | serves a page to chat with the model in a browser, at `/`. It loads nothing from elsewhere, and keeps the chat in the open tab only |
| `server` | the name to give in the `Server` header and in `/tensrun/v1/info`. No header is sent without it |

`Server::stopper()` gives you a flag that stops it from another thread. If you want the HTTP part with something else behind it, write
your own `Backend`.

## Who can reach it

It only listens where you tell it to. On your own computer's address (127.0.0.1), it refuses requests that come from other websites, so a
page open in your browser can't use your model. The key and that check come before the rest of a request is read, and a request has a
minute to arrive.

Other people with an account on the same computer can still connect. Set a key, or use a Unix socket that only you can open, if that
matters.

## The addresses

| Address | What it's for |
|---|---|
| `POST /v1/chat/completions` | chat |
| `POST /v1/completions` | plain text to carry on from |
| `POST /v1/embeddings` | embeddings: turn on with `Engine::embeddings(true)`, or use `EmbeddingEngine` for a BERT-style model that does nothing else |
| `POST /v1/rerank` | reranking, in Jina's and TEI's forms: turn on with `reranking(true)` on either engine |
| `GET /v1/models` | the list of models |
| `GET /health` | is it up? |
| `GET /` | the chat page, if you turned it on. It's sent without the key, and asks for it |
| `GET /tensrun/v1/info` | the model, where it's running, and its memory. While it's writing a reply you get the last known figures, with `"busy": true` |

Embeddings and reranking answer 501 if you haven't turned them on.

## What a request can say

**The usual:** `messages`, `max_tokens` (or `max_completion_tokens`, or `n_predict`), `stop`, `stream`, `stream_options.include_usage`,
`temperature`, `top_p`, `seed`, `presence_penalty` and `frequency_penalty`.

**What local servers add:** `top_k`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `mirostat`, `mirostat_tau` and
`mirostat_eta`.

For sampling settings a request leaves out, it uses the session's: what the model's file recommends, or what your program chose. With no
`seed`, each reply is different.

Answers have OpenAI's `usage`, which includes how many tokens didn't need reading again. There's also `timings`, with the tokens and
milliseconds for the prompt and the reply.

### Tools

`tools`, `tool_choice` (`auto`, `none`, `required`, or one function by name) and `parallel_tool_calls` work as they do with OpenAI. Calls
come back in `tool_calls`, and you send the result in a `tool` message.

- With `auto`, the model can write what it likes until it starts a call. From there it's held to one that fits the tool.
- With `required` or a named function, it's held to a call from the start. A few models (LFM2) can write some text first, and one that
  keeps going can reach the token limit without calling anything.
- It works with the formats of Qwen, Llama, Gemma 4, gpt-oss, LFM2, Granite, Mistral, DeepSeek, K2 Horizon, Ling, Kimi and many more, as
  most are learned from the model's own template.
- Many small models have no place for tools in their template. They're told about them in the system message and answer in a simple JSON
  form, which the server unpacks. It looks the same to your program.
- You can't use `grammar` and tools together.

### Pictures

Send one as an `image_url` part with the picture inside it (`data:image/png;base64,...`), as PNG or JPEG. The server won't fetch a
picture from an address, because it never opens anything a request points to.

The model needs to have been loaded with its projector file (the `projector` option of `Session`). It works with Qwen4-35B-A3B, NemoChonk Nano, Qwen 3.5, Qwen3-VL,
Qwen2.5-VL and Gemma 4.

### JSON and other formats

- `response_format` with `json_schema` gives JSON that fits your schema, with its properties in the same order. With `json_object` you get
  any JSON object. A model that thinks first still does, and `content` is only the JSON.
- `json_schema` (a schema) and `grammar` (in GBNF) are fields of their own that local servers use. They work for chat and plain
  completions. Don't send both: a chat refuses that, and a plain completion uses the grammar.
- You can't use a schema with tools the model may call. It's fine if `tool_choice` is `none`.
- It understands types, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `$ref` inside the schema, `properties`, `required`,
  `additionalProperties`, `items`, `prefixItems`, item and length counts, `pattern` (with `^` and `$`), the formats `date`, `time`,
  `date-time` and `uuid`, and limits on integers. It skips anything else, and refuses a schema it can't read.
- A reply cut short by `max_tokens` can stop halfway through its JSON.

## Compared with other servers

The addresses, answers, errors and streams follow OpenAI's published description (github.com/openai/openai-openapi), using
[tensapi](https://github.com/tenslib/tensapi)'s types. An error always has `param` and `code`. If you ask for the usage in a stream, every
chunk says `usage: null` until the last.

For what local servers add, it follows llama.cpp's server, as that's what most programs expect. That includes `chat_template_kwargs`
(such as `{"enable_thinking": false}`), `reasoning_effort` (`"none"` turns thinking off), `reasoning_budget_tokens` (stops the thinking
after so many tokens) and `reasoning_format: "none"`.

It does a few things differently from that server:

- **Thinking:** if a request doesn't say, the model's template decides. llama.cpp's server asks every model to think. To get that here, use
  `chat_template_kwargs: {"enable_thinking": true}` or `Engine::thinking`.
- **`tool_choice` with a function's name** makes the model call that one, as OpenAI says it should. There it means `auto`.
- **Tools** work even if the model's template has no place for them. If a template can write calls but never lists the tools, they're
  listed in the system message.
- **What it can't do, it refuses** instead of ignoring: `echo`, `best_of` and `suffix` for plain completions.

`usage.completion_tokens` counts the token that ends the reply, the same as there.

Most models may put a ` ```json ` fence round a JSON answer, and it's left out of `content`. Gemma 4 always does, and LFM2 and Qwen3.5
never do.

In tenslib's exact mode, a reply from the server is the same, bit for bit, as asking the library directly.

## Working on it

`make check` runs everything: formatting, clippy, docs and tests. You need Rust 1.99 or later. How comments are written is in
[COMMENTING.md](COMMENTING.md). The tests use a stand-in for the model, and talk to the server on your own computer.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
