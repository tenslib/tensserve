# Changelog

## 0.5.1

- **A refused request's answer always arrives.** A request with a wrong or missing API key, or one too large, is answered before its body is read, and the
  connection was then closed with the body unread: a client still sending it, and on Windows often one that had finished, saw a broken connection in
  place of the 401 or 413.

## 0.5.0

- **A page to chat with the model in a browser**, at the server's own address: `Options::chat_page` (off unless set). It
  shows thinking folded away, takes pictures, and can stop a reply or try again. It loads nothing from elsewhere and keeps the
  conversation in the open tab only.
- Built on tenslib 0.6.0 (was 0.5.0): breaking, since the API carries its types.

## 0.4.0

- **A long prompt is no longer read to the end for a client that has gone**, nor when the server is told to stop: the next
  request waits for it no longer (after a prompt of 27,208 tokens left behind, 0.3 s where it was 17.8 s).
- `Backend::chat_while` and `Backend::complete_while`: `chat` and `complete` with a question a backend can ask while it has
  nothing to give yet, whether the answer is still wanted. Both have defaults, so existing backends build and answer as
  before; one that passes requests on to another should pass these on too.
- Built on tenslib 0.5.0 (was 0.4): breaking, since `Engine::new` takes tenslib's `Session`. What it brings: long prompts
  are read up to 3.6 times faster by some mixtures of experts too large for an NVIDIA GPU, with replies written up to 12% more slowly
  (most often under 5%).

## 0.3.0

- Built on tenslib 0.4.0 (was 0.3.0): breaking, since `Engine::new` takes tenslib's `Session`. What it brings: on an
  NVIDIA GPU, a mixture of experts larger than the card keeps the experts a reply is using on the GPU, and generates
  23% to 2.6 times faster on the files measured (tenslib's `SessionOptions::expert_store`; in the fast mode a reply
  can then depend on which experts the GPU held); qwen4exp and inkling2_loop reply on the GPU again with default
  settings. Nothing else in tensserve changed.
- The README's lines for Cargo.toml name the current versions (they named 0.1).

## 0.2.0

- Built on tenslib 0.3.0 (was 0.2.1): breaking, since `Engine::new` takes tenslib's `Session`. What it brings: faster
  prompts for Q4_1 and Q5_1 weights in the fast mode, Gemma 4's experts in CPU memory copied to the GPU for long
  prompts, Gemma 4 12B from its Hugging Face directory and DFlash2 draft models. Nothing else in tensserve changed.

## 0.1.3

- Built on tenslib 0.2.1 (was 0.2.0): a mixture of experts larger than the GPU no longer runs out of GPU memory on a
  long prompt. No change to this crate's API.

## 0.1.2

- Built on tenslib 0.2.0 (was 0.1.1): models on a Mac's Apple silicon GPU in a build with tenslib's `metal` feature,
  and Gemma 3 and Gemma 4 in less GPU memory. No change to this crate's API.

## 0.1.1

- Whole JSON answers are `application/json; charset=utf-8`: without the character set, PowerShell 5's web commands
  (built into Windows) read accented letters wrongly.
- Built on tenslib 0.1.1 (was 0.1.0), whose messages that need nothing done are notes, apart from its warnings.

## 0.1.0



The first public release: the OpenAI-compatible API (chat completions and plain completions, whole
or streamed; embeddings; reranking; the model list) over a tenslib session, with tool calls, replies held to a JSON
schema or a grammar, pictures for the models that take them, and the extensions local model servers accept. Over TCP
or a Unix socket, with an optional API key; a thread per connection and no async runtime. A program serves several
models with a backend of its own.

The API is kept small so that it can grow without breaking programs:
- public are the server and its options, the backends (`Engine`, `EmbeddingEngine`, the `Backend` trait) with what
  a backend returns, and the listener;
- the HTTP side is internal;
- `Options`, `Reply`, `Completed`, `Failure`, `Piece` and `Stopped` are `#[non_exhaustive]`: build them from
  `default()`, their constructors or the `Options::with_*` methods, and match the enums with a `_` arm;
- tensapi, whose types the API uses, is re-exported as `tensserve::tensapi`.
