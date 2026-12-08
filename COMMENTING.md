# Commenting standard

How tensserve's code is commented.

The people who maintain this code may never have read OpenAI's API description or another model server's source. Someone
who knows Rust should be able to understand the code from its comments: what each piece is for, why it is shaped the
way it is, and which outside documents it follows. The compiler checks some of these rules (see "Lints"
below). The rest is up to review.

## 1. Every file starts with a module header

Use a `//!` block at the top of each file:

```rust
//! # The server
//!
//! Accepts connections, reads each one's request, and answers it from a [`Backend`], on a thread per connection.
//!
//! ```text
//!   GET  /health                   {"status":"ok"}
//!   POST /v1/chat/completions      a chat reply, whole or as server-sent events
//! ```
```

The header says:

1. What the module is for, in plain English.
2. Where it sits in the flow. Use a small ASCII diagram for the larger modules.
3. What it deliberately does **not** do, so readers don't go looking for it here.

## 2. Every public item has a doc comment

Use `///` doc comments that cover:

- **Purpose**: one sentence first; `cargo doc` uses it as the summary.
- **What the caller must know**: what a request's member does, what the answer holds, what a default is, and what
  is refused.
- **`# Errors`** for every function that returns `Result`: which errors and when.
- **`# Panics`** if the function can panic, and why that can only happen through a programming error.
- **`# Examples`** where a short example makes the use clearer than prose.

Doc comments describe the server for the library's users: its behaviour, in its own terms. Where the code follows
another project's source, that goes in a plain comment (rule 3).

Private items get comments when their purpose is not obvious from their name and the module header.

## 3. Outside sources are named, with their commit

The server answers the API OpenAI's services speak, as its published description has it
(github.com/openai/openai-openapi), with the extensions local model servers accept. When code follows another
project's source, name it, pinned to a commit, in a plain `//` comment beside the code, so a maintainer can open the
same lines:

```rust
/// Whether the engine answers `/v1/embeddings`. Off by default: a chat model answers chat only unless asked.
// UPSTREAM llama.cpp a9d9b7e28652 tools/server/server.cpp: embeddings are answered only when started for them.
pub fn embeddings(mut self, on: bool) -> Self { ... }
```

State the behaviour itself in the doc comment as well: the reader should not need the source to know what the server
does.

## 4. Our own decisions are marked

When we choose between reasonable options, and no upstream source makes the choice, write it down:

```rust
// DECISION: what the server cannot do it refuses with an `invalid_request_error`, rather than answering as if the
// request had not asked for it. Ignoring such members, as some servers do, was rejected: a client would get an answer
// that means something else than it asked for, and not know.
```

Give the reason and the alternative we rejected. A later maintainer can then revisit the decision knowing what was
weighed.

## 5. No `unsafe`

The crate forbids `unsafe` code (`unsafe_code = "forbid"` in `Cargo.toml`). A change that seems to need it is a
reason to talk first.

## 6. Tone

- Write in full sentences, for a reader who is new to the subject.
- Explain *why*. Don't repeat *what* the next line of code already says.
- Define a term the first time a file uses it (for example, "a *chunk* is one event of a streamed reply").
- Keep comments true. When you change the code, change the comment in the same commit.

## 7. ASCII only

Comments, documentation and Markdown files hold ASCII characters only.

- A diagram is drawn with `-`, `|`, `+`, `>` and `v`; an arrow is `->`.
- A character the code handles is written as Rust writes it in a literal, `\u{2581}`, or by its code point, U+2581.

Why: a character that looks like an ASCII one and is not (a minus sign, a curly quote, a non-breaking space) cannot be
told from it by eye, cannot be typed or searched for by the next maintainer, and makes code hosts warn that the file
"contains ambiguous Unicode characters".

Not covered: string literals and test data, which hold what the program reads and writes, and text a licence requires
word for word.

`make check` enforces it (`ascii`): a non-ASCII byte after a comment marker on a line of source, or anywhere in a
Markdown file, fails.

## 8. Lints

`Cargo.toml` sets these, and `make check` enforces them:

| lint | level | why |
|---|---|---|
| `missing_docs` | deny | every public item is documented |
| `unsafe_code` | forbid | rule 5 |
| `clippy::missing_errors_doc` | warn | rule 2, `# Errors` |
| `clippy::missing_panics_doc` | warn | rule 2, `# Panics` |

`make check` turns warnings into errors, so in practice all of them must be clean before a commit.
