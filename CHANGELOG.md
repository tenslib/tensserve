# Changelog

## Unreleased

The server before its first public release: the OpenAI-compatible API (chat completions and plain completions, whole
or streamed; embeddings; reranking; the model list) over a tenslib session, with tool calls, replies held to a JSON
schema or a grammar, pictures for the models that take them, and the extensions local model servers accept. Over TCP
or a Unix socket, with an optional API key; a thread per connection and no async runtime. A program serves several
models with a backend of its own.
