# gotoku

五徳 (gotoku): the trivet a kettle rests on over the fire. Shared parts for small tool-calling agents
on OpenAI-compatible LLMs (llama.cpp / llama-swap first), used by
[kiki](https://github.com/SeitaHigashi/kiki) and [irori-agent](https://github.com/SeitaHigashi/irori-agent).

| Module | What |
|---|---|
| `llm` | `/chat/completions` client: hand-written wire types, SSE streaming (text, `reasoning_content`, inline `<think>`, tool-call deltas, usage), image parts, `GET /models` |
| `tool` | `Tool` trait (schema, handler, `needs_approval`), `Toolbox`, argument helpers |
| `agent` | the loop: LLM ↔ tools until no tool call, `done`, or `max_steps` (15); approval hook; an end guard; tool images go to the model in a `user` message. With `nudge` set, plain text no longer ends the turn and the model talks through a `reply` tool (`reply_schema`), streamed via `Delta::ToolArgs` + `text::partial_json_str` |
| `web` | `web_search` (Brave, only with a key) and `web_fetch` (public addresses only, pinned against DNS rebinding, no auto-redirects) |
| `memory` | SQLite memories in named scopes (500 chars each, 200 per scope) and the four memory tools |
| `testing` | `ScriptedLlm` for unit tests and dry runs without a model |

Rules carried over from kiki: guard in code, not in the prompt; tool errors go back to the model as
`{"error": ...}` instead of failing the turn; every tool has unit tests that run without an LLM.

```toml
[dependencies]
gotoku = { git = "https://github.com/SeitaHigashi/gotoku" }
```

Features: `web`, `memory` (both on by default; `memory` pulls in bundled SQLite).

Not here yet: kiki's bubblewrap sandbox and egress proxy, and the dry-run fixture runner. They move over
when an app other than kiki needs them.

License: MIT.
