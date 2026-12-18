# gotoku

五徳 (gotoku): the trivet a kettle rests on over the fire. Shared parts for small tool-calling agents
on OpenAI-compatible LLMs (llama.cpp / llama-swap first), used by
[kiki](https://github.com/SeitaHigashi/kiki) and [irori-agent](https://github.com/SeitaHigashi/irori-agent).

| Module | What |
|---|---|
| `llm` | `/chat/completions` client: hand-written wire types, SSE streaming (text, `reasoning_content`, inline `<think>`, tool-call deltas, usage), image parts, `GET /models` |
| `tool` | `Tool` trait (schema, handler, `needs_approval`), `Toolbox`, argument helpers |
| `agent` | the loop: LLM ↔ tools until no tool call, `done`, or `max_steps` (15); approval hook; an end guard; repair, schema checks with the expected shape in the error, a repeat-call block, result clipping, observation masking past a token budget, and short `(system)` notes (rounds left, empty reply); tool images go to the model in a `user` message. With `nudge` set, plain text no longer ends the turn and the model talks through a `reply` tool (`reply_schema`), streamed via `Delta::ToolArgs` + `text::partial_json_str` |
| `repair` | bounded repair of malformed tool calls (fenced or prose-wrapped arguments, trailing commas, near-miss names, `<tool_call>` blocks written as text), counted in `Outcome::repairs` |
| `context` | `clip` for long tool results (head + tail) and `mask_observations` to replace old tool output and tool images with short notes |
| `web` | `web_search` (Brave, only with a key) and `web_fetch` (public addresses only, pinned against DNS rebinding, no auto-redirects) |
| `memory` | SQLite memories in named scopes (500 chars each, 200 per scope) and the four memory tools |
| `code` | coding tools rooted in one directory (`read_file`, `write_file`, `edit_file`, `list_dir`, `grep`, `bash`); paths cannot leave the root, `bash` is not sandboxed |
| `subagent` | `SpawnAgent`: the `spawn_agent` tool runs a coding sub-agent (own prompt, own loop, own context) on a task and returns only its report; asks the parent's `approve` hook first |
| `testing` | `ScriptedLlm` for unit tests and dry runs without a model |

Built for small models (local LLMs on an ~8 GB GPU, free cloud tiers): every guard in `LoopConfig` is on
by default except `context_budget`, which an app sets to its server's context size minus headroom. The
choices follow recent harness studies: repeat blocking (arXiv 2611.21407), a required argument on `done`
(NeurIPS 2026 SLM-Agents workshop, "The Parser Is Part of the Agent"), bounded and counted repair
(arXiv 2609.07370), observation masking instead of LLM summaries (arXiv 2508.21433, 2609.20804), and
budget notes (arXiv 2511.17006). `OpenAiLlm` retries HTTP 408/429/5xx and refused connections
(`retries`, honoring `Retry-After`).

Rules carried over from kiki: guard in code, not in the prompt; tool errors go back to the model as
`{"error": ...}` instead of failing the turn; every tool has unit tests that run without an LLM.

```toml
[dependencies]
gotoku = { git = "https://github.com/SeitaHigashi/gotoku" }
```

Features: `web`, `memory`, `code` (all on by default; `memory` pulls in bundled SQLite).

Not here yet: kiki's bubblewrap sandbox and egress proxy, and the dry-run fixture runner. They move over
when an app other than kiki needs them.

License: MIT.
