# gotoku

五徳 (gotoku): the trivet a kettle rests on over the fire. Shared parts for small tool-calling agents
on OpenAI-compatible LLMs (llama.cpp / llama-swap first), used by
[kiki](https://github.com/SeitaHigashi/kiki) and [irori-agent](https://github.com/SeitaHigashi/irori-agent).

| Module | What |
|---|---|
| `llm` | `/chat/completions` client: hand-written wire types, SSE streaming (text, `reasoning_content`, inline `<think>`, tool-call deltas, usage), image parts, `GET /models` |
| `tool` | `Tool` trait (schema, handler, `needs_approval`), `Output` (a tool can end the turn with `end`), `Toolbox` (a later tool replaces one with the same name, the built-in `done` included), argument helpers |
| `agent` | the loop: LLM ↔ tools until no tool call, `done`, or `max_steps` (15); approval hook; an end guard; results that arrive after their call (`Hooks::late`, `late_at_end`: the turn waits for them; `late_images` for their images); messages the user sends while a turn runs (`Hooks::follow_ups`, `follow_up_pending`: added before the next round, and the turn does not end while one waits); repair, schema checks with the expected shape in the error, a repeat-call block, result clipping, observation masking past a token budget, and short `(system)` notes (rounds left, empty reply); `done` before any answer is refused once (`require_answer`); for long turns, `report_every` asks for a progress report through `reply`, `stall_rounds` ends a turn in which no tool runs, and past the context budget the calls before the last report are folded away; tool images go to the model in a `user` message. With `nudge` set, plain text no longer ends the turn and the model talks through a `reply` tool (`reply_schema`), streamed via `Delta::ToolArgs` + `text::partial_json_str` |
| `repair` | bounded repair of malformed tool calls (fenced or prose-wrapped arguments, trailing commas, near-miss names, `<tool_call>` blocks written as text), counted in `Outcome::repairs` |
| `context` | `clip` for long tool results (head + tail), `mask_observations` to replace old tool output and tool images with short notes, and `compact` to summarize everything before the last exchanges of a long conversation (one model call, no tools) |
| `threads` | a chat that hands heavy work to sub-threads: `start_thread` / `message_thread` / `read_thread` schemas, a thread's list line, the finished note, and a once-per-turn reminder (`Workload`) that never refuses a call; storing and running threads stay in the app |
| `node` | `Node`: a model, system prompt, `Toolbox` and `LoopConfig` as one value, so an app can keep several kinds of agent and `run` any of them |
| `code` | code mode (`LoopConfig::code`): the model gets `run_code` and calls the other tools as functions in an embedded QuickJS (needs a C compiler); tools listed in `CodeMode::direct` stay direct |
| `later` | (feature `code`) work that outlives its round: `later::run_program` answers after about 5 s with a status and an id, the program goes on, and `later::Table::take_late` hands its value over (`Hooks::late`); the app supplies each call (`later::Host`) |
| `web` | `web_search` (passages of the matching pages from Brave LLM Context, only with a key; another service implements `SearchService`) and `web_fetch` (public addresses only, pinned against DNS rebinding, no auto-redirects) |
| `memory` | SQLite memories in named scopes (500 chars each, 200 per scope) and the four memory tools |
| `voice` | a spoken conversation on the same loop: `Voice::hear` takes words at any time (before the reply starts they restart the round, during a tool they join after its result), and the reply comes out sentence by sentence while it streams |
| `speech` | OpenAI-compatible `/audio/transcriptions` and `/audio/speech`, with the PCM streamed as it arrives |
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
gotoku = { git = "https://github.com/SeitaHigashi/gotoku", features = ["web"] }
```

Features, all off by default: `code`, `web`, `memory` (pulls in bundled SQLite; an app with its own `rusqlite`
needs the same version, or leaves `memory` off), `voice` (the `voice` and `speech` modules; no audio device,
codec or chat service, which stay in the app).

What goes in gotoku: parts that mean the same in an app that knows nothing of Discord or a desktop panel.
Everything else is a tool the app registers. An app that answers through its own tools, or that nobody
is waiting on, sets `LoopConfig::require_answer` to false.

Develop: `cargo test --all-features && cargo clippy --all-targets --all-features`, keeping both clean (`[lints.clippy]` in `Cargo.toml`).

Not here yet: kiki's bubblewrap sandbox and egress proxy, and the dry-run fixture runner. They move over
when an app other than kiki needs them.

License: MIT.
