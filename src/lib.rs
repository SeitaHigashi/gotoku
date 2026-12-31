//! gotoku (五徳): the stand a small agent rests on.
//!
//! Shared parts of [kiki](https://github.com/SeitaHigashi/kiki) and
//! [irori-agent](https://github.com/SeitaHigashi/irori-agent):
//!
//! - [`llm`]: OpenAI-compatible `/chat/completions` (hand-written wire types, streaming, images, tool calls)
//! - [`tool`]: the [`tool::Tool`] trait, schema helpers and argument parsing
//! - [`agent`]: the tool loop (max steps, `done`, approval, a one-time end guard, repeat block, notes)
//! - [`node`]: one agent's model, prompt, tools and loop settings as a value
//! - [`repair`]: bounded repair of malformed tool calls from small models
//! - [`code`]: code mode: tools as functions in an embedded JavaScript, behind one `run_code` tool
//! - [`later`]: a program that takes long answers with a status and hands its result over later
//! - [`context`]: clipping tool results, masking old observations to fit a token budget, and summarizing old turns
//! - [`web`]: `web_search` (Brave; other services implement [`web::SearchService`]) and `web_fetch` restricted to public addresses
//! - [`memory`]: a small SQLite memory store and its four tools
//! - [`threads`]: a chat that hands heavy work to sub-threads (schemas, list line, finished note, reminder)
//! - [`toolsearch`]: keyword search over tool definitions, to show a small model only the tools it needs
//! - [`voice`]: a spoken conversation: words that arrive while the model thinks, replies cut into sentences to read out
//! - [`speech`]: OpenAI-compatible `/audio/transcriptions` and `/audio/speech` (streamed PCM)
//! - [`testing`]: a scripted LLM for unit tests without a model

pub mod agent;
#[cfg(feature = "code")]
pub mod code;
pub mod context;
#[cfg(feature = "code")]
pub mod later;
pub mod llm;
#[cfg(feature = "memory")]
pub mod memory;
pub mod node;
pub mod repair;
#[cfg(feature = "voice")]
pub mod speech;
pub mod testing;
pub mod text;
pub mod threads;
pub mod tool;
pub mod toolsearch;
#[cfg(feature = "voice")]
pub mod voice;
#[cfg(feature = "web")]
pub mod web;

pub use agent::{run, EndReason, Hooks, LoopConfig, Outcome};
pub use context::{compact, Compacted};
pub use llm::{Content, Delta, Llm, Message, OpenAiLlm, Part, Reply, ToolCall, Usage};
pub use node::Node;
pub use tool::{Output, Tool, Toolbox};
