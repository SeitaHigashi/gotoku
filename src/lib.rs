//! gotoku (五徳): the stand a small agent rests on.
//!
//! Shared parts of [kiki](https://github.com/SeitaHigashi/kiki) and
//! [irori-agent](https://github.com/SeitaHigashi/irori-agent):
//!
//! - [`llm`]: OpenAI-compatible `/chat/completions` (hand-written wire types, streaming, images, tool calls)
//! - [`tool`]: the [`tool::Tool`] trait, schema helpers and argument parsing
//! - [`agent`]: the tool loop (max steps, `done`, approval, a one-time end guard)
//! - [`web`]: `web_search` (Brave) and `web_fetch` restricted to public addresses
//! - [`memory`]: a small SQLite memory store and its four tools
//! - [`testing`]: a scripted LLM for unit tests without a model

pub mod agent;
pub mod llm;
#[cfg(feature = "memory")]
pub mod memory;
pub mod testing;
pub mod text;
pub mod tool;
#[cfg(feature = "web")]
pub mod web;

pub use agent::{run, EndReason, Hooks, LoopConfig, Outcome};
pub use llm::{Content, Delta, Llm, Message, OpenAiLlm, Part, Reply, ToolCall, Usage};
pub use tool::{Output, Tool, Toolbox};
