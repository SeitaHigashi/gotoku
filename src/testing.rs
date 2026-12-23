//! A scripted LLM for tests and dry runs without a model.

use std::sync::Mutex;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde_json::Value;

use crate::llm::{Delta, FunctionCall, Llm, Message, Reply, ToolCall};

/// Replies with the scripted messages in order and records what it was sent.
pub struct ScriptedLlm {
    replies: Mutex<std::collections::VecDeque<Message>>,
    /// Every request: (messages, tool names).
    pub seen: Mutex<Vec<(Vec<Message>, Vec<String>)>>,
}

impl ScriptedLlm {
    pub fn new(replies: Vec<Message>) -> Self {
        Self { replies: Mutex::new(replies.into()), seen: Mutex::new(Vec::new()) }
    }
}

#[async_trait]
impl Llm for ScriptedLlm {
    async fn chat(&self, messages: &[Message], tools: &[Value], on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) -> Result<Reply> {
        let names = tools.iter().filter_map(|t| t["function"]["name"].as_str().map(String::from)).collect();
        self.seen.lock().unwrap().push((messages.to_vec(), names));
        let m = self.replies.lock().unwrap().pop_front().ok_or_else(|| anyhow!("script ran out of replies"))?;
        let t = m.text();
        if !t.is_empty() {
            on_delta(Delta::Text(&t));
        }
        Ok(Reply { message: m, usage: None, finish_reason: None })
    }
}

/// A tool call with JSON arguments.
#[allow(clippy::needless_pass_by_value, reason = "called with json!(..) literals")]
pub fn call(name: &str, args: Value) -> ToolCall {
    ToolCall { id: format!("call_{name}"), kind: "function".into(), function: FunctionCall { name: name.into(), arguments: args.to_string() } }
}

/// An assistant message that makes these calls.
pub fn reply(calls: Vec<ToolCall>) -> Message {
    Message { role: "assistant".into(), tool_calls: Some(calls), ..Default::default() }
}

/// An assistant message with only text.
pub fn text(t: &str) -> Message {
    Message::new("assistant", t)
}
