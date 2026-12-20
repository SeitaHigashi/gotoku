//! OpenAI-compatible chat completions with tool calling, streaming and images (hand-written wire types).

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A chat message. `content` is plain text or, for images, a list of parts.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Reasoning text of a thinking model (llama.cpp `reasoning_content`). Kept for display,
    /// never sent back: servers reject or ignore it.
    #[serde(default, skip_serializing)]
    pub reasoning: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Part {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
}

impl Part {
    /// An image part from raw bytes, as a base64 data URL.
    pub fn image(mime: &str, bytes: &[u8]) -> Self {
        Part::ImageUrl { image_url: ImageUrl { url: format!("data:{mime};base64,{}", base64(bytes)) } }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn function_type() -> String {
    "function".into()
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded arguments, exactly as the model produced them (may be invalid).
    #[serde(default)]
    pub arguments: String,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: Some(Content::Text(content.into())), ..Default::default() }
    }

    pub fn with_parts(role: &str, parts: Vec<Part>) -> Self {
        Self { role: role.into(), content: Some(Content::Parts(parts)), ..Default::default() }
    }

    pub fn tool_result(call_id: &str, content: String) -> Self {
        Self { tool_call_id: Some(call_id.into()), ..Self::new("tool", content) }
    }

    /// The text of the message (text parts joined; images skipped).
    pub fn text(&self) -> String {
        match &self.content {
            None => String::new(),
            Some(Content::Text(t)) => t.clone(),
            Some(Content::Parts(p)) => p
                .iter()
                .filter_map(|p| match p {
                    Part::Text { text } => Some(text.as_str()),
                    Part::ImageUrl { .. } => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    /// OpenAI-style `prompt_tokens_details`; how much of the prompt the server read from its cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptDetails>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PromptDetails {
    #[serde(default)]
    pub cached_tokens: u64,
}

impl Usage {
    /// Prompt tokens the server served from its prompt cache, when it reports them.
    pub fn cached_tokens(&self) -> u64 {
        self.prompt_tokens_details.as_ref().map_or(0, |d| d.cached_tokens)
    }
}

/// One round's result.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reply {
    pub message: Message,
    pub usage: Option<Usage>,
    pub finish_reason: Option<String>,
}

/// A piece of a streamed reply.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta<'a> {
    Text(&'a str),
    Reasoning(&'a str),
    /// A tool call's arguments so far (the whole JSON text received yet, not just the new piece), so a
    /// caller can show a `reply` tool's text as it streams (see [`crate::text::partial_json_str`]).
    ToolArgs {
        index: usize,
        name: &'a str,
        args: &'a str,
    },
}

#[async_trait]
pub trait Llm: Send + Sync {
    /// One `/chat/completions` round. `on_delta` sees text and reasoning as they arrive
    /// (once, at the end, for a server that does not stream).
    async fn chat(&self, messages: &[Message], tools: &[Value], on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) -> Result<Reply>;
}

/// `/chat/completions` on an OpenAI-compatible server (llama-swap / llama.cpp, OpenAI, OpenRouter, ...).
pub struct OpenAiLlm {
    client: reqwest::Client,
    base_url: String,
    pub model: String,
    /// Sent as `reasoning_effort` when set.
    pub reasoning_effort: Option<String>,
    /// `tool_choice` sent when set (e.g. "required"); omitted means "auto".
    pub tool_choice: Option<String>,
    /// Sent as `Authorization: Bearer`.
    pub api_key: Option<String>,
    /// Ask for a streamed reply (SSE). Default true.
    pub stream: bool,
    /// Retries of a request that failed before any reply arrived: HTTP 408 / 429 / 5xx, or no
    /// connection. Free cloud tiers rate-limit often and local servers swap models; both pass with a
    /// wait. Waits follow `Retry-After` when given (up to [`MAX_RETRY_WAIT`]), else 1, 2, 4… seconds.
    /// Default 3; 0 turns retries off. A stream cut midway is never retried.
    pub retries: u32,
    /// Sent as `cache_prompt` when set. llama.cpp (and llama-swap in front of it) reuses the KV cache of
    /// the longest common prompt prefix when it is true, which is already its default; set it
    /// explicitly so an older or reconfigured server does not recompute the whole prompt every step.
    /// Left unset (not sent) by default because OpenAI-hosted APIs reject unknown fields; they cache
    /// prefixes on their own.
    pub cache_prompt: Option<bool>,
}

/// The longest wait a retry takes; a `Retry-After` beyond it fails at once.
pub const MAX_RETRY_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

fn retryable(s: reqwest::StatusCode) -> bool {
    matches!(s.as_u16(), 408 | 429 | 500 | 502 | 503 | 504 | 529)
}

/// The wait before retry `attempt` (from 0): `Retry-After` seconds if the server sent them, else
/// exponential from one second.
fn retry_wait(headers: Option<&reqwest::header::HeaderMap>, attempt: u32) -> std::time::Duration {
    let given = headers.and_then(|h| h.get(reqwest::header::RETRY_AFTER)).and_then(|v| v.to_str().ok()).and_then(|v| v.trim().parse::<f64>().ok());
    match given {
        Some(secs) if secs >= 0.0 => std::time::Duration::from_secs_f64(secs.min(3600.0)),
        _ => std::time::Duration::from_secs(1 << attempt.min(5)),
    }
}

/// A `/chat/completions` request body (see [`OpenAiLlm::body`]).
#[derive(Serialize)]
pub struct Body<'a> {
    pub model: &'a str,
    pub messages: &'a [Message],
    #[serde(skip_serializing_if = "<[Value]>::is_empty")]
    pub tools: &'a [Value],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_prompt: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
}

#[derive(Serialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

impl OpenAiLlm {
    pub fn new(base_url: &str, model: &str) -> Result<Self> {
        let client = reqwest::Client::builder().connect_timeout(std::time::Duration::from_secs(15)).timeout(std::time::Duration::from_secs(600)).build()?;
        Ok(Self {
            client,
            base_url: base_url.trim_end_matches('/').into(),
            model: model.into(),
            reasoning_effort: None,
            tool_choice: None,
            api_key: None,
            stream: true,
            retries: 3,
            cache_prompt: None,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The request body. It borrows the messages (images included) and is serialized straight into
    /// the request, so a round never copies the conversation.
    pub fn body<'a>(&'a self, messages: &'a [Message], tools: &'a [Value]) -> Body<'a> {
        Body {
            model: &self.model,
            messages,
            tools,
            reasoning_effort: self.reasoning_effort.as_deref(),
            tool_choice: self.tool_choice.as_deref(),
            stream: self.stream.then_some(true),
            cache_prompt: self.cache_prompt,
            stream_options: self.stream.then_some(StreamOptions { include_usage: true }),
        }
    }

    /// The context window the server runs this model with, in tokens, if it says. Tries, in order:
    /// llama-swap's `GET /upstream/<model>/props` and llama.cpp's `GET /props` (`n_ctx`, the size it was
    /// started with: per slot when it serves several), then this model's entry in `GET /models`
    /// (`context_length`, `max_model_len`, `context_window`, `meta.n_ctx`, and last the training size
    /// `meta.n_ctx_train`). Asking llama-swap may load the model, as the next chat would.
    pub async fn context_window(&self) -> Option<usize> {
        let root = self.base_url.strip_suffix("/v1").unwrap_or(&self.base_url);
        for url in [format!("{root}/upstream/{}/props", self.model), format!("{root}/props")] {
            if let Some(n) = self.get_json(&url).await.as_ref().and_then(props_n_ctx) {
                return Some(n);
            }
        }
        let v = self.get_json(&format!("{}/models", self.base_url)).await?;
        let m = v["data"].as_array()?.iter().find(|m| m["id"] == self.model.as_str())?;
        models_n_ctx(m)
    }

    async fn get_json(&self, url: &str) -> Option<Value> {
        let mut req = self.client.get(url).timeout(std::time::Duration::from_secs(120));
        if let Some(k) = &self.api_key {
            req = req.bearer_auth(k);
        }
        req.send().await.ok()?.error_for_status().ok()?.json().await.ok()
    }

    /// `GET /models`: the ids the server offers.
    pub async fn models(&self) -> Result<Vec<String>> {
        Ok(self.models_info().await?.iter().filter_map(|m| m["id"].as_str().map(String::from)).collect())
    }

    /// The server's `/models` entries as they come (OpenRouter adds `reasoning`, `context_length`, ...).
    pub async fn models_info(&self) -> Result<Vec<Value>> {
        let mut req = self.client.get(format!("{}/models", self.base_url));
        if let Some(k) = &self.api_key {
            req = req.bearer_auth(k);
        }
        let v: Value = req.send().await?.error_for_status()?.json().await?;
        Ok(v["data"].as_array().cloned().unwrap_or_default())
    }
}

#[async_trait]
impl Llm for OpenAiLlm {
    async fn chat(&self, messages: &[Message], tools: &[Value], on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) -> Result<Reply> {
        let body = self.body(messages, tools);
        let mut attempt = 0;
        let mut resp = loop {
            let mut req = self.client.post(format!("{}/chat/completions", self.base_url)).json(&body);
            if let Some(k) = &self.api_key {
                req = req.bearer_auth(k);
            }
            let wait = match req.send().await {
                Ok(r) if r.status().is_success() => break r,
                Ok(r) => {
                    let status = r.status();
                    let wait = retry_wait(Some(r.headers()), attempt);
                    if attempt >= self.retries || !retryable(status) || wait > MAX_RETRY_WAIT {
                        let text = r.text().await.unwrap_or_default();
                        bail!("LLM returned HTTP {status}: {}", crate::text::truncate(&text, 2000));
                    }
                    tracing::warn!(%status, attempt, ?wait, "LLM request failed; retrying");
                    wait
                }
                Err(e) if attempt < self.retries && e.is_connect() => {
                    let wait = retry_wait(None, attempt);
                    tracing::warn!(error = %e, attempt, ?wait, "LLM unreachable; retrying");
                    wait
                }
                Err(e) => return Err(e.into()),
            };
            tokio::time::sleep(wait).await;
            attempt += 1;
        };
        let is_sse = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|c| c.starts_with("text/event-stream"));
        if !is_sse {
            let text = resp.text().await?;
            return parse_whole(&text, on_delta);
        }
        let mut acc = Stream::default();
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = resp.chunk().await? {
            buf.extend_from_slice(&chunk);
            while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&line);
                if acc.line(line.trim_end(), on_delta)? {
                    return Ok(acc.finish());
                }
            }
        }
        if !buf.is_empty() {
            let line = String::from_utf8_lossy(&buf).into_owned();
            acc.line(line.trim_end(), on_delta)?;
        }
        Ok(acc.finish())
    }
}

/// A non-streamed `/chat/completions` body.
fn parse_whole(text: &str, on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) -> Result<Reply> {
    #[derive(Deserialize)]
    struct WireMsg {
        #[serde(flatten)]
        msg: Message,
        #[serde(default)]
        reasoning_content: Option<String>,
    }
    #[derive(Deserialize)]
    struct Choice {
        message: WireMsg,
        #[serde(default)]
        finish_reason: Option<String>,
    }
    #[derive(Deserialize)]
    struct Resp {
        choices: Vec<Choice>,
        #[serde(default)]
        usage: Option<Usage>,
    }
    let r: Resp = serde_json::from_str(text).map_err(|e| anyhow!("bad LLM response ({e}): {}", crate::text::truncate(text, 2000)))?;
    let c = r.choices.into_iter().next().ok_or_else(|| anyhow!("LLM returned no choices"))?;
    let mut message = c.message.msg;
    let (think, body) = split_think(&message.text());
    let reasoning = c.message.reasoning_content.filter(|s| !s.is_empty()).or(think);
    if let Some(r) = &reasoning {
        on_delta(Delta::Reasoning(r));
    }
    if !body.is_empty() {
        on_delta(Delta::Text(&body));
    }
    if matches!(message.content, Some(Content::Text(_))) {
        message.content = Some(Content::Text(body));
    }
    message.reasoning = reasoning;
    Ok(Reply { message, usage: r.usage, finish_reason: c.finish_reason })
}

/// Splits a leading `<think>…</think>` block off a whole reply.
fn split_think(s: &str) -> (Option<String>, String) {
    let t = s.trim_start();
    if let Some(rest) = t.strip_prefix("<think>") {
        if let Some(end) = rest.find("</think>") {
            return (Some(rest[..end].trim().to_string()), rest[end + 8..].trim_start().to_string());
        }
    }
    (None, s.to_string())
}

/// Accumulates an SSE stream into one assistant message.
#[derive(Default)]
struct Stream {
    text: String,
    reasoning: String,
    calls: Vec<ToolCall>,
    usage: Option<Usage>,
    finish: Option<String>,
    /// Inside an inline `<think>` block (servers without a reasoning parser).
    in_think: Option<bool>,
    /// Text held back while it could still be the start of `<think>` / `</think>`.
    pending: String,
}

impl Stream {
    /// Feeds one SSE line; true at `data: [DONE]`.
    fn line(&mut self, line: &str, on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) -> Result<bool> {
        let Some(data) = line.strip_prefix("data:") else { return Ok(false) };
        let data = data.trim();
        if data == "[DONE]" {
            self.flush(on_delta);
            return Ok(true);
        }
        if data.is_empty() {
            return Ok(false);
        }
        let v: Value = serde_json::from_str(data).map_err(|e| anyhow!("bad stream chunk ({e}): {}", crate::text::truncate(data, 500)))?;
        if let Some(err) = v.get("error") {
            bail!("LLM stream error: {err}");
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            self.usage = serde_json::from_value(u.clone()).ok();
        }
        let Some(choice) = v["choices"].get(0) else { return Ok(false) };
        if let Some(f) = choice["finish_reason"].as_str() {
            self.finish = Some(f.into());
        }
        let d = &choice["delta"];
        if let Some(r) = d["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
            self.reasoning.push_str(r);
            on_delta(Delta::Reasoning(r));
        }
        if let Some(t) = d["content"].as_str().filter(|s| !s.is_empty()) {
            self.content(t, on_delta);
        }
        for tc in d["tool_calls"].as_array().map(Vec::as_slice).unwrap_or_default() {
            let i = tc["index"].as_u64().unwrap_or(self.calls.len().saturating_sub(1) as u64) as usize;
            while self.calls.len() <= i {
                self.calls.push(ToolCall { id: String::new(), kind: function_type(), function: FunctionCall::default() });
            }
            let c = &mut self.calls[i];
            if let Some(id) = tc["id"].as_str().filter(|s| !s.is_empty()) {
                c.id = id.into();
            }
            if let Some(n) = tc["function"]["name"].as_str() {
                c.function.name.push_str(n);
            }
            if let Some(a) = tc["function"]["arguments"].as_str().filter(|a| !a.is_empty()) {
                c.function.arguments.push_str(a);
                on_delta(Delta::ToolArgs { index: i, name: &c.function.name, args: &c.function.arguments });
            }
        }
        Ok(false)
    }

    /// Routes content into text or reasoning, handling an inline `<think>` block at the start.
    fn content(&mut self, t: &str, on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) {
        self.pending.push_str(t);
        loop {
            match self.in_think {
                None => {
                    let p = self.pending.trim_start();
                    if p.is_empty() {
                        return;
                    }
                    if let Some(rest) = p.strip_prefix("<think>") {
                        self.pending = rest.to_string();
                        self.in_think = Some(true);
                    } else if "<think>".starts_with(p) {
                        return; // could still become <think>
                    } else {
                        self.in_think = Some(false);
                    }
                }
                Some(true) => {
                    if let Some(end) = self.pending.find("</think>") {
                        let r: String = self.pending[..end].to_string();
                        self.emit_reasoning(&r, on_delta);
                        self.pending = self.pending[end + 8..].trim_start().to_string();
                        self.in_think = Some(false);
                    } else {
                        // keep a tail that may be the start of "</think>"
                        let keep = (1..8)
                            .rev()
                            .find(|&k| {
                                self.pending.len() >= k
                                    && self.pending.is_char_boundary(self.pending.len() - k)
                                    && "</think>".starts_with(&self.pending[self.pending.len() - k..])
                            })
                            .unwrap_or(0);
                        let cut = self.pending.len() - keep;
                        let r: String = self.pending[..cut].to_string();
                        self.emit_reasoning(&r, on_delta);
                        self.pending.drain(..cut);
                        return;
                    }
                }
                Some(false) => {
                    let t = std::mem::take(&mut self.pending);
                    if !t.is_empty() {
                        self.text.push_str(&t);
                        on_delta(Delta::Text(&t));
                    }
                    return;
                }
            }
        }
    }

    fn emit_reasoning(&mut self, r: &str, on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) {
        if !r.is_empty() {
            self.reasoning.push_str(r);
            on_delta(Delta::Reasoning(r));
        }
    }

    fn flush(&mut self, on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) {
        let p = std::mem::take(&mut self.pending);
        match self.in_think {
            Some(true) => self.emit_reasoning(&p, on_delta),
            _ if !p.is_empty() => {
                self.text.push_str(&p);
                on_delta(Delta::Text(&p));
            }
            _ => {}
        }
    }

    fn finish(mut self) -> Reply {
        let mut noop = |_: Delta<'_>| {};
        self.flush(&mut noop);
        let calls: Vec<ToolCall> = self
            .calls
            .into_iter()
            .filter(|c| !c.function.name.is_empty())
            .enumerate()
            .map(|(i, mut c)| {
                if c.id.is_empty() {
                    c.id = format!("call_{i}");
                }
                c
            })
            .collect();
        let message = Message {
            role: "assistant".into(),
            content: Some(Content::Text(self.text.trim().to_string())),
            tool_calls: (!calls.is_empty()).then_some(calls),
            tool_call_id: None,
            reasoning: (!self.reasoning.is_empty()).then(|| self.reasoning.trim().to_string()),
        };
        Reply { message, usage: self.usage, finish_reason: self.finish }
    }
}

/// Standard base64 (RFC 4648, with padding).
pub fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// `n_ctx` from a llama.cpp `/props` reply.
fn props_n_ctx(v: &Value) -> Option<usize> {
    let n = v["default_generation_settings"]["n_ctx"].as_u64().or_else(|| v["n_ctx"].as_u64())?;
    (n > 0).then_some(n as usize)
}

/// The context size in one `GET /models` entry (llama.cpp, vLLM, OpenRouter and similar spell it differently).
fn models_n_ctx(m: &Value) -> Option<usize> {
    let keys: [&[&str]; 5] = [&["context_length"], &["max_model_len"], &["context_window"], &["meta", "n_ctx"], &["meta", "n_ctx_train"]];
    keys.iter().find_map(|path| path.iter().fold(m, |v, k| &v[*k]).as_u64().filter(|n| *n > 0).map(|n| n as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn feed(lines: &[&str]) -> (Reply, Vec<String>) {
        let mut seen = Vec::new();
        let mut s = Stream::default();
        let mut cb = |d: Delta<'_>| {
            seen.push(match d {
                Delta::Text(t) => format!("T:{t}"),
                Delta::ToolArgs { index, name, args } => format!("A{index}:{name}:{args}"),
                Delta::Reasoning(r) => format!("R:{r}"),
            })
        };
        for l in lines {
            if s.line(l, &mut cb).unwrap() {
                break;
            }
        }
        (s.finish(), seen)
    }

    #[test]
    fn body_options() {
        let mut llm = OpenAiLlm::new("http://x/v1/", "m").unwrap();
        assert_eq!(llm.base_url(), "http://x/v1");
        let b = serde_json::to_value(llm.body(&[Message::new("user", "hi")], &[])).unwrap();
        assert!(b.get("tool_choice").is_none() && b.get("reasoning_effort").is_none() && b.get("tools").is_none());
        assert_eq!(b["stream"], true);
        assert_eq!(b["stream_options"]["include_usage"], true);
        llm.tool_choice = Some("required".into());
        llm.reasoning_effort = Some("low".into());
        llm.stream = false;
        assert!(serde_json::to_value(llm.body(&[], &[])).unwrap().get("cache_prompt").is_none());
        llm.cache_prompt = Some(true);
        assert_eq!(serde_json::to_value(llm.body(&[], &[])).unwrap()["cache_prompt"], true);
        let b = serde_json::to_value(llm.body(&[], &[json!({"type": "function"})])).unwrap();
        assert_eq!(b["tool_choice"], "required");
        assert_eq!(b["reasoning_effort"], "low");
        assert!(b.get("stream").is_none());
        assert_eq!(b["tools"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn image_parts_serialize_as_openai_content_array() {
        let m = Message::with_parts("user", vec![Part::Text { text: "what is this".into() }, Part::image("image/jpeg", b"abc")]);
        let v = serde_json::to_value(&m).unwrap();
        assert_eq!(v["content"][0], json!({"type": "text", "text": "what is this"}));
        assert_eq!(v["content"][1], json!({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,YWJj"}}));
        assert_eq!(m.text(), "what is this");
        assert!(v.get("reasoning").is_none());
    }

    #[test]
    fn retry_waits() {
        let mut h = reqwest::header::HeaderMap::new();
        assert_eq!(retry_wait(Some(&h), 0), std::time::Duration::from_secs(1));
        assert_eq!(retry_wait(None, 2), std::time::Duration::from_secs(4));
        h.insert(reqwest::header::RETRY_AFTER, "7".parse().unwrap());
        assert_eq!(retry_wait(Some(&h), 0), std::time::Duration::from_secs(7));
        assert!(retryable(reqwest::StatusCode::TOO_MANY_REQUESTS) && !retryable(reqwest::StatusCode::BAD_REQUEST));
    }

    /// A server that answers each connection with the next canned HTTP response.
    async fn serve(responses: Vec<String>) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            for r in responses {
                let (mut s, _) = l.accept().await.unwrap();
                let mut buf = vec![0u8; 65536];
                let mut got = Vec::new();
                // read headers and the body named by content-length
                loop {
                    let n = s.read(&mut buf).await.unwrap();
                    got.extend_from_slice(&buf[..n]);
                    let t = String::from_utf8_lossy(&got).to_string();
                    if let Some(end) = t.find("\r\n\r\n") {
                        let len = t
                            .lines()
                            .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap()))
                            .unwrap_or(0);
                        if got.len() >= end + 4 + len {
                            break;
                        }
                    }
                    if n == 0 {
                        break;
                    }
                }
                s.write_all(r.as_bytes()).await.unwrap();
                s.shutdown().await.ok();
            }
        });
        format!("http://{addr}/v1")
    }

    fn http(status: &str, extra: &str, body: &str) -> String {
        format!("HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n{extra}\r\n{body}", body.len())
    }

    #[tokio::test]
    async fn retries_rate_limits_then_answers() {
        let ok = r#"{"choices":[{"message":{"role":"assistant","content":"hi"}}]}"#;
        let url = serve(vec![
            http("429 Too Many Requests", "retry-after: 0\r\n", "{}"),
            http("503 Service Unavailable", "retry-after: 0\r\n", "{}"),
            http("200 OK", "", ok),
        ])
        .await;
        let llm = OpenAiLlm::new(&url, "m").unwrap();
        let r = llm.chat(&[Message::new("user", "hi")], &[], &mut |_| {}).await.unwrap();
        assert_eq!(r.message.text(), "hi");

        let url = serve(vec![http("429 Too Many Requests", "retry-after: 0\r\n", "slow down")]).await;
        let mut llm = OpenAiLlm::new(&url, "m").unwrap();
        llm.retries = 0;
        let e = llm.chat(&[], &[], &mut |_| {}).await.unwrap_err().to_string();
        assert!(e.contains("429") && e.contains("slow down"), "{e}");

        let url = serve(vec![http("400 Bad Request", "", "bad")]).await;
        let e = OpenAiLlm::new(&url, "m").unwrap().chat(&[], &[], &mut |_| {}).await.unwrap_err().to_string();
        assert!(e.contains("400"), "a client error is not retried: {e}");

        let url = serve(vec![http("429 Too Many Requests", "retry-after: 3600\r\n", "quota")]).await;
        let e = OpenAiLlm::new(&url, "m").unwrap().chat(&[], &[], &mut |_| {}).await.unwrap_err().to_string();
        assert!(e.contains("quota"), "a wait past MAX_RETRY_WAIT fails at once: {e}");
    }

    #[test]
    fn base64_matches_rfc4648() {
        for (i, o) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foobar", "Zm9vYmFy")] {
            assert_eq!(base64(i.as_bytes()), o);
        }
    }

    #[test]
    fn parses_llama_cpp_tool_call_message() {
        let r = parse_whole(
            r#"{"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"reasoning_content":"hmm",
                "tool_calls":[{"id":"c1","type":"function","function":{"name":"add_reaction","arguments":"{\"emoji\":\"🎉\"}"}}]}}],
                "usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(r.message.tool_calls.unwrap()[0].function.arguments, r#"{"emoji":"🎉"}"#);
        assert_eq!(r.message.reasoning.as_deref(), Some("hmm"));
        assert_eq!(r.usage.unwrap().total_tokens, 5);
        assert_eq!(r.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn whole_reply_splits_inline_think() {
        let r = parse_whole(r#"{"choices":[{"message":{"role":"assistant","content":"<think>plan</think>\n\nanswer"}}]}"#, &mut |_| {}).unwrap();
        assert_eq!(r.message.text(), "answer");
        assert_eq!(r.message.reasoning.as_deref(), Some("plan"));
    }

    #[test]
    fn stream_assembles_text_reasoning_tool_calls_and_usage() {
        let (r, seen) = feed(&[
            r#"data: {"choices":[{"delta":{"role":"assistant","reasoning_content":"look "}}]}"#,
            "",
            r#"data: {"choices":[{"delta":{"content":"Hel"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"lo"}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"look_","arguments":""}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"screen","arguments":"{\"what\":"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"window\"}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"done","arguments":"{}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}"#,
            "data: [DONE]",
        ]);
        assert_eq!(seen, ["R:look ", "T:Hel", "T:lo", r#"A0:look_screen:{"what":"#, r#"A0:look_screen:{"what":"window"}"#, "A1:done:{}"]);
        assert_eq!(r.message.text(), "Hello");
        assert_eq!(r.message.reasoning.as_deref(), Some("look"));
        let calls = r.message.tool_calls.unwrap();
        assert_eq!(calls[0].id, "a");
        assert_eq!(calls[0].function.name, "look_screen");
        assert_eq!(calls[0].function.arguments, r#"{"what":"window"}"#);
        assert_eq!(calls[1].id, "call_1");
        assert_eq!(r.usage.unwrap().total_tokens, 14);
        assert_eq!(r.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn stream_moves_inline_think_into_reasoning_across_chunks() {
        let (r, seen) = feed(&[
            r#"data: {"choices":[{"delta":{"content":"<thi"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"nk>step 1</th"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"ink>\n\nAnswer"}}]}"#,
            "data: [DONE]",
        ]);
        assert_eq!(r.message.text(), "Answer");
        assert_eq!(r.message.reasoning.as_deref(), Some("step 1"));
        assert_eq!(seen, ["R:step 1", "T:Answer"]);
    }

    #[test]
    fn stream_without_think_passes_text_through() {
        let (r, seen) = feed(&[r#"data: {"choices":[{"delta":{"content":"<b>hi</b>"}}]}"#, "data: [DONE]"]);
        assert_eq!(r.message.text(), "<b>hi</b>");
        assert_eq!(seen, ["T:<b>hi</b>"]);
    }

    #[test]
    fn stream_error_chunk_fails() {
        let mut s = Stream::default();
        assert!(s.line(r#"data: {"error":{"message":"boom"}}"#, &mut |_| {}).is_err());
    }

    #[test]
    fn context_sizes_from_props_and_models() {
        assert_eq!(props_n_ctx(&json!({"default_generation_settings": {"n_ctx": 8192}})), Some(8192));
        assert_eq!(props_n_ctx(&json!({"n_ctx": 4096})), Some(4096));
        assert_eq!(props_n_ctx(&json!({"error": "x"})), None);
        assert_eq!(models_n_ctx(&json!({"id": "a", "max_model_len": 32768})), Some(32768));
        assert_eq!(models_n_ctx(&json!({"id": "a", "meta": {"n_ctx_train": 131072, "n_ctx": 8192}})), Some(8192));
        assert_eq!(models_n_ctx(&json!({"id": "a", "meta": {"n_ctx_train": 131072}})), Some(131072));
        assert_eq!(models_n_ctx(&json!({"id": "a"})), None);
    }
}
