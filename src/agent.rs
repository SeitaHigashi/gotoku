//! The tool loop: LLM <-> tools until the model stops calling tools, calls `done`, or hits max steps.

use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::llm::{Delta, Llm, Message, Part, Reply, ToolCall, Usage};
use crate::tool::{function, parse_args, Output, Toolbox};

pub struct LoopConfig {
    pub max_steps: usize,
    /// Offer a `done` tool that ends the turn.
    pub done_tool: bool,
    /// What a reply without tool calls does. `None`: it ends the turn ([`EndReason::NoToolCall`]).
    /// `Some(note)`: the note goes back as a user message and the loop goes on, so only `done` (or
    /// `max_steps`) ends the turn; use it when the model answers through a tool such as `reply`.
    pub nudge: Option<String>,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self { max_steps: 15, done_tool: true, nudge: None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    NoToolCall,
    Done,
    MaxSteps,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub end: EndReason,
    /// LLM rounds taken.
    pub steps: usize,
    /// Token usage summed over the rounds that reported it.
    pub usage: Usage,
    /// (tool name, raw arguments) in call order.
    pub calls: Vec<(String, String)>,
}

/// How the app watches and steers a turn. Every method has a do-nothing default.
#[async_trait]
pub trait Hooks: Send {
    fn on_delta(&mut self, _d: Delta<'_>) {}
    /// After each LLM round, before its tool calls run.
    fn on_reply(&mut self, _r: &Reply) {}
    fn on_tool_start(&mut self, _call: &ToolCall, _args: &Value) {}
    fn on_tool_result(&mut self, _call: &ToolCall, _result: &Value, _images: usize) {}
    /// Asked before a tool whose `needs_approval` is true. Default: refuse.
    async fn approve(&mut self, _call: &ToolCall, _args: &Value) -> bool {
        false
    }
    /// Asked when the model tries to end the turn (no tool call, or `done`). Return a reason to
    /// refuse; it is sent to the model and the loop goes on. Refuse at most once per turn, or a
    /// model that cannot comply never ends.
    fn refuse_end(&mut self) -> Option<String> {
        None
    }
}

/// A [`Hooks`] that watches nothing and approves nothing.
pub struct NoHooks;
impl Hooks for NoHooks {}

pub const DECLINED: &str = "the user declined this action: do not retry it; say what you would have done instead";

/// A `nudge` for loops that answer through [`reply_schema`].
pub const NUDGE: &str = "(system) Plain text is not a turn's end: answer the user with reply, keep working with the other tools, and call done when finished.";

/// A `reply` tool: the model's words to the user. The caller adds it to its [`Toolbox`] (it decides how
/// the text is shown) and usually sets [`LoopConfig::nudge`], so the loop keeps going after a reply.
pub fn reply_schema() -> Value {
    function(
        "reply",
        "Say something to the user (markdown). Call it as often as needed: progress, questions, the answer. It does not end the turn: call done for that.",
        json!({"text": {"type": "string", "description": "what to say"}}),
        &["text"],
    )
}

pub fn done_schema() -> Value {
    function("done", "End the turn. Call it once the user's request is handled and you have written your reply.", json!({}), &[])
}

/// Runs one turn on `msgs` (system prompt and conversation so far), appending every reply and tool result.
pub async fn run<C: Send, H: Hooks>(
    llm: &dyn Llm,
    msgs: &mut Vec<Message>,
    tools: &Toolbox<C>,
    ctx: &mut C,
    hooks: &mut H,
    cfg: &LoopConfig,
) -> Result<Outcome> {
    let mut schemas = tools.schemas();
    if cfg.done_tool {
        schemas.push(done_schema());
    }
    let mut out = Outcome { end: EndReason::MaxSteps, steps: 0, usage: Usage::default(), calls: Vec::new() };
    for _ in 0..cfg.max_steps {
        let reply = {
            let mut cb = |d: Delta<'_>| hooks.on_delta(d);
            llm.chat(msgs, &schemas, &mut cb).await?
        };
        out.steps += 1;
        if let Some(u) = &reply.usage {
            out.usage.prompt_tokens += u.prompt_tokens;
            out.usage.completion_tokens += u.completion_tokens;
            out.usage.total_tokens += u.total_tokens;
        }
        hooks.on_reply(&reply);
        let calls = reply.message.tool_calls.clone().unwrap_or_default();
        msgs.push(reply.message);
        if calls.is_empty() {
            if let Some(note) = &cfg.nudge {
                msgs.push(Message::new("user", note.clone()));
                continue;
            }
            if let Some(why) = hooks.refuse_end() {
                msgs.push(Message::new("user", why));
                continue;
            }
            out.end = EndReason::NoToolCall;
            return Ok(out);
        }
        let mut ended = false;
        let mut images: Vec<(String, Vec<Part>)> = Vec::new();
        for c in &calls {
            out.calls.push((c.function.name.clone(), c.function.arguments.clone()));
            let (value, imgs) = if cfg.done_tool && c.function.name == "done" {
                hooks.on_tool_start(c, &json!({}));
                match hooks.refuse_end() {
                    Some(why) => (json!({"error": why}), Vec::new()),
                    None => {
                        ended = true;
                        (json!({"ok": true}), Vec::new())
                    }
                }
            } else {
                let o = dispatch(tools, ctx, hooks, c).await;
                (o.value, o.images)
            };
            hooks.on_tool_result(c, &value, imgs.len());
            msgs.push(Message::tool_result(&c.id, value.to_string()));
            if !imgs.is_empty() {
                images.push((c.function.name.clone(), imgs));
            }
        }
        if !images.is_empty() {
            let mut parts = Vec::new();
            for (name, imgs) in images {
                parts.push(Part::Text { text: format!("[images returned by {name}]") });
                parts.extend(imgs);
            }
            msgs.push(Message::with_parts("user", parts));
        }
        if ended {
            out.end = EndReason::Done;
            return Ok(out);
        }
    }
    tracing::warn!(max_steps = cfg.max_steps, "agent loop hit max_steps");
    Ok(out)
}

/// Runs one tool call. Never fails: errors become `{"error": ...}` for the model.
async fn dispatch<C: Send, H: Hooks>(tools: &Toolbox<C>, ctx: &mut C, hooks: &mut H, c: &ToolCall) -> Output {
    let err = |e: String| Output::from(json!({"error": e}));
    let Some(tool) = tools.get(&c.function.name) else {
        return err(format!("unknown tool: {}", c.function.name));
    };
    let args = match parse_args(&c.function.arguments) {
        Ok(a) => a,
        Err(e) => return err(e.to_string()),
    };
    hooks.on_tool_start(c, &args);
    if tool.needs_approval(&args) && !hooks.approve(c, &args).await {
        return err(DECLINED.into());
    }
    match tool.call(ctx, args).await {
        Ok(o) => o,
        Err(e) => err(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{call, reply, text, ScriptedLlm};
    use crate::tool::{req_str, Tool};

    struct Add;
    #[async_trait]
    impl Tool<Vec<String>> for Add {
        fn schema(&self) -> Value {
            function("add", "Add a note.", json!({"note": {"type": "string"}}), &["note"])
        }
        async fn call(&self, ctx: &mut Vec<String>, args: Value) -> Result<Output> {
            ctx.push(req_str(&args, "note")?.into());
            Ok(json!({"ok": true}).into())
        }
    }

    struct Risky;
    #[async_trait]
    impl Tool<Vec<String>> for Risky {
        fn schema(&self) -> Value {
            function("risky", "Change something.", json!({}), &[])
        }
        fn needs_approval(&self, _: &Value) -> bool {
            true
        }
        async fn call(&self, ctx: &mut Vec<String>, _: Value) -> Result<Output> {
            ctx.push("risky ran".into());
            Ok(Output { value: json!({"ok": true}), images: vec![Part::image("image/png", b"x")] })
        }
    }

    #[derive(Default)]
    struct Rec {
        approve: bool,
        refuse_once: bool,
        refused: bool,
        log: Vec<String>,
    }
    #[async_trait]
    impl Hooks for Rec {
        fn on_delta(&mut self, d: Delta<'_>) {
            if let Delta::Text(t) = d {
                self.log.push(format!("text {t}"));
            }
        }
        fn on_tool_result(&mut self, c: &ToolCall, v: &Value, images: usize) {
            self.log.push(format!("{} -> {v} ({images} img)", c.function.name));
        }
        async fn approve(&mut self, c: &ToolCall, _: &Value) -> bool {
            self.log.push(format!("approve? {}", c.function.name));
            self.approve
        }
        fn refuse_end(&mut self) -> Option<String> {
            (self.refuse_once && !std::mem::replace(&mut self.refused, true)).then(|| "say something first".into())
        }
    }

    fn tools() -> Toolbox<Vec<String>> {
        let mut t = Toolbox::new();
        t.add(Add).add(Risky);
        t
    }

    #[tokio::test]
    async fn runs_tools_until_done() {
        let llm = ScriptedLlm::new(vec![reply(vec![call("add", json!({"note": "a"}))]), text("noted"), reply(vec![call("done", json!({}))])]);
        let (mut msgs, mut ctx, mut h) = (vec![Message::new("user", "hi")], Vec::new(), Rec::default());
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut h, &LoopConfig::default()).await.unwrap();
        // a plain text reply ends the turn before `done`
        assert_eq!(o.end, EndReason::NoToolCall);
        assert_eq!(o.steps, 2);
        assert_eq!(ctx, ["a"]);
        assert_eq!(h.log, [r#"add -> {"ok":true} (0 img)"#, "text noted"]);
        assert_eq!(msgs.len(), 4); // user, assistant(call), tool, assistant(text)
    }

    #[tokio::test]
    async fn done_ends_and_refusal_is_sent_once() {
        let llm = ScriptedLlm::new(vec![reply(vec![call("done", json!({}))]), reply(vec![call("done", json!({}))])]);
        let mut h = Rec { refuse_once: true, ..Default::default() };
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut h, &LoopConfig::default()).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(h.log[0], r#"done -> {"error":"say something first"} (0 img)"#);
        assert_eq!(o.calls.len(), 2);
    }

    #[tokio::test]
    async fn approval_gates_and_images_follow_tool_results() {
        let llm = ScriptedLlm::new(vec![reply(vec![call("risky", json!({}))]), reply(vec![call("risky", json!({}))]), text("ok")]);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let mut h = Rec::default();
        run(&llm, &mut msgs, &tools(), &mut ctx, &mut h, &LoopConfig { max_steps: 1, done_tool: false, nudge: None }).await.unwrap();
        assert!(ctx.is_empty(), "declined tool must not run");
        assert!(msgs[1].text().contains("declined"));

        h.approve = true;
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut h, &LoopConfig::default()).await.unwrap();
        assert_eq!(ctx, ["risky ran"]);
        let img_msg = msgs.iter().find(|m| m.role == "user" && m.text().starts_with("[images returned by risky]")).unwrap();
        assert!(matches!(&img_msg.content, Some(crate::llm::Content::Parts(p)) if p.len() == 2));
        assert_eq!(o.end, EndReason::NoToolCall);
    }

    #[tokio::test]
    async fn bad_calls_become_errors_and_max_steps_stops() {
        let llm = ScriptedLlm::new(vec![
            reply(vec![call("nope", json!({}))]),
            reply(vec![ToolCall {
                id: "x".into(),
                kind: "function".into(),
                function: crate::llm::FunctionCall { name: "add".into(), arguments: "{oops".into() },
            }]),
        ]);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut NoHooks, &LoopConfig { max_steps: 2, done_tool: true, nudge: None }).await.unwrap();
        assert_eq!(o.end, EndReason::MaxSteps);
        assert!(msgs[1].text().contains("unknown tool: nope"));
        assert!(msgs[3].text().contains("invalid arguments JSON"));
    }

    #[tokio::test]
    async fn nudge_keeps_a_text_only_reply_going_until_done() {
        let llm = ScriptedLlm::new(vec![text("thinking out loud"), reply(vec![call("add", json!({"note": "a"}))]), reply(vec![call("done", json!({}))])]);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let cfg = LoopConfig { nudge: Some(NUDGE.into()), ..Default::default() };
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut NoHooks, &cfg).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(o.steps, 3);
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].text(), NUDGE);
    }
}
