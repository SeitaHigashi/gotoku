//! The tool loop: LLM <-> tools until the model stops calling tools, calls `done` (or a tool
//! that ends the turn), or hits max steps.
//!
//! Besides running tools, the loop carries the guards that keep a small model on track; each can be
//! turned off in [`LoopConfig`]:
//!
//! - repair of malformed calls ([`crate::repair`]), counted in [`Outcome::repairs`]
//! - argument checks against the tool's schema, with the expected shape in the error ([`check_args`])
//! - a block on the same call repeated again and again ([`LoopConfig::max_repeats`])
//! - clipping of long tool results and masking of old ones ([`crate::context`])
//! - short notes: rounds left, an empty reply, arguments cut off by the length limit ([`LoopConfig::coach`])
//! - for long turns: a progress report asked for after some rounds without one, an end after rounds
//!   where no tool ran, and older calls folded away when the context is still too big
//!   ([`LoopConfig::report_every`], [`LoopConfig::stall_rounds`])
//! - a refusal of `done` before any answer to the user ([`LoopConfig::require_answer`])

use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::context::{approx_tokens, clip, fold, mask_observations, LATE_RESULTS};
use crate::llm::{Content, Delta, Llm, Message, Part, Reply, ToolCall, Usage};
use crate::repair::{calls_from_text, match_name, repair_args};
use crate::tool::{check_args, function, numbers_to_strings, opt_str, parse_args, Output, Toolbox};

pub struct LoopConfig {
    /// `usize::MAX`: no limit (set [`LoopConfig::stall_rounds`], so a stuck model still ends).
    pub max_steps: usize,
    /// After this many rounds without a `reply` call, ask the model for a progress report; if the next
    /// round brings none, only `reply` is offered. The turn goes on either way. 0: never. Needs a `reply`
    /// tool in the [`Toolbox`].
    pub report_every: usize,
    /// This many rounds in a row in which no tool ran (other than `reply`) end the turn
    /// ([`EndReason::Stalled`]): plain text, refused or broken calls, repeats. 0: never.
    pub stall_rounds: usize,
    /// Code mode: `Some` offers `run_code` in place of the tools not listed in
    /// [`crate::code::CodeMode::direct`]; the program calls them as functions. `None`: off.
    #[cfg(feature = "code")]
    pub code: Option<crate::code::CodeMode>,
    /// Offer a `done` tool that ends the turn. An app's own `done` in the [`Toolbox`] takes its place
    /// (it ends the turn with [`Output::end`]).
    pub done_tool: bool,
    /// What a reply without tool calls does. `None`: it ends the turn ([`EndReason::NoToolCall`]).
    /// `Some(note)`: the note goes back as a user message and the loop goes on, so only `done` (or
    /// `max_steps`) ends the turn; use it when the model answers through a tool such as `reply`.
    pub nudge: Option<String>,
    /// A call with the same name and arguments as the `max_repeats` calls right before it is not run;
    /// the model gets an error telling it to change course. 0 turns the block off. Repeat blocking is the
    /// guard that mattered most for sub-1B models in arXiv 2611.21407.
    pub max_repeats: usize,
    /// Repair malformed calls: arguments in a fence or among prose, trailing commas, near-miss tool
    /// names, and calls written as text (`<tool_call>` blocks). See [`crate::repair`].
    pub repair: bool,
    /// Each tool result is clipped to this many chars, keeping head and tail. 0: no limit.
    pub max_result_chars: usize,
    /// Once the context passes this many tokens (from the server's usage when reported, else
    /// estimated), older tool results and images are replaced by short notes. `None`: never.
    pub context_budget: Option<usize>,
    /// Tool results kept whole when masking.
    pub keep_recent: usize,
    /// Short `(system)` notes that steer a small model: two rounds before `max_steps`, after an empty
    /// reply (once per turn), and when tool arguments were cut off by the output length limit.
    pub coach: bool,
    /// Refuse the built-in `done` once per turn when it comes before any answer to the user (text, or
    /// `reply`). Turn it off when nobody waits for an answer, or when the app answers through other tools.
    pub require_answer: bool,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            max_steps: 15,
            report_every: 0,
            stall_rounds: 0,
            #[cfg(feature = "code")]
            code: None,
            done_tool: true,
            nudge: None,
            max_repeats: 2,
            repair: true,
            max_result_chars: 8000,
            context_budget: None,
            keep_recent: 2,
            coach: true,
            require_answer: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EndReason {
    NoToolCall,
    Done,
    #[default]
    MaxSteps,
    /// See [`LoopConfig::stall_rounds`].
    Stalled,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Outcome {
    pub end: EndReason,
    /// LLM rounds taken.
    pub steps: usize,
    /// Token usage summed over the rounds that reported it.
    pub usage: Usage,
    /// (tool name, arguments) in call order, after any repair.
    pub calls: Vec<(String, String)>,
    /// Calls the parser fixed (see [`LoopConfig::repair`]). Worth logging: a high count means the
    /// model is struggling with the format.
    pub repairs: usize,
    /// Calls refused as repeats (see [`LoopConfig::max_repeats`]).
    pub blocked: usize,
    /// Messages whose content was masked to fit [`LoopConfig::context_budget`].
    pub masked: usize,
    /// Rounds since the last `reply` call (or since the start).
    pub quiet: usize,
    /// The `summary` the model gave `done`.
    pub summary: Option<String>,
}

/// How the app watches and steers a turn. Every method has a do-nothing default.
#[async_trait]
pub trait Hooks: Send {
    fn on_delta(&mut self, _d: Delta<'_>) {}
    /// Before each round, with everything so far: a place to save a long turn.
    fn on_round(&mut self, _msgs: &[Message]) {}
    /// A progress report was just asked for; `step` is the round that should bring it.
    fn on_report(&mut self, _step: usize) {}
    /// After each LLM round (and any repair), before its tool calls run.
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
    /// Results of work that outlived its tool call (the call answered "still running"), asked before
    /// each round. They go to the model as one user message starting with
    /// [`crate::context::LATE_RESULTS`], masked with the tool results.
    async fn late(&mut self) -> Option<String> {
        None
    }
    /// Asked when the turn is about to end: wait for the work still open and return its results. `Some`
    /// keeps the turn going, so the model can tell the user about them.
    async fn late_at_end(&mut self) -> Option<String> {
        None
    }
    /// The images that belong to the late results just handed over, asked after each `Some` of
    /// [`Hooks::late`] or [`Hooks::late_at_end`]. They follow the results in a user message of their own.
    fn late_images(&mut self) -> Vec<Part> {
        Vec::new()
    }
    /// Whether the user sent something while the turn ran that [`Hooks::follow_ups`] has not handed over.
    /// The turn does not end while this is true.
    fn follow_up_pending(&self) -> bool {
        false
    }
    /// What the user sent while the turn ran, asked before each round; each one is handed over once.
    /// They are added as they are, and the model owes a new answer.
    async fn follow_ups(&mut self) -> Vec<Message> {
        Vec::new()
    }
}

/// A [`Hooks`] that watches nothing and approves nothing.
pub struct NoHooks;
impl Hooks for NoHooks {}

pub const DECLINED: &str = "the user declined this action: do not retry it; say what you would have done instead";

/// A `nudge` for loops that answer through [`reply_schema`].
pub const NUDGE: &str = "(system) Plain text is not a turn's end: answer the user with reply, keep working with the other tools, and call done when finished.";

/// Asks for a progress report (see [`LoopConfig::report_every`]).
pub const REPORT: &str = "(system) Report progress now with reply: what you found, where things stand, what you will do next. Then go on; do not wait for an answer.";

/// Sent once per turn after a reply with neither text nor a tool call.
pub const EMPTY_REPLY: &str = "(system) Your last reply was empty. Answer the user, or call a tool.";

/// Sent once per turn when `done` comes before any answer to the user.
pub const SILENT_DONE: &str =
    "not done yet: you have not answered the user this turn. Write your answer first (as text, or with reply if you have it), then call done.";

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

/// The `done` tool. It takes one required string: small models break the format of a tool with no
/// arguments far more often (93% vs 0% for a `finish` tool in Kompally & Sethuraman, NeurIPS 2026
/// SLM-Agents workshop). The loop still accepts `done` with any arguments.
pub fn done_schema() -> Value {
    function(
        "done",
        "End the turn. Call it once the user's request is handled and you have written your reply.",
        json!({"summary": {"type": "string", "description": "one short line on what you did (for the log; the user does not see it)"}}),
        &["summary"],
    )
}

fn steps_left_note(cfg: &LoopConfig, left: usize) -> String {
    let finish = match (&cfg.nudge, cfg.done_tool) {
        (Some(_), true) => "send your answer with reply, then call done",
        (_, true) => "give your answer and call done",
        _ => "give your answer",
    };
    format!("(system) {left} rounds left in this turn: stop exploring; {finish}.")
}

/// Adds a `(system)` note as a user message, or to the end of the last message when that is already a
/// plain user message: chat templates with strict role alternation reject two user turns in a row.
pub fn push_note(msgs: &mut Vec<Message>, note: String) {
    if let Some(Message { role, content: Some(Content::Text(t)), .. }) = msgs.last_mut() {
        if role == "user" {
            t.push_str("\n\n");
            t.push_str(&note);
            return;
        }
    }
    msgs.push(Message::new("user", note));
}

/// Adds late results as their own user message, or before the loop's own note when that is the last one;
/// their images come after, labelled like a tool's so masking treats them the same.
fn push_late(msgs: &mut Vec<Message>, late: &str, images: Vec<Part>) {
    push_late_text(msgs, late);
    if !images.is_empty() {
        let label = Part::Text { text: format!("{}late results]", crate::context::TOOL_IMAGES) };
        msgs.push(Message::with_parts("user", [label].into_iter().chain(images).collect()));
    }
}

fn push_late_text(msgs: &mut Vec<Message>, late: &str) {
    let text = format!("{LATE_RESULTS}\n{late}");
    if let Some(Message { role, content: Some(Content::Text(t)), .. }) = msgs.last_mut() {
        if role == "user" && t.starts_with("(system)") {
            *t = format!("{text}\n\n{t}");
            return;
        }
    }
    msgs.push(Message::new("user", text));
}

/// Sent to `done` when work that was still open has just finished.
pub const LATE_DONE: &str = "not done yet: the results you were waiting for are in, below. Tell the user how they went, then call done.";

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
    let own_done = cfg.done_tool && tools.get("done").is_none();
    if own_done {
        schemas.push(done_schema());
    }
    let known: Vec<String> = schemas.iter().filter_map(|s| s["function"]["name"].as_str().map(String::from)).collect();
    // hidden tools stay in `known`, so a direct call to one still runs instead of being renamed
    #[cfg(feature = "code")]
    let code_defs = cfg.code.as_ref().map(|mode| {
        use crate::code;
        let name = |s: &Value| s["function"]["name"].as_str().unwrap_or_default().to_string();
        let (direct, hidden): (Vec<Value>, Vec<Value>) = std::mem::take(&mut schemas).into_iter().partition(|s| mode.is_direct(&name(s)));
        let defs: Vec<Value> = hidden.iter().map(code::def).collect();
        schemas = direct;
        schemas.insert(0, code::schema(&defs, mode.listing_tokens));
        defs
    });
    #[cfg(feature = "code")]
    let known: Vec<String> = known.into_iter().chain(code_defs.is_some().then(|| crate::code::RUN_CODE.to_string())).collect();
    let schema_tokens = serde_json::to_string(&schemas).map_or(0, |s| s.len() / 3);
    let mut out = Outcome::default();
    // (messages already counted, tokens they took) from the server's last usage report
    let mut counted: Option<(usize, usize)> = None;
    let mut last_call: Option<(String, Value)> = None;
    let mut streak = 0usize;
    let mut empty_noted = false;
    // whether the model has said anything to the user this turn (text, or a `reply` call)
    let mut answered = false;
    let mut silent_done_noted = false;
    let reply_only: Vec<Value> = schemas.iter().filter(|s| s["function"]["name"] == "reply").cloned().collect();
    // in code mode `reply` has to stay a direct tool
    let can_report = cfg.report_every > 0 && !reply_only.is_empty();
    // a report was asked for and has not come
    let mut asked = false;
    let mut stalled = 0usize;
    // where the latest reply sits in `msgs`, and how far the calls before a reply are folded away
    let mut last_reply: usize = 0;
    let mut fold_to: usize = 0;
    for step in 0..cfg.max_steps {
        hooks.on_round(msgs);
        if let Some(late) = hooks.late().await {
            stalled = 0;
            push_late(msgs, &late, hooks.late_images());
            // something new came in: the same call (such as a wait) makes sense again
            (last_call, streak) = (None, 0);
        }
        let follow = hooks.follow_ups().await;
        if !follow.is_empty() {
            msgs.extend(follow);
            (stalled, answered, silent_done_noted) = (0, false, false);
            (last_call, streak) = (None, 0);
        }
        // a follow-up keeps the turn going, as long as a round is left to answer it
        let more = step + 1 < cfg.max_steps;
        let mut report_now = can_report && out.quiet >= cfg.report_every;
        if let Some(budget) = cfg.context_budget {
            let estimate = |msgs: &[Message], counted: Option<(usize, usize)>, fold_to: usize| match counted {
                Some((n, t)) if n <= msgs.len() => t + approx_tokens(&msgs[n..]),
                _ if fold_to > 0 => approx_tokens(&fold(msgs, fold_to)) + schema_tokens,
                _ => approx_tokens(msgs) + schema_tokens,
            };
            if estimate(msgs, counted, fold_to) > budget {
                let k = mask_observations(msgs, cfg.keep_recent);
                if k > 0 {
                    tracing::debug!(budget, masked = k, "masked old observations");
                    out.masked += k;
                    counted = None;
                }
                // masking keeps every call: in a long turn, drop those a report already covers
                if can_report && estimate(msgs, counted, fold_to) > budget {
                    if last_reply > fold_to {
                        fold_to = last_reply;
                        counted = None;
                        tracing::debug!(budget, "folded calls before the last report");
                    } else {
                        report_now |= out.quiet > 0;
                    }
                }
            }
        }
        let left = cfg.max_steps - step;
        if cfg.coach && cfg.max_steps >= 4 && left == 2 {
            push_note(msgs, steps_left_note(cfg, left));
        }
        let offered = if asked { &reply_only } else { &schemas };
        let requested = report_now || asked;
        if report_now && !asked {
            asked = true;
            push_note(msgs, REPORT.into());
            hooks.on_report(out.steps + 1);
        }
        let mut reply = {
            let view = (fold_to > 0).then(|| fold(msgs, fold_to));
            let mut cb = |d: Delta<'_>| hooks.on_delta(d);
            llm.chat(view.as_deref().unwrap_or(msgs), offered, &mut cb).await?
        };
        out.steps += 1;
        if let Some(u) = &reply.usage {
            out.usage.prompt_tokens += u.prompt_tokens;
            out.usage.completion_tokens += u.completion_tokens;
            out.usage.total_tokens += u.total_tokens;
            if u.cached_tokens() > 0 {
                out.usage.prompt_tokens_details.get_or_insert_with(Default::default).cached_tokens += u.cached_tokens();
            }
            counted = Some((msgs.len() + 1, (u.prompt_tokens + u.completion_tokens) as usize));
        }
        if cfg.repair {
            out.repairs += repair_reply(&mut reply.message, &known);
        }
        let cut_off = reply.finish_reason.as_deref() == Some("length");
        // Parse every call's arguments now, then keep only valid JSON in the history: servers such as
        // llama.cpp parse earlier calls' arguments when they render the prompt, and fail on bad ones.
        let calls = reply.message.tool_calls.clone().unwrap_or_default();
        let parsed: Vec<Result<Value, String>> = calls
            .iter()
            .map(|c| {
                parse_args(&c.function.arguments).map_err(|e| {
                    let hint = if cut_off { "; your output hit the length limit and cut the arguments off: make the call shorter" } else { "" };
                    format!("{e}{hint}; you sent: {}", crate::text::truncate(&c.function.arguments, 200))
                })
            })
            .collect();
        if let Some(tc) = &mut reply.message.tool_calls {
            for (c, p) in tc.iter_mut().zip(&parsed) {
                if p.is_err() {
                    c.function.arguments = "{}".into();
                }
            }
        }
        hooks.on_reply(&reply);
        let has_text = !reply.message.text().trim().is_empty();
        answered |= has_text;
        let empty = calls.is_empty() && !has_text;
        let replied = calls
            .iter()
            .zip(&parsed)
            .any(|(c, a)| c.function.name == "reply" && a.as_ref().is_ok_and(|a| opt_str(a, "text").is_some()));
        if replied {
            last_reply = msgs.len();
            asked = false;
            out.quiet = 0;
        } else {
            out.quiet += 1;
        }
        msgs.push(reply.message);
        if calls.is_empty() {
            if more && hooks.follow_up_pending() {
                continue;
            }
            stalled += 1;
            if cfg.stall_rounds > 0 && stalled >= cfg.stall_rounds && cfg.nudge.is_some() {
                out.end = EndReason::Stalled;
                return Ok(out);
            }
            if cfg.coach && empty && !empty_noted {
                empty_noted = true;
                msgs.push(Message::new("user", EMPTY_REPLY));
                continue;
            }
            if let Some(note) = &cfg.nudge {
                msgs.push(Message::new("user", note.clone()));
                continue;
            }
            if let Some(late) = hooks.late_at_end().await {
                push_late(msgs, &late, hooks.late_images());
                continue;
            }
            if let Some(why) = hooks.refuse_end() {
                msgs.push(Message::new("user", why));
                continue;
            }
            // `late_at_end` may have returned because of one
            if more && hooks.follow_up_pending() {
                continue;
            }
            out.end = EndReason::NoToolCall;
            return Ok(out);
        }
        let mut ended = false;
        let mut ran = false;
        let mut late: Option<String> = None;
        let mut images: Vec<(String, Vec<Part>)> = Vec::new();
        for (c, args) in calls.iter().zip(parsed) {
            out.calls.push((c.function.name.clone(), c.function.arguments.clone()));
            let key = (c.function.name.clone(), args.clone().unwrap_or_else(Value::String));
            if last_call.as_ref() == Some(&key) {
                streak += 1;
            } else {
                last_call = Some(key);
                streak = 1;
            }
            answered |= replied;
            let (value, imgs) = if own_done && c.function.name == "done" {
                out.summary = args.as_ref().ok().and_then(|a| opt_str(a, "summary")).map(String::from);
                hooks.on_tool_start(c, args.as_ref().unwrap_or(&json!({})));
                // open work first: the answer may depend on it, so `done` also works as "wait for it"
                late = hooks.late_at_end().await;
                let refused = if late.is_some() {
                    Some(LATE_DONE.to_string())
                } else if cfg.require_answer && !answered && !silent_done_noted {
                    silent_done_noted = true;
                    Some(SILENT_DONE.to_string())
                } else {
                    hooks.refuse_end()
                };
                match refused {
                    Some(why) => (json!({"error": why}), Vec::new()),
                    None => {
                        ended = true;
                        (json!({"ok": true}), Vec::new())
                    }
                }
            } else if cfg.max_repeats > 0 && streak > cfg.max_repeats {
                out.blocked += 1;
                let n = streak - 1;
                let why = format!(
                    "not run: this exact {} call already ran {n} times in a row and its result is above. Do not repeat it: change the arguments, use another tool, or finish.",
                    c.function.name
                );
                (json!({"error": why}), Vec::new())
            } else {
                #[cfg(feature = "code")]
                let program = code_defs.as_ref().filter(|_| c.function.name == crate::code::RUN_CODE);
                #[cfg(not(feature = "code"))]
                let program: Option<&Vec<Value>> = None;
                let (o, did) = match program {
                    #[cfg(feature = "code")]
                    Some(defs) => {
                        let (o, did, said) = run_code(defs, tools, ctx, hooks, c, args, &known, &mut out).await;
                        answered |= said;
                        (o, did)
                    }
                    _ => dispatch(tools, ctx, hooks, c, args, &known).await,
                };
                ran |= did && c.function.name != "reply";
                ended |= o.end;
                (o.value, o.images)
            };
            hooks.on_tool_result(c, &value, imgs.len());
            let text = value.to_string();
            let own = tools.get(&c.function.name).map_or(0, |t| t.result_chars());
            // the loop's own run_code is no tool in the box; `code::cap` has sized its result already
            #[cfg(feature = "code")]
            let own = if code_defs.is_some() && c.function.name == crate::code::RUN_CODE { crate::code::MAX_OUTPUT + 1000 } else { own };
            let text = if cfg.max_result_chars > 0 { clip(&text, cfg.max_result_chars.max(own)) } else { text };
            msgs.push(Message::tool_result(&c.id, text));
            if !imgs.is_empty() {
                images.push((c.function.name.clone(), imgs));
            }
        }
        if !images.is_empty() {
            let mut parts = Vec::new();
            for (name, imgs) in images {
                parts.push(Part::Text { text: format!("{}{name}]", crate::context::TOOL_IMAGES) });
                parts.extend(imgs);
            }
            msgs.push(Message::with_parts("user", parts));
        }
        if ran || late.is_some() {
            stalled = 0;
        } else if !requested {
            stalled += 1;
        }
        if let Some(late) = late {
            push_late(msgs, &late, hooks.late_images());
            (last_call, streak) = (None, 0);
        }
        if more && hooks.follow_up_pending() {
            continue;
        }
        if ended {
            out.end = EndReason::Done;
            return Ok(out);
        }
        if cfg.stall_rounds > 0 && stalled >= cfg.stall_rounds {
            out.end = EndReason::Stalled;
            return Ok(out);
        }
    }
    tracing::warn!(max_steps = cfg.max_steps, "agent loop hit max_steps");
    Ok(out)
}

/// Fixes what [`crate::repair`] can in one reply; returns how many calls it changed.
fn repair_reply(m: &mut Message, known: &[String]) -> usize {
    let mut n = 0;
    if m.tool_calls.as_ref().is_none_or(Vec::is_empty) {
        if let Some((calls, rest)) = calls_from_text(&m.text(), known) {
            tracing::debug!(calls = calls.len(), "recovered tool calls written as text");
            n += calls.len();
            m.tool_calls = Some(calls);
            m.content = Some(Content::Text(rest));
        }
    }
    for c in m.tool_calls.iter_mut().flatten() {
        let mut fixed = false;
        if !known.contains(&c.function.name) {
            if let Some(k) = match_name(&c.function.name, known) {
                c.function.name = k.to_string();
                fixed = true;
            }
        }
        if let Some(a) = repair_args(&c.function.arguments) {
            c.function.arguments = a;
            fixed = true;
        }
        if fixed {
            tracing::debug!(tool = %c.function.name, "repaired a tool call");
            n += 1;
        }
    }
    n
}

/// Runs a `run_code` call: each call the program makes goes through [`dispatch`] like a direct one.
/// Returns the output, whether any tool ran, and whether the program called `reply`.
#[cfg(feature = "code")]
#[allow(clippy::too_many_arguments, reason = "the loop's state, passed on to dispatch")]
async fn run_code<C: Send, H: Hooks>(
    defs: &[Value],
    tools: &Toolbox<C>,
    ctx: &mut C,
    hooks: &mut H,
    c: &ToolCall,
    args: Result<Value, String>,
    known: &[String],
    out: &mut Outcome,
) -> (Output, bool, bool) {
    use crate::code::{self, unknown_arg, MAX_CALLS};
    hooks.on_tool_start(c, args.as_ref().unwrap_or(&json!({})));
    let code = match args.as_ref().map(|a| opt_str(a, "code")) {
        Ok(Some(code)) => code.to_string(),
        Ok(None) => return (Output::from(json!({"error": "missing required argument \"code\""})), false, false),
        Err(e) => return (Output::from(json!({"error": e})), false, false),
    };
    let mut run = code::Run::start(code, defs.to_vec());
    let (mut images, mut end, mut ran, mut said) = (Vec::new(), false, false, false);
    while let Some(call) = run.next().await {
        let name = call.name.as_str();
        let args = parse_args(if call.args == "null" { "" } else { &call.args }).map_err(|_| "pass one object of arguments".to_string());
        let refused = if call.n > MAX_CALLS {
            Some(format!("more than {MAX_CALLS} tool calls in one run_code"))
        } else if end {
            Some("not run: the turn has ended".into())
        } else {
            let schema = defs.iter().any(|d| d["name"] == name).then(|| tools.get(name)).flatten().map(|t| t.schema());
            match (schema, &args) {
                (None, _) => Some("no such function; use tools.search()".into()),
                (Some(s), Ok(a)) => unknown_arg(&s, a).map(|k| format!("no argument \"{k}\"; expected arguments like {}", crate::tool::example_args(&s))),
                _ => None,
            }
        };
        let nested = ToolCall {
            id: format!("{}.{}", c.id, call.n),
            kind: "function".into(),
            function: crate::llm::FunctionCall { name: call.name.clone(), arguments: call.args.clone() },
        };
        let o = match refused {
            Some(why) => Output::from(json!({"error": why})),
            None => {
                out.calls.push((call.name.clone(), call.args.clone()));
                said |= name == "reply";
                let (o, did) = dispatch(tools, ctx, hooks, &nested, args, known).await;
                ran |= did;
                o
            }
        };
        hooks.on_tool_result(&nested, &o.value, o.images.len());
        end |= o.end;
        images.extend(o.images);
        run.settle(&call, o.value);
    }
    (Output { value: run.finish(), images, end }, ran, said)
}

/// Runs one tool call. Never fails: errors become `{"error": ...}` for the model.
/// The bool says whether the tool ran (its own error counts as running).
async fn dispatch<C: Send, H: Hooks>(tools: &Toolbox<C>, ctx: &mut C, hooks: &mut H, c: &ToolCall, args: Result<Value, String>, known: &[String]) -> (Output, bool) {
    let err = |e: String| (Output::from(json!({"error": e})), false);
    let Some(tool) = tools.get(&c.function.name) else {
        return err(format!("unknown tool: {}; the tools are: {}", c.function.name, known.join(", ")));
    };
    let schema = tool.schema();
    let args = match args {
        Ok(mut a) => {
            numbers_to_strings(&schema, &mut a);
            a
        }
        Err(e) => return err(format!("{e}; expected arguments like {}", crate::tool::example_args(&schema))),
    };
    hooks.on_tool_start(c, &args);
    if let Err(e) = check_args(&schema, &args) {
        return err(e);
    }
    if tool.needs_approval(&args) && !hooks.approve(c, &args).await {
        return err(DECLINED.into());
    }
    match tool.call(ctx, args).await {
        Ok(o) => (o, true),
        Err(e) => (err(e.to_string()).0, true),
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
            Ok(Output { value: json!({"ok": true}), images: vec![Part::image("image/png", b"x")], end: false })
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
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut h, &LoopConfig { coach: false, require_answer: false, ..Default::default() }).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(h.log[0], r#"done -> {"error":"say something first"} (0 img)"#);
        assert_eq!(o.calls.len(), 2);
    }

    /// An app's own `done`: refuses once through its result, then ends the turn.
    struct OwnDone;
    #[async_trait]
    impl Tool<Vec<String>> for OwnDone {
        fn schema(&self) -> Value {
            function("done", "Mine.", json!({"mood": {"type": "string"}}), &["mood"])
        }
        async fn call(&self, ctx: &mut Vec<String>, args: Value) -> Result<Output> {
            ctx.push(req_str(&args, "mood")?.into());
            anyhow::ensure!(ctx.len() > 1, "not yet");
            Ok(Output { end: true, ..json!({"ok": true}).into() })
        }
    }

    #[tokio::test]
    async fn an_app_tool_ends_the_turn_and_replaces_done() {
        let done = |mood: Value| reply(vec![call("done", json!({"mood": mood}))]);
        let llm = ScriptedLlm::new(vec![done(json!("a")), reply(vec![call("done", json!({"mood": 7})), call("add", json!({"note": "same round"}))])]);
        let (mut msgs, mut ctx, mut h) = (vec![Message::new("user", "go")], Vec::new(), Rec::default());
        let mut tb = tools();
        tb.add(OwnDone);
        let o = run(&llm, &mut msgs, &tb, &mut ctx, &mut h, &LoopConfig::default()).await.unwrap();
        assert_eq!((o.end, o.steps), (EndReason::Done, 2));
        assert_eq!(ctx, ["a", "7", "same round"], "the number arrives as a string; the round is finished");
        assert_eq!(msgs[2].text(), r#"{"error":"not yet"}"#, "neither SILENT_DONE nor the built-in done");
    }

    #[tokio::test]
    async fn a_turn_without_a_reader_may_end_silently() {
        let llm = ScriptedLlm::new(vec![reply(vec![call("done", json!({"summary": "s"}))])]);
        let cfg = LoopConfig { require_answer: false, ..Default::default() };
        let o = run(&llm, &mut vec![Message::new("user", "go")], &tools(), &mut Vec::new(), &mut NoHooks, &cfg).await.unwrap();
        assert_eq!((o.end, o.steps), (EndReason::Done, 1));
    }

    #[tokio::test]
    async fn approval_gates_and_images_follow_tool_results() {
        let llm = ScriptedLlm::new(vec![reply(vec![call("risky", json!({}))]), reply(vec![call("risky", json!({}))]), text("ok")]);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let mut h = Rec::default();
        run(&llm, &mut msgs, &tools(), &mut ctx, &mut h, &LoopConfig { max_steps: 1, done_tool: false, ..Default::default() }).await.unwrap();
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
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut NoHooks, &LoopConfig { max_steps: 2, ..Default::default() }).await.unwrap();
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

    #[tokio::test]
    async fn repeated_calls_are_blocked() {
        let same = || reply(vec![call("add", json!({"note": "a"}))]);
        let llm = ScriptedLlm::new(vec![same(), same(), same(), reply(vec![call("add", json!({"note": "b"}))]), text("ok")]);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut NoHooks, &LoopConfig::default()).await.unwrap();
        assert_eq!(ctx, ["a", "a", "b"], "the third identical call does not run");
        assert_eq!(o.blocked, 1);
        assert!(msgs[5].text().contains("already ran 2 times in a row"), "{}", msgs[5].text());

        let llm = ScriptedLlm::new(vec![same(), same(), same(), text("ok")]);
        let mut ctx = Vec::new();
        run(&llm, &mut vec![], &tools(), &mut ctx, &mut NoHooks, &LoopConfig { max_repeats: 0, ..Default::default() }).await.unwrap();
        assert_eq!(ctx.len(), 3, "0 turns the block off");
    }

    #[tokio::test]
    async fn malformed_calls_are_repaired_and_counted() {
        let fenced = ToolCall {
            id: "x".into(),
            kind: "function".into(),
            function: crate::llm::FunctionCall { name: "Add".into(), arguments: "```json\n{\"note\": \"a\",}\n```".into() },
        };
        let llm = ScriptedLlm::new(vec![
            reply(vec![fenced]),
            text("<tool_call>{\"name\": \"add\", \"arguments\": {\"note\": \"b\"}}</tool_call>"),
            text("<tool_call>{\"name\": \"done\", \"arguments\": {\"summary\": \"added two\"}}</tool_call>"),
        ]);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let o =
            run(&llm, &mut msgs, &tools(), &mut ctx, &mut NoHooks, &LoopConfig { coach: false, require_answer: false, ..Default::default() }).await.unwrap();
        assert_eq!(ctx, ["a", "b"]);
        assert_eq!(o.repairs, 3);
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(o.summary.as_deref(), Some("added two"));
        assert_eq!(msgs[0].tool_calls.as_ref().unwrap()[0].function.arguments, r#"{"note":"a"}"#, "history holds the repaired call");

        let mut ctx = Vec::new();
        let raw = ToolCall {
            id: "y".into(),
            kind: "function".into(),
            function: crate::llm::FunctionCall { name: "add".into(), arguments: "```{\"note\":\"z\"}```".into() },
        };
        let llm2 = ScriptedLlm::new(vec![reply(vec![raw]), text("ok")]);
        let o = run(&llm2, &mut vec![], &tools(), &mut ctx, &mut NoHooks, &LoopConfig { repair: false, ..Default::default() }).await.unwrap();
        assert!(ctx.is_empty() && o.repairs == 0, "repair off leaves the call broken");
    }

    #[tokio::test]
    async fn bad_arguments_are_explained_and_kept_out_of_history() {
        let broken =
            ToolCall { id: "x".into(), kind: "function".into(), function: crate::llm::FunctionCall { name: "add".into(), arguments: "{note: a".into() } };
        let llm = ScriptedLlm::new(vec![reply(vec![broken]), reply(vec![call("add", json!({"text": "a"}))]), text("ok")]);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        run(&llm, &mut msgs, &tools(), &mut ctx, &mut NoHooks, &LoopConfig::default()).await.unwrap();
        assert!(ctx.is_empty());
        assert_eq!(msgs[0].tool_calls.as_ref().unwrap()[0].function.arguments, "{}", "servers re-parse history");
        let e = msgs[1].text();
        assert!(e.contains("invalid arguments JSON") && e.contains("you sent: {note: a") && e.contains(r#"{\"note\": \"<string>\"}"#), "{e}");
        let e = msgs[3].text();
        assert!(e.contains(r#"missing required argument \"note\""#), "{e}");
    }

    #[tokio::test]
    async fn coach_notes_rounds_left_and_an_empty_reply() {
        let llm = ScriptedLlm::new(vec![
            text(""),
            reply(vec![call("add", json!({"note": "1"}))]),
            reply(vec![call("add", json!({"note": "2"}))]),
            reply(vec![call("add", json!({"note": "3"}))]),
        ]);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let o = run(&llm, &mut msgs, &tools(), &mut ctx, &mut NoHooks, &LoopConfig { max_steps: 4, ..Default::default() }).await.unwrap();
        assert_eq!(o.end, EndReason::MaxSteps);
        assert_eq!(msgs[1].text(), EMPTY_REPLY);
        let note = msgs.iter().find(|m| m.text().contains("rounds left")).unwrap();
        assert_eq!(note.text(), "(system) 2 rounds left in this turn: stop exploring; give your answer and call done.");
        let seen = llm.seen.lock().unwrap();
        assert!(seen[2].0.last().unwrap().text().contains("2 rounds left"), "the note comes right before round 3");
    }

    #[tokio::test]
    async fn done_before_any_answer_is_refused_once() {
        let llm = ScriptedLlm::new(vec![
            reply(vec![call("add", json!({"note": "a"}))]),
            reply(vec![call("done", json!({"summary": "x"}))]),
            reply(vec![call("reply", json!({"text": "saved"})), call("done", json!({"summary": "x"}))]),
        ]);
        let mut t = tools();
        struct Reply;
        #[async_trait]
        impl Tool<Vec<String>> for Reply {
            fn schema(&self) -> Value {
                reply_schema()
            }
            async fn call(&self, _: &mut Vec<String>, _: Value) -> Result<Output> {
                Ok(json!({"ok": true}).into())
            }
        }
        t.add(Reply);
        let (mut msgs, mut ctx) = (vec![], Vec::new());
        let o = run(&llm, &mut msgs, &t, &mut ctx, &mut NoHooks, &LoopConfig::default()).await.unwrap();
        assert_eq!(o.end, EndReason::Done);
        assert_eq!(o.steps, 3);
        assert!(msgs[3].text().contains("you have not answered the user"), "{}", msgs[3].text());

        // refused once only: a model that still will not answer can end
        let llm = ScriptedLlm::new(vec![reply(vec![call("done", json!({}))]), reply(vec![call("done", json!({}))])]);
        let o = run(&llm, &mut vec![], &tools(), &mut Vec::new(), &mut NoHooks, &LoopConfig::default()).await.unwrap();
        assert_eq!((o.end, o.steps), (EndReason::Done, 2));
        // text before done counts as an answer
        let llm = ScriptedLlm::new(vec![Message { tool_calls: Some(vec![call("done", json!({}))]), ..text("hi") }]);
        let o = run(&llm, &mut vec![], &tools(), &mut Vec::new(), &mut NoHooks, &LoopConfig::default()).await.unwrap();
        assert_eq!(o.steps, 1);
    }

    #[test]
    fn notes_join_a_user_message_instead_of_following_it() {
        let mut msgs = vec![Message::new("user", NUDGE)];
        push_note(&mut msgs, "(system) b".into());
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].text(), format!("{NUDGE}\n\n(system) b"));
        msgs.push(Message::tool_result("c", "{}".into()));
        push_note(&mut msgs, "(system) c".into());
        assert_eq!(msgs.len(), 3);
    }

    #[tokio::test]
    async fn long_results_are_clipped_and_old_ones_masked() {
        struct Big;
        #[async_trait]
        impl Tool<Vec<String>> for Big {
            fn schema(&self) -> Value {
                function("big", "Big output.", json!({"i": {"type": "integer"}}), &[])
            }
            async fn call(&self, _: &mut Vec<String>, _: Value) -> Result<Output> {
                Ok(json!({"text": "x".repeat(3000)}).into())
            }
        }
        let mut t = Toolbox::new();
        t.add(Big);
        let llm = ScriptedLlm::new((0..4).map(|i| reply(vec![call("big", json!({"i": i}))])).chain([text("ok")]).collect());
        let cfg = LoopConfig { max_result_chars: 1000, context_budget: Some(800), keep_recent: 1, ..Default::default() };
        let mut msgs = vec![Message::new("user", "go")];
        let o = run(&llm, &mut msgs, &t, &mut Vec::new(), &mut NoHooks, &cfg).await.unwrap();
        assert!(o.masked >= 2, "{}", o.masked);
        let results: Vec<String> = msgs.iter().filter(|m| m.role == "tool").map(Message::text).collect();
        assert!(results[0].starts_with("[elided] older big output"));
        assert!(results[3].contains("chars cut") && results[3].chars().count() < 1100, "{}", results[3]);
        let seen = llm.seen.lock().unwrap();
        assert!(seen.iter().all(|(m, _)| approx_tokens(m) < 1200), "every request stays near the budget");
    }

    #[tokio::test]
    async fn a_tool_that_sizes_its_own_result_is_not_cut() {
        struct Sized;
        #[async_trait]
        impl Tool<Vec<String>> for Sized {
            fn schema(&self) -> Value {
                crate::tool::function("sized", "A big result.", json!({}), &[])
            }
            fn result_chars(&self) -> usize {
                5000
            }
            async fn call(&self, _: &mut Vec<String>, _: Value) -> Result<Output> {
                Ok(json!({"text": "x".repeat(3000)}).into())
            }
        }
        let mut t = Toolbox::new();
        t.add(Sized);
        let llm = ScriptedLlm::new(vec![reply(vec![call("sized", json!({}))]), text("ok")]);
        let cfg = LoopConfig { max_result_chars: 1000, ..Default::default() };
        let mut msgs = vec![Message::new("user", "go")];
        run(&llm, &mut msgs, &t, &mut Vec::new(), &mut NoHooks, &cfg).await.unwrap();
        assert!(msgs.iter().any(|m| m.role == "tool" && m.text().len() > 3000 && !m.text().contains("chars cut")));
    }

    /// Hands out scripted late results: one list for before the rounds, one for the turn's end.
    struct Late {
        rounds: Vec<Option<&'static str>>,
        end: Vec<&'static str>,
    }
    #[async_trait]
    impl Hooks for Late {
        async fn late(&mut self) -> Option<String> {
            (!self.rounds.is_empty()).then(|| self.rounds.remove(0)).flatten().map(String::from)
        }
        async fn late_at_end(&mut self) -> Option<String> {
            (!self.end.is_empty()).then(|| self.end.remove(0).to_string())
        }
    }

    #[tokio::test]
    async fn late_results_come_before_the_next_round_and_hold_the_end() {
        let note = |n: &str| reply(vec![call("add", json!({"note": n}))]);
        let done = || reply(vec![call("done", json!({"summary": "x"}))]);
        let llm = ScriptedLlm::new(vec![text("ok"), note("a"), note("a"), note("a"), done(), done()]);
        let mut tools = Toolbox::new();
        tools.add(Add);
        let mut msgs = vec![Message::new("user", "go")];
        let mut hooks = Late { rounds: vec![None, Some("one"), None, Some("two")], end: vec!["three"] };
        let cfg = LoopConfig { nudge: Some(NUDGE.into()), coach: false, require_answer: false, ..Default::default() };
        let mut ctx = Vec::new();
        let out = run(&llm, &mut msgs, &tools, &mut ctx, &mut hooks, &cfg).await.unwrap();
        assert_eq!((out.end, out.steps, out.blocked), (EndReason::Done, 6, 0));
        let seen = llm.seen.lock().unwrap();
        // one user message with the nudge, not two in a row
        assert_eq!(seen[1].0.last().unwrap().text(), format!("{LATE_RESULTS}\none\n\n{NUDGE}"));
        assert_eq!(seen[3].0.last().unwrap().text(), format!("{LATE_RESULTS}\ntwo"));
        let last = &seen[5].0;
        assert!(last[last.len() - 2].text().contains("not done yet"));
        assert_eq!(last.last().unwrap().text(), format!("{LATE_RESULTS}\nthree"));
        assert_eq!(ctx.len(), 3);
    }

    #[tokio::test]
    async fn done_waits_for_open_work_before_asking_for_an_answer() {
        struct Shot(Vec<Part>);
        #[async_trait]
        impl Hooks for Shot {
            async fn late_at_end(&mut self) -> Option<String> {
                (!self.0.is_empty()).then(|| "shot".into())
            }
            fn late_images(&mut self) -> Vec<Part> {
                std::mem::take(&mut self.0)
            }
        }
        let done = || reply(vec![call("done", json!({"summary": "x"}))]);
        let llm = ScriptedLlm::new(vec![done(), done(), done()]);
        let mut msgs = vec![Message::new("user", "go")];
        let out = run(&llm, &mut msgs, &tools(), &mut Vec::new(), &mut Shot(vec![Part::image("image/png", b"x")]), &LoopConfig::default()).await.unwrap();
        assert_eq!((out.end, out.steps), (EndReason::Done, 3));
        assert!(msgs[2].text().contains(LATE_DONE), "{}", msgs[2].text());
        assert_eq!(msgs[3].text(), format!("{LATE_RESULTS}\nshot"));
        assert!(matches!(&msgs[4].content, Some(Content::Parts(p)) if p.len() == 2) && msgs[4].text() == "[images returned by late results]");
        assert!(msgs[6].text().contains(SILENT_DONE), "{}", msgs[6].text());
    }

    struct Say;
    #[async_trait]
    impl Tool<Vec<String>> for Say {
        fn schema(&self) -> Value {
            reply_schema()
        }
        async fn call(&self, _: &mut Vec<String>, _: Value) -> Result<Output> {
            Ok(json!({"ok": true}).into())
        }
    }

    /// One follow-up, sent while the first round runs.
    #[derive(Default)]
    struct Follow(Option<&'static str>, usize);
    #[async_trait]
    impl Hooks for Follow {
        fn follow_up_pending(&self) -> bool {
            self.0.is_some()
        }
        async fn follow_ups(&mut self) -> Vec<Message> {
            self.1 += 1;
            if self.1 == 1 {
                return Vec::new();
            }
            self.0.take().map(|t| Message::new("user", t)).into_iter().collect()
        }
    }

    #[tokio::test]
    async fn a_follow_up_is_answered_before_the_turn_ends() {
        let say = |t: &str| reply(vec![call("reply", json!({"text": t}))]);
        let done = || reply(vec![call("done", json!({"summary": "x"}))]);
        // done comes with the follow-up still waiting, and again right after it: that needs a new answer
        let llm = ScriptedLlm::new(vec![reply(vec![call("reply", json!({"text": "a"})), call("done", json!({"summary": "x"}))]), done(), say("b"), done()]);
        let mut t = tools();
        t.add(Say);
        let mut msgs = vec![Message::new("user", "go")];
        let cfg = LoopConfig { nudge: Some(NUDGE.into()), coach: false, ..Default::default() };
        let out = run(&llm, &mut msgs, &t, &mut Vec::new(), &mut Follow(Some("also this"), 0), &cfg).await.unwrap();
        assert_eq!((out.end, out.steps), (EndReason::Done, 4));
        assert_eq!(llm.seen.lock().unwrap()[1].0.last().unwrap().text(), "also this");
        assert!(msgs.iter().any(|m| m.text().contains(SILENT_DONE)));
    }

    #[derive(Default)]
    struct Reports(Vec<usize>);
    #[async_trait]
    impl Hooks for Reports {
        fn on_report(&mut self, step: usize) {
            self.0.push(step);
        }
    }

    #[tokio::test]
    async fn asks_for_a_report_then_offers_only_reply() {
        let add = |i: usize| reply(vec![call("add", json!({"note": i.to_string()}))]);
        let llm = ScriptedLlm::new(vec![add(1), add(2), add(3), add(4), reply(vec![call("reply", json!({"text": "half way"}))]), add(5), reply(vec![call("done", json!({"summary": "ok"}))])]);
        let mut t = tools();
        t.add(Say);
        let cfg = LoopConfig { max_steps: usize::MAX, report_every: 3, stall_rounds: 3, coach: false, ..Default::default() };
        let (mut msgs, mut ctx, mut h) = (vec![Message::new("user", "go")], Vec::new(), Reports::default());
        let o = run(&llm, &mut msgs, &t, &mut ctx, &mut h, &cfg).await.unwrap();
        assert_eq!((o.end, o.steps, o.quiet), (EndReason::Done, 7, 2));
        assert_eq!(h.0, vec![4], "asked once, at the fourth round");
        let offered: Vec<Vec<String>> = llm.seen.lock().unwrap().iter().map(|s| s.1.clone()).collect();
        assert_eq!(offered[3].len(), offered[0].len(), "the asking round still offers everything");
        assert_eq!(offered[4], vec!["reply".to_string()], "ignored: only reply next");
        assert_eq!(offered[5], offered[0]);
    }

    #[tokio::test]
    async fn rounds_without_a_tool_run_stall() {
        let bad = || reply(vec![call("nope", json!({}))]);
        let llm = ScriptedLlm::new(vec![reply(vec![call("add", json!({"note": "a"}))]), bad(), text("hm"), bad(), bad()]);
        let cfg = LoopConfig { max_steps: usize::MAX, stall_rounds: 3, nudge: Some(NUDGE.into()), coach: false, ..Default::default() };
        let o = run(&llm, &mut vec![], &tools(), &mut Vec::new(), &mut NoHooks, &cfg).await.unwrap();
        assert_eq!((o.end, o.steps), (EndReason::Stalled, 4));
    }

    #[cfg(feature = "code")]
    mod code_mode {
        use super::*;
        use crate::code::CodeMode;

        /// Ends the turn.
        struct Stop;
        #[async_trait]
        impl Tool<Vec<String>> for Stop {
            fn schema(&self) -> Value {
                function("stop", "Stop.", json!({}), &[])
            }
            async fn call(&self, _: &mut Vec<String>, _: Value) -> Result<Output> {
                Ok(Output { end: true, ..json!({"ok": true}).into() })
            }
        }

        async fn run_one(code: &str, direct: &[&str]) -> (Value, Vec<String>, Rec, Outcome, Vec<String>) {
            let llm = ScriptedLlm::new(vec![reply(vec![call("run_code", json!({"code": code}))]), reply(vec![call("done", json!({}))])]);
            let mut tb = tools();
            tb.add(Stop);
            let cfg = LoopConfig {
                code: Some(CodeMode { direct: direct.iter().map(|s| s.to_string()).collect(), ..Default::default() }),
                require_answer: false,
                ..Default::default()
            };
            let (mut msgs, mut ctx, mut h) = (vec![Message::new("user", "go")], Vec::new(), Rec::default());
            let o = run(&llm, &mut msgs, &tb, &mut ctx, &mut h, &cfg).await.unwrap();
            let names = llm.seen.lock().unwrap()[0].1.clone();
            (serde_json::from_str(&msgs[2].text()).unwrap(), ctx, h, o, names)
        }

        #[tokio::test]
        async fn calls_run_as_functions_and_direct_tools_stay() {
            let (v, ctx, h, o, names) = run_one("const r = await add({note: 'a'}); add({note: 'b'}); return [r.ok, add({note: 'c'})]", &["stop"]).await;
            assert_eq!(names, ["run_code", "stop", "done"]);
            assert_eq!(ctx, ["a", "b", "c"]);
            assert_eq!(v, json!({"ok": true, "result": [true, {"ok": true}], "other_calls": [{"tool": "add", "result": {"ok": true}}]}));
            assert_eq!(h.log.len(), 5, "three calls, run_code, done: {:?}", h.log);
            assert_eq!(o.calls.iter().filter(|c| c.0 == "add").count(), 3);
        }

        #[tokio::test]
        async fn errors_throw_and_report_what_ran() {
            let (v, ctx, ..) = run_one("await add({note: 'a'}); await add({nope: 1})", &[]).await;
            assert_eq!(ctx, ["a"]);
            assert!(v["error"].as_str().unwrap().contains("no argument \"nope\""), "{v}");
            assert_eq!(v["other_calls"][0]["result"], json!({"ok": true}));
            let (v, ctx, ..) = run_one("await add({note: 1234567890123456789})", &[]).await;
            assert!(ctx.is_empty() && v["error"].as_str().unwrap().contains("pass it as a string"), "{v}");
            let (v, ctx, ..) = run_one("await add({note: 'a'}); )(", &[]).await;
            assert!(ctx.is_empty() && v["error"].is_string(), "a syntax error runs nothing: {v}");
        }

        #[tokio::test]
        async fn approval_images_and_end_work_from_code() {
            let (v, ctx, h, ..) = run_one("await risky({})", &[]).await;
            assert!(ctx.is_empty() && h.log.contains(&"approve? risky".to_string()), "{v} {:?}", h.log);
            let (v, ctx, _, o, _) = run_one("await stop({}); await add({note: 'late'})", &[]).await;
            assert_eq!((o.end, o.steps), (EndReason::Done, 1));
            assert!(ctx.is_empty() && v["error"].as_str().unwrap().contains("the turn has ended"), "{v}");
        }
    }
}
