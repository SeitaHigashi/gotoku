//! `spawn_agent`: a tool that runs a coding sub-agent on a focused task and returns its report.
//!
//! The sub-thread is a separate conversation: its own system prompt (a coding agent, not a personal
//! assistant), its own [`Workspace`] tools ([`crate::code`]) and its own tool loop. The parent sees
//! only the report, so a long exploration or a pile of file contents never enters its context; that
//! is the point for models with a short window.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::agent::{run, EndReason, Hooks, LoopConfig};
use crate::code::{code_tools, Workspace};
use crate::llm::{Llm, Message, ToolCall};
use crate::tool::{function, opt_str, req_str, Output, Tool};

/// The default system prompt of the sub-agent.
pub const CODING_PROMPT: &str = "You are a coding agent working in a project directory. You get one task from another agent and carry it out with your tools, then report back.\n\
- Look before you change: list_dir and grep to find the code, read_file to read it. Do not guess file contents.\n\
- Make small, exact changes with edit_file; use write_file only for new files.\n\
- Check your work: run the project's build or tests with bash when it has them, and fix what fails.\n\
- Stay on the task. Do not change unrelated files.\n\
- When finished, call done with a one-line summary, after writing a short report as text: what you changed (files), what you ran and its result, anything left undone.";

/// Called with a short line for each tool call the sub-agent makes (for logging or progress display).
pub type OnEvent = Arc<dyn Fn(&str) + Send + Sync>;

pub struct SubAgentConfig {
    /// LLM rounds the sub-agent may take.
    pub max_steps: usize,
    /// Give it `bash` (unsandboxed; see [`crate::code`]).
    pub allow_bash: bool,
    /// Ask the user (through the parent's `approve` hook) before the sub-agent is started. Its own
    /// file writes and commands are not asked about one by one.
    pub approval: bool,
    pub system_prompt: String,
    /// See [`LoopConfig::context_budget`]; the sub-agent reads files, so set it for small windows.
    pub context_budget: Option<usize>,
    pub on_event: Option<OnEvent>,
}

impl Default for SubAgentConfig {
    fn default() -> Self {
        Self { max_steps: 30, allow_bash: true, approval: true, system_prompt: CODING_PROMPT.into(), context_budget: None, on_event: None }
    }
}

/// The `spawn_agent` tool. Add it to the parent's toolbox; it works with any parent context type.
pub struct SpawnAgent {
    llm: Arc<dyn Llm>,
    root: PathBuf,
    cfg: SubAgentConfig,
}

impl SpawnAgent {
    pub fn new(llm: Arc<dyn Llm>, root: impl Into<PathBuf>, cfg: SubAgentConfig) -> Self {
        Self { llm, root: root.into(), cfg }
    }

    /// Runs `task` (with optional background `context`) to the end and returns the report.
    pub async fn run_task(&self, task: &str, context: Option<&str>) -> Result<Value> {
        let mut ws = Workspace::new(&self.root)?;
        let tools = code_tools(self.cfg.allow_bash);
        let user = match context {
            Some(c) => format!("Task: {task}\n\nBackground from the requesting agent:\n{c}"),
            None => format!("Task: {task}"),
        };
        let mut msgs = vec![Message::new("system", self.cfg.system_prompt.clone()), Message::new("user", user)];
        let lc = LoopConfig { max_steps: self.cfg.max_steps, context_budget: self.cfg.context_budget, ..Default::default() };
        let mut hooks = EventHooks { on_event: self.cfg.on_event.clone() };
        let out = run(self.llm.as_ref(), &mut msgs, &tools, &mut ws, &mut hooks, &lc).await?;
        let report = msgs.iter().rev().filter(|m| m.role == "assistant").map(|m| m.text()).find(|t| !t.trim().is_empty()).unwrap_or_default();
        let status = match out.end {
            EndReason::Done | EndReason::NoToolCall => "finished",
            EndReason::MaxSteps => "ran out of steps: the work may be incomplete",
        };
        Ok(json!({
            "status": status,
            "summary": out.summary,
            "report": report.trim(),
            "files_changed": ws.changed,
            "steps": out.steps,
        }))
    }
}

struct EventHooks {
    on_event: Option<OnEvent>,
}

#[async_trait]
impl Hooks for EventHooks {
    fn on_tool_start(&mut self, call: &ToolCall, args: &Value) {
        if let Some(f) = &self.on_event {
            f(&format!("{} {}", call.function.name, crate::text::truncate(&args.to_string(), 160)));
        }
    }
}

#[async_trait]
impl<C: Send> Tool<C> for SpawnAgent {
    fn schema(&self) -> Value {
        function(
            "spawn_agent",
            "Hand a self-contained coding task to a sub-agent that works in the project directory (reads, edits and writes files, runs commands) and returns a report. Use it for work that needs many file reads or edits, so they stay out of your context. Describe the goal and what done looks like; the sub-agent does not see this conversation.",
            json!({
                "task": {"type": "string", "description": "what to do and how to tell it is done"},
                "context": {"type": "string", "description": "facts the sub-agent needs: file paths, constraints, decisions already made"},
            }),
            &["task"],
        )
    }

    fn needs_approval(&self, _args: &Value) -> bool {
        self.cfg.approval
    }

    async fn call(&self, _ctx: &mut C, args: Value) -> Result<Output> {
        Ok(self.run_task(req_str(&args, "task")?, opt_str(&args, "context")).await?.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{run, NoHooks};
    use crate::code::tests::tmp;
    use crate::testing::{call, reply, text, ScriptedLlm};
    use crate::tool::Toolbox;
    use std::sync::Mutex;

    #[tokio::test]
    async fn sub_agent_edits_files_and_reports() {
        let root = tmp("sub");
        std::fs::write(root.join("a.txt"), "hello\n").unwrap();
        // one script serves both threads in call order: parent, sub-agent x3, parent
        let llm = Arc::new(ScriptedLlm::new(vec![
            reply(vec![call("spawn_agent", json!({"task": "rename hello to bye in a.txt"}))]),
            reply(vec![call("edit_file", json!({"path": "a.txt", "old": "hello", "new": "bye"}))]),
            {
                let mut m = text("Changed a.txt: hello -> bye.");
                m.tool_calls = Some(vec![call("done", json!({"summary": "renamed"}))]);
                m
            },
            text("The sub-agent renamed it."),
        ]));
        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        let ev = events.clone();
        let cfg = SubAgentConfig { approval: false, on_event: Some(Arc::new(move |s| ev.lock().unwrap().push(s.to_string()))), ..Default::default() };
        let mut tb = Toolbox::<()>::new();
        tb.add(SpawnAgent::new(llm.clone(), &root, cfg));
        let mut msgs = vec![Message::new("user", "do it")];
        let out = run(llm.as_ref(), &mut msgs, &tb, &mut (), &mut NoHooks, &LoopConfig::default()).await.unwrap();
        assert_eq!(out.end, EndReason::NoToolCall);
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "bye\n");
        let res = msgs.iter().find(|m| m.role == "tool").unwrap().text();
        let v: Value = serde_json::from_str(&res).unwrap();
        assert_eq!(v["status"], "finished");
        assert_eq!(v["summary"], "renamed");
        assert_eq!(v["files_changed"], json!(["a.txt"]));
        assert!(v["report"].as_str().unwrap().contains("hello -> bye"));
        assert!(events.lock().unwrap()[0].starts_with("edit_file "));
        // the sub-agent got a coding prompt and the task, not the parent's conversation
        let seen = llm.seen.lock().unwrap();
        let (sub_msgs, sub_tools) = &seen[1];
        assert_eq!(sub_msgs.len(), 2);
        assert!(sub_msgs[0].text().starts_with("You are a coding agent"));
        assert!(sub_msgs[1].text().contains("rename hello"));
        assert!(sub_tools.contains(&"edit_file".to_string()) && !sub_tools.contains(&"spawn_agent".to_string()));
    }

    #[tokio::test]
    async fn spawning_asks_the_parent_hooks() {
        let tool = SpawnAgent::new(Arc::new(ScriptedLlm::new(vec![])), tmp("ask"), SubAgentConfig::default());
        assert!(Tool::<()>::needs_approval(&tool, &json!({})));
        let tool = SpawnAgent::new(Arc::new(ScriptedLlm::new(vec![])), tmp("ask2"), SubAgentConfig { approval: false, ..Default::default() });
        assert!(!Tool::<()>::needs_approval(&tool, &json!({})));
    }

    #[tokio::test]
    async fn out_of_steps_is_reported() {
        let root = tmp("steps");
        let llm = Arc::new(ScriptedLlm::new(vec![reply(vec![call("list_dir", json!({}))]), reply(vec![call("list_dir", json!({"recursive": true}))])]));
        let tool = SpawnAgent::new(llm, &root, SubAgentConfig { max_steps: 2, ..Default::default() });
        let v = tool.run_task("explore", None).await.unwrap();
        assert!(v["status"].as_str().unwrap().contains("out of steps"));
        assert_eq!(v["steps"], 2);
    }
}
