//! A node: one agent's model, prompt, tools and loop settings in one place, so an app can keep
//! several (a chat that hands out work, the threads that do it) and run any of them the same way.

use anyhow::Result;

use crate::agent::{run, Hooks, LoopConfig, Outcome};
use crate::context::{compact, Compacted};
use crate::llm::{Content, Llm, Message};
use crate::tool::Toolbox;

pub struct Node<'a, C: Send> {
    pub llm: &'a dyn Llm,
    /// The system prompt. Empty: `msgs` is run as it is.
    pub system: String,
    pub tools: Toolbox<C>,
    pub config: LoopConfig,
}

impl<C: Send> Node<'_, C> {
    /// Runs one turn on `msgs` (see [`run`]) under this node's system prompt, which is put first, in
    /// place of a `system` message already there.
    pub async fn run<H: Hooks>(&self, msgs: &mut Vec<Message>, ctx: &mut C, hooks: &mut H) -> Result<Outcome> {
        if !self.system.is_empty() {
            match msgs.first_mut() {
                Some(m) if m.role == "system" => m.content = Some(Content::Text(self.system.clone())),
                _ => msgs.insert(0, Message::new("system", self.system.as_str())),
            }
        }
        run(self.llm, msgs, &self.tools, ctx, hooks, &self.config).await
    }

    /// [`compact`] with this node's model.
    pub async fn compact(&self, msgs: &[Message], keep: usize, previous: &str, focus: &str) -> Result<Option<Compacted>> {
        compact(self.llm, msgs, keep, previous, focus).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::NoHooks;
    use crate::testing::{text, ScriptedLlm};

    #[tokio::test]
    async fn run_puts_the_system_prompt_first_once() {
        let llm = ScriptedLlm::new(vec![text("a"), text("b")]);
        let mut node: Node<()> = Node { llm: &llm, system: "one".into(), tools: Toolbox::new(), config: LoopConfig::default() };
        let mut msgs = vec![Message::new("user", "hi")];
        node.run(&mut msgs, &mut (), &mut NoHooks).await.unwrap();
        node.system = "two".into();
        node.run(&mut msgs, &mut (), &mut NoHooks).await.unwrap();
        let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "assistant"]);
        assert_eq!(msgs[0].text(), "two");
    }
}
