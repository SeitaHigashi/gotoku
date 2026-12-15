//! Tools: a schema plus a handler. One file per tool group in the app, each returning its tools.

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::llm::Part;

/// What a tool returns: a JSON value for the model, and images to show it.
///
/// OpenAI-compatible servers only take text in `role: "tool"` messages, so the loop sends
/// images in a `user` message right after the tool results.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Output {
    pub value: Value,
    pub images: Vec<Part>,
}

impl From<Value> for Output {
    fn from(value: Value) -> Self {
        Self { value, images: Vec::new() }
    }
}

/// A tool the model can call. `C` is the app's per-turn context.
#[async_trait]
pub trait Tool<C: Send>: Send + Sync {
    /// The OpenAI `{"type":"function","function":{...}}` schema; build it with [`function`].
    fn schema(&self) -> Value;

    /// True when this call changes something outside the agent and needs the user's OK first.
    fn needs_approval(&self, _args: &Value) -> bool {
        false
    }

    /// Runs the call. An `Err` becomes `{"error": ...}` for the model, not a failed turn.
    async fn call(&self, ctx: &mut C, args: Value) -> Result<Output>;

    fn name(&self) -> String {
        self.schema()["function"]["name"].as_str().unwrap_or_default().to_string()
    }
}

/// The tools of one turn.
pub struct Toolbox<C: Send> {
    tools: Vec<Box<dyn Tool<C>>>,
}

impl<C: Send> Default for Toolbox<C> {
    fn default() -> Self {
        Self { tools: Vec::new() }
    }
}

impl<C: Send> Toolbox<C> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, t: impl Tool<C> + 'static) -> &mut Self {
        self.tools.push(Box::new(t));
        self
    }

    pub fn extend(&mut self, ts: Vec<Box<dyn Tool<C>>>) -> &mut Self {
        self.tools.extend(ts);
        self
    }

    pub fn schemas(&self) -> Vec<Value> {
        self.tools.iter().map(|t| t.schema()).collect()
    }

    pub fn get(&self, name: &str) -> Option<&dyn Tool<C>> {
        self.tools.iter().find(|t| t.name() == name).map(|b| b.as_ref())
    }

    pub fn names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name()).collect()
    }
}

/// A function tool schema.
pub fn function(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }
    })
}

/// Parses raw model arguments into a JSON object (empty means `{}`).
pub fn parse_args(raw: &str) -> Result<Value> {
    let args: Value = if raw.trim().is_empty() { json!({}) } else { serde_json::from_str(raw).map_err(|e| anyhow!("invalid arguments JSON: {e}"))? };
    if !args.is_object() {
        return Err(anyhow!("invalid arguments: expected a JSON object"));
    }
    Ok(args)
}

pub fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key).and_then(Value::as_str).ok_or_else(|| anyhow!("missing {key}"))
}

/// A string argument that is absent, null or blank reads as `None`.
pub fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
}

/// A positive integer id given as a number or a numeric string; absent, null or blank is `None`.
pub fn opt_id(args: &Value, key: &str) -> Result<Option<u64>> {
    match args.get(key) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) if s.trim().is_empty() => return Ok(None),
        Some(Value::String(s)) => s.trim().parse::<u64>().ok().filter(|&id| id != 0).map(Some),
        Some(Value::Number(n)) => n.as_u64().filter(|&id| id != 0).map(Some),
        Some(_) => None,
    }
    .ok_or_else(|| anyhow!("{key} must be a non-zero numeric id"))
}

pub fn req_id(args: &Value, key: &str) -> Result<u64> {
    opt_id(args, key)?.ok_or_else(|| anyhow!("missing {key}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Echo;

    #[async_trait]
    impl Tool<()> for Echo {
        fn schema(&self) -> Value {
            function("echo", "Echo back.", json!({"text": {"type": "string"}}), &["text"])
        }
        async fn call(&self, _: &mut (), args: Value) -> Result<Output> {
            Ok(json!({"text": req_str(&args, "text")?}).into())
        }
    }

    #[test]
    fn args_parsing() {
        assert_eq!(parse_args("  ").unwrap(), json!({}));
        assert!(parse_args("[1]").is_err());
        assert!(parse_args("{bad").is_err());
        let a = json!({"a": "12", "b": 3, "c": "x", "d": "", "e": 0});
        assert_eq!(opt_id(&a, "a").unwrap(), Some(12));
        assert_eq!(req_id(&a, "b").unwrap(), 3);
        assert!(opt_id(&a, "c").is_err());
        assert_eq!(opt_id(&a, "d").unwrap(), None);
        assert!(opt_id(&a, "e").is_err());
        assert_eq!(opt_str(&a, "d"), None);
    }

    #[tokio::test]
    async fn toolbox_finds_by_name() {
        let mut tb = Toolbox::<()>::new();
        tb.add(Echo);
        assert_eq!(tb.names(), ["echo"]);
        let out = tb.get("echo").unwrap().call(&mut (), json!({"text": "hi"})).await.unwrap();
        assert_eq!(out.value["text"], "hi");
        assert!(tb.get("nope").is_none());
    }
}
