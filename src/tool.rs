//! Tools: a schema plus a handler. One file per tool group in the app, each returning its tools.

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::llm::Part;

/// What a tool returns: a JSON value for the model, images to show it, and whether the turn is over.
///
/// OpenAI-compatible servers only take text in `role: "tool"` messages, so the loop sends
/// images in a `user` message right after the tool results.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Output {
    pub value: Value,
    pub images: Vec<Part>,
    /// Ends the turn as [`crate::agent::EndReason::Done`] once this round's calls have run. The tool has
    /// the last word: the end hooks are not asked, so return an `Err` to refuse the end instead.
    pub end: bool,
}

impl From<Value> for Output {
    fn from(value: Value) -> Self {
        Self { value, images: Vec::new(), end: false }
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

    /// Chars of a result the loop leaves whole when that is more than `LoopConfig::max_result_chars`: for a tool that
    /// sizes its own answer. A tool that wraps another must pass this on.
    fn result_chars(&self) -> usize {
        0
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

    /// Adds a tool. It replaces one with the same name, so an app can swap in its own version.
    pub fn add(&mut self, t: impl Tool<C> + 'static) -> &mut Self {
        self.put(Box::new(t));
        self
    }

    fn put(&mut self, t: Box<dyn Tool<C>>) {
        let name = t.name();
        match self.tools.iter_mut().find(|o| o.name() == name) {
            Some(old) => *old = t,
            None => self.tools.push(t),
        }
    }

    pub fn extend(&mut self, ts: Vec<Box<dyn Tool<C>>>) -> &mut Self {
        ts.into_iter().for_each(|t| self.put(t));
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
    let mut schema = json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": null, "required": required},
        }
    });
    // moved in: json! would copy it
    schema["function"]["parameters"]["properties"] = properties;
    schema
}

/// Parses raw model arguments into a JSON object (empty means `{}`).
pub fn parse_args(raw: &str) -> Result<Value> {
    let args: Value = if raw.trim().is_empty() { json!({}) } else { serde_json::from_str(raw).map_err(|e| anyhow!("invalid arguments JSON: {e}"))? };
    if !args.is_object() {
        return Err(anyhow!("invalid arguments: expected a JSON object"));
    }
    Ok(args)
}

/// Checks `args` against a function schema's `parameters`: required keys present (not null), and
/// top-level values of the declared JSON type (`integer` and `number` also accept numeric strings, as
/// [`opt_id`] does) and in `enum` when one is given. The error names the problem and shows the expected
/// shape, so a small model can fix its next call instead of guessing (tool errors as instructions,
/// Anthropic "Writing effective tools for agents", 2025).
pub fn check_args(schema: &Value, args: &Value) -> std::result::Result<(), String> {
    let params = &schema["function"]["parameters"];
    let props = params["properties"].as_object();
    let mut problems = Vec::new();
    for key in params["required"].as_array().map(Vec::as_slice).unwrap_or_default().iter().filter_map(Value::as_str) {
        if args.get(key).is_none_or(Value::is_null) {
            problems.push(format!("missing required argument \"{key}\""));
        }
    }
    for (key, spec) in props.into_iter().flatten() {
        let Some(v) = args.get(key).filter(|v| !v.is_null()) else { continue };
        let numeric_str = v.as_str().is_some_and(|s| s.trim().parse::<f64>().is_ok());
        let ok = match spec["type"].as_str() {
            Some("string") => v.is_string(),
            Some("integer") => v.is_i64() || v.is_u64() || numeric_str,
            Some("number") => v.is_number() || numeric_str,
            Some("boolean") => v.is_boolean(),
            Some("array") => v.is_array(),
            Some("object") => v.is_object(),
            _ => true,
        };
        if !ok {
            problems.push(format!("argument \"{key}\" must be a {}", spec["type"].as_str().unwrap_or("value")));
        } else if let Some(allowed) = spec["enum"].as_array().filter(|a| !a.contains(v)) {
            let list: Vec<String> = allowed.iter().map(Value::to_string).collect();
            problems.push(format!("argument \"{key}\" must be one of {}", list.join(", ")));
        }
    }
    if problems.is_empty() {
        return Ok(());
    }
    Err(format!("{}; expected arguments like {}", problems.join("; "), example_args(schema)))
}

/// Turns numbers into strings where the schema wants a string: models often write an id as a number.
pub fn numbers_to_strings(schema: &Value, args: &mut Value) {
    for (key, spec) in schema["function"]["parameters"]["properties"].as_object().into_iter().flatten() {
        if let Some(v) = args.get_mut(key).filter(|v| v.is_number() && spec["type"] == "string") {
            *v = v.to_string().into();
        }
    }
}

/// A one-line sketch of a function's arguments, e.g. `{"query": "<string>", "count": <integer>}`.
pub fn example_args(schema: &Value) -> String {
    let params = &schema["function"]["parameters"];
    let required: Vec<&str> = params["required"].as_array().map(Vec::as_slice).unwrap_or_default().iter().filter_map(Value::as_str).collect();
    let fields: Vec<String> = params["properties"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, spec)| {
            let v = match spec["type"].as_str() {
                Some("string") => match spec["enum"].as_array() {
                    Some(e) => e.iter().map(Value::to_string).collect::<Vec<_>>().join("|"),
                    None => "\"<string>\"".to_string(),
                },
                Some(t) => format!("<{t}>"),
                None => "<value>".to_string(),
            };
            let opt = if required.contains(&k.as_str()) { "" } else { " (optional)" };
            format!("\"{k}\": {v}{opt}")
        })
        .collect();
    format!("{{{}}}", fields.join(", "))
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

    #[test]
    fn args_are_checked_against_the_schema() {
        let s = function(
            "search",
            "Search.",
            json!({"query": {"type": "string"}, "count": {"type": "integer"}, "mode": {"type": "string", "enum": ["web", "news"]}}),
            &["query"],
        );
        assert!(check_args(&s, &json!({"query": "x"})).is_ok());
        assert!(check_args(&s, &json!({"query": "x", "count": "3", "mode": "news"})).is_ok());
        let e = check_args(&s, &json!({"count": 2.5, "mode": "blog"})).unwrap_err();
        assert!(e.contains("missing required argument \"query\""), "{e}");
        assert!(e.contains("\"count\" must be a integer"), "{e}");
        assert!(e.contains("\"mode\" must be one of \"web\", \"news\""), "{e}");
        assert!(e.ends_with(r#"expected arguments like {"count": <integer> (optional), "mode": "web"|"news" (optional), "query": "<string>"}"#), "{e}");
        assert!(check_args(&s, &json!({"query": null})).is_err());
    }

    #[test]
    fn numbers_become_strings_only_where_the_schema_says_so() {
        let s = function("f", "", json!({"id": {"type": "string"}, "n": {"type": "integer"}}), &[]);
        let mut a = json!({"id": 1300000000000000001u64, "n": 2, "other": 3});
        numbers_to_strings(&s, &mut a);
        assert_eq!(a, json!({"id": "1300000000000000001", "n": 2, "other": 3}));
    }

    #[test]
    fn a_tool_replaces_one_with_the_same_name() {
        struct Named(&'static str, &'static str);
        #[async_trait]
        impl Tool<()> for Named {
            fn schema(&self) -> Value {
                function(self.0, self.1, json!({}), &[])
            }
            async fn call(&self, _: &mut (), _: Value) -> Result<Output> {
                Ok(json!({}).into())
            }
        }
        let mut tb = Toolbox::<()>::new();
        tb.add(Named("a", "old")).add(Named("b", ""));
        tb.extend(vec![Box::new(Named("a", "new"))]);
        assert_eq!(tb.names(), ["a", "b"]);
        assert_eq!(tb.get("a").unwrap().schema()["function"]["description"], "new");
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
