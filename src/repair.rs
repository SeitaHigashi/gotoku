//! Bounded repair of malformed tool calls, for small models whose output drifts from the format.
//!
//! Most tool-calling failures of sub-2B models are broken JSON: arguments wrapped in a markdown fence,
//! prose around the object, trailing commas, or the whole call written into the message text instead
//! of `tool_calls` (arXiv 2609.07370). Repair is kept narrow on purpose: it never guesses a value, only
//! recovers an object the model did write, and the loop counts every repair in
//! [`crate::agent::Outcome::repairs`] so a caller can see how much of a result came from the parser
//! (Kompally & Sethuraman, "The Parser Is Part of the Agent", NeurIPS 2026 SLM-Agents workshop).

use serde_json::Value;

use crate::llm::{FunctionCall, ToolCall};

/// Recovers a JSON object from malformed tool arguments. `None` when `raw` is already a valid object
/// (nothing to repair) or when no object can be recovered without guessing.
pub fn repair_args(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() || serde_json::from_str::<Value>(t).is_ok_and(|v| v.is_object()) {
        return None;
    }
    // a JSON string that holds the object (double-encoded arguments)
    if let Ok(Value::String(inner)) = serde_json::from_str::<Value>(t) {
        if serde_json::from_str::<Value>(&inner).is_ok_and(|v| v.is_object()) {
            return Some(inner);
        }
    }
    let body = object_span(strip_fence(t))?;
    for cand in [body.to_string(), drop_trailing_commas(body)] {
        if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(&cand) {
            return Some(v.to_string());
        }
    }
    None
}

/// The inside of a ```` ``` ```` fence (with or without a language tag), or `s` unchanged.
fn strip_fence(s: &str) -> &str {
    let Some(start) = s.find("```") else { return s };
    let after = &s[start + 3..];
    let after = after.find('\n').map_or(after, |nl| if after[..nl].trim().chars().all(char::is_alphanumeric) { &after[nl + 1..] } else { after });
    match after.find("```") {
        Some(end) => &after[..end],
        None => after,
    }
}

/// From the first `{` to its matching `}` (string-aware), or to the last `}` when unbalanced.
fn object_span(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, c) in s[start..].char_indices() {
        if in_str {
            match (esc, c) {
                (true, _) => esc = false,
                (false, '\\') => esc = true,
                (false, '"') => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..start + i + 1]);
                }
            }
            _ => {}
        }
    }
    s.rfind('}').filter(|&e| e > start).map(|e| &s[start..=e])
}

/// Removes commas that directly precede `}` or `]` outside strings.
fn drop_trailing_commas(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let (mut in_str, mut esc) = (false, false);
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if in_str {
            match (esc, c) {
                (true, _) => esc = false,
                (false, '\\') => esc = true,
                (false, '"') => in_str = false,
                _ => {}
            }
        } else if c == '"' {
            in_str = true;
        } else if c == ',' && chars[i + 1..].iter().find(|c| !c.is_whitespace()).is_some_and(|&n| n == '}' || n == ']') {
            continue;
        }
        out.push(c);
    }
    out
}

/// Maps a near-miss tool name to a known one: case, `-` for `_`, and a `functions.` prefix.
pub fn match_name<'a>(name: &str, known: &'a [String]) -> Option<&'a str> {
    let norm = |s: &str| s.trim().trim_start_matches("functions.").to_ascii_lowercase().replace('-', "_");
    let n = norm(name);
    known.iter().find(|k| norm(k) == n).map(String::as_str)
}

/// Tool calls written into the message text instead of `tool_calls`, as Hermes / Qwen style
/// `<tool_call>{"name": …, "arguments": {…}}</tool_call>` blocks, or as a reply that is only such an
/// object (optionally fenced). Only calls to `known` tools are taken. Returns the calls and the text
/// left after removing them; `None` when there is no such call.
pub fn calls_from_text(text: &str, known: &[String]) -> Option<(Vec<ToolCall>, String)> {
    let mut calls = Vec::new();
    let mut rest = String::new();
    let mut s = text;
    while let Some(open) = s.find("<tool_call>") {
        let body_start = open + "<tool_call>".len();
        let (body, next) = match s[body_start..].find("</tool_call>") {
            Some(end) => (&s[body_start..body_start + end], body_start + end + "</tool_call>".len()),
            None => (&s[body_start..], s.len()),
        };
        match parse_call(body, known) {
            Some(c) => {
                rest.push_str(&s[..open]);
                calls.push(c);
            }
            None => rest.push_str(&s[..next]),
        }
        s = &s[next..];
    }
    rest.push_str(s);
    if calls.is_empty() {
        let t = text.trim();
        let inner = strip_fence(t).trim();
        // the whole reply must be the object, so a JSON example inside prose is never run
        if inner.starts_with('{') && inner.ends_with('}') && (t.starts_with('{') || t.starts_with("```")) {
            calls.push(parse_call(inner, known)?);
            rest.clear();
        }
    }
    if calls.is_empty() {
        return None;
    }
    for (i, c) in calls.iter_mut().enumerate() {
        c.id = format!("text_call_{i}");
    }
    Some((calls, rest.trim().to_string()))
}

fn parse_call(body: &str, known: &[String]) -> Option<ToolCall> {
    let raw = body.trim();
    let v: Value = serde_json::from_str(raw).ok().or_else(|| serde_json::from_str(&repair_args(raw)?).ok())?;
    let name = match_name(v.get("name")?.as_str()?, known)?;
    let args = match v.get("arguments").or_else(|| v.get("parameters")) {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => repair_args(s).unwrap_or_else(|| s.clone()),
        Some(a) => a.to_string(),
    };
    Some(ToolCall { id: String::new(), kind: "function".into(), function: FunctionCall { name: name.into(), arguments: args } })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repairs_only_what_the_model_wrote() {
        assert_eq!(repair_args(r#"{"a":1}"#), None, "valid needs no repair");
        assert_eq!(repair_args(""), None);
        assert_eq!(repair_args("```json\n{\"a\": 1}\n```").as_deref(), Some(r#"{"a":1}"#));
        assert_eq!(repair_args("Sure! Here: {\"a\": \"}\"} hope it helps").as_deref(), Some(r#"{"a":"}"}"#));
        assert_eq!(repair_args(r#"{"a": [1, 2,], }"#).as_deref(), Some(r#"{"a":[1,2]}"#));
        assert_eq!(repair_args(r#""{\"a\":1}""#).as_deref(), Some(r#"{"a":1}"#));
        assert_eq!(repair_args("{'a': 1}"), None, "no guessing at quotes");
        assert_eq!(repair_args("[1]"), None);
        assert_eq!(repair_args(r#"{"a": "x,}"}"#), None, "already valid");
        assert_eq!(repair_args(r#"{"a": "x,}",}"#).as_deref(), Some(r#"{"a":"x,}"}"#), "commas in strings stay");
    }

    #[test]
    fn near_miss_names() {
        let known = vec!["web_search".to_string(), "done".to_string()];
        assert_eq!(match_name("Web-Search", &known), Some("web_search"));
        assert_eq!(match_name("functions.done", &known), Some("done"));
        assert_eq!(match_name("search", &known), None);
    }

    #[test]
    fn calls_written_as_text() {
        let known = vec!["add".to_string(), "done".to_string()];
        let (calls, rest) = calls_from_text(
            "Let me add it.\n<tool_call>\n{\"name\": \"add\", \"arguments\": {\"note\": \"a\"}}\n</tool_call>\n<tool_call>{\"name\":\"done\"}</tool_call>",
            &known,
        )
        .unwrap();
        assert_eq!(rest, "Let me add it.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "add");
        assert_eq!(serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(), json!({"note": "a"}));
        assert_eq!(calls[1].function.arguments, "{}");
        assert_eq!(calls[1].id, "text_call_1");

        let (calls, rest) = calls_from_text("```json\n{\"name\": \"add\", \"parameters\": \"{\\\"note\\\": \\\"b\\\"}\"}\n```", &known).unwrap();
        assert_eq!(rest, "");
        assert_eq!(serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(), json!({"note": "b"}));

        assert!(calls_from_text("<tool_call>{\"name\": \"rm\", \"arguments\": {}}</tool_call>", &known).is_none(), "unknown tools are not run");
        assert!(calls_from_text("Use {\"name\": \"add\"} like this.", &known).is_none(), "an example in prose is not a call");
        assert!(calls_from_text("plain answer", &known).is_none());
    }
}
