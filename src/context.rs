//! Keeping a turn's context small: clipping long tool results and masking old observations.
//!
//! Small local models run with short windows (often 8k–32k tokens on an 8 GB GPU), and quality drops
//! well before the window is full. Rule-based elision of old tool output matches LLM summarization at
//! about half the cost ("The Complexity Trap", arXiv 2508.21433; "An Empirical Study of Harness Design
//! for Coding Agents", arXiv 2609.20804), and needs no extra model call, which matters most when the
//! model is slow or rate limited. Masking runs only once a budget is crossed and then cuts down to the
//! most recent results in one go, so the prompt prefix (and the server's KV cache) stays stable between
//! those points instead of shifting on every step. Everything that reaches the prompt is kept byte-stable
//! for the same reason: clipping and the elision note are deterministic, already-masked results are
//! never rewritten again, and messages are only appended.

use std::collections::HashMap;

use crate::llm::{Content, Message, Part};

/// Tokens counted for one image part (its data URL is not text the model reads).
pub const IMAGE_TOKENS: usize = 1000;

/// First `head` and last `tail` chars of `s`, with a note of what was cut between them, when `s` is
/// longer than `max_chars`; else `s` unchanged. Keeps the tail because errors and totals tend to be last.
pub fn clip(s: &str, max_chars: usize) -> String {
    let n = s.chars().count();
    if max_chars == 0 || n <= max_chars {
        return s.to_string();
    }
    let tail = max_chars / 4;
    let head = max_chars - tail;
    let h: String = s.chars().take(head).collect();
    let t: String = s.chars().skip(n - tail).collect();
    format!("{h}\n[… {} chars cut; ask for a narrower result if you need them …]\n{t}", n - head - tail)
}

/// A rough token count: bytes / 3, which is close for Japanese (3-byte chars, ~1 token each) and
/// errs high for English. Images count [`IMAGE_TOKENS`] each.
pub fn approx_tokens(msgs: &[Message]) -> usize {
    msgs.iter()
        .map(|m| {
            let content = match &m.content {
                None => 0,
                Some(Content::Text(t)) => t.len() / 3,
                Some(Content::Parts(ps)) => ps
                    .iter()
                    .map(|p| match p {
                        Part::Text { text } => text.len() / 3,
                        Part::ImageUrl { .. } => IMAGE_TOKENS,
                    })
                    .sum(),
            };
            let calls: usize = m.tool_calls.iter().flatten().map(|c| (c.function.name.len() + c.function.arguments.len()) / 3).sum();
            content + calls + 4
        })
        .sum()
}

/// The conversation as sent once a long turn is too big even with old results masked: before `upto`,
/// only the user's words and the `reply` calls (with their results) stay; from `upto` on, everything.
pub fn fold(msgs: &[Message], upto: usize) -> Vec<Message> {
    let mut kept = Vec::new();
    let mut replies: Vec<&str> = Vec::new();
    for (i, m) in msgs.iter().enumerate() {
        if i >= upto || m.role == "system" {
            kept.push(m.clone());
            continue;
        }
        match m.role.as_str() {
            "user" => {
                let t = m.text();
                if !(t.starts_with("(system)") || t.starts_with(TOOL_IMAGES) || t.starts_with(LATE_RESULTS)) {
                    kept.push(m.clone());
                }
            }
            "assistant" => {
                let calls: Vec<_> = m.tool_calls.iter().flatten().filter(|c| c.function.name == "reply").collect();
                replies = calls.iter().map(|c| c.id.as_str()).collect();
                if !calls.is_empty() {
                    let mut a = m.clone();
                    a.tool_calls = Some(calls.into_iter().cloned().collect());
                    a.content = None;
                    kept.push(a);
                }
            }
            "tool" if m.tool_call_id.as_deref().is_some_and(|id| replies.contains(&id)) => kept.push(m.clone()),
            _ => {}
        }
    }
    kept
}

const ELIDED: &str = "[elided]";

/// How the loop starts the user message that carries late results (see [`crate::agent::Hooks::late`]).
pub const LATE_RESULTS: &str = "[late results]";

fn is_late(m: &Message) -> bool {
    m.role == "user" && matches!(&m.content, Some(Content::Text(t)) if t.starts_with(LATE_RESULTS))
}

/// How the loop labels the message that carries a tool's images.
pub(crate) const TOOL_IMAGES: &str = "[images returned by ";

/// Replaces the output of all but the last `keep_recent` tool results (late ones count too), and the images tools returned
/// before the first kept result, with a short note that names the tool. The calls themselves stay, so
/// the model still sees what it did. Returns how many messages changed.
pub fn mask_observations(msgs: &mut [Message], keep_recent: usize) -> usize {
    let names: HashMap<String, String> = msgs.iter().flat_map(|m| m.tool_calls.iter().flatten()).map(|c| (c.id.clone(), c.function.name.clone())).collect();
    let tool_idx: Vec<usize> = msgs.iter().enumerate().filter(|(_, m)| m.role == "tool" || is_late(m)).map(|(i, _)| i).collect();
    let cut = tool_idx.len().saturating_sub(keep_recent);
    // images that tools returned before the first kept result go too (the user's own images stay)
    let image_limit = tool_idx.get(cut).copied().unwrap_or(msgs.len());
    let mut changed = 0;
    for &i in &tool_idx[..cut] {
        let m = &mut msgs[i];
        if is_late(m) {
            let t = m.text();
            if !t[LATE_RESULTS.len()..].trim_start().starts_with(ELIDED) {
                m.content = Some(Content::Text(format!("{LATE_RESULTS} {ELIDED} older results ({} chars) were removed to save context", t.chars().count())));
                changed += 1;
            }
            continue;
        }
        if m.text().starts_with(ELIDED) {
            continue;
        }
        let name = m.tool_call_id.as_ref().and_then(|id| names.get(id)).map_or("tool", String::as_str);
        let n = m.text().chars().count();
        m.content = Some(Content::Text(format!("{ELIDED} older {name} output ({n} chars) was removed to save context; call it again if you need it")));
        changed += 1;
    }
    for m in &mut msgs[..image_limit] {
        if let Some(Content::Parts(ps)) = &mut m.content {
            let from_tool = matches!(ps.first(), Some(Part::Text { text }) if text.starts_with(TOOL_IMAGES));
            if from_tool && ps.iter().any(|p| matches!(p, Part::ImageUrl { .. })) {
                for p in ps.iter_mut() {
                    if matches!(p, Part::ImageUrl { .. }) {
                        *p = Part::Text { text: format!("{ELIDED} image") };
                    }
                }
                changed += 1;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{call, reply};
    use serde_json::json;

    #[test]
    fn fold_keeps_words_and_replies_before_the_point() {
        let mut both = vec![call("look", json!({})), call("reply", json!({"text": "so far"}))];
        both[0].id = "a".into();
        both[1].id = "b".into();
        let msgs = vec![
            Message::new("system", "s"),
            Message::new("user", "go"),
            reply(both),
            Message::tool_result("a", "long".into()),
            Message::tool_result("b", "ok".into()),
            Message::new("user", "(system) note"),
            Message::new("user", format!("{LATE_RESULTS}\nx")),
            Message::new("user", "tail"),
        ];
        let f = fold(&msgs, 7);
        let roles: Vec<&str> = f.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "user"]);
        assert_eq!(f[2].tool_calls.as_ref().unwrap().len(), 1);
        assert_eq!(f[3].text(), "ok");
    }

    #[test]
    fn clip_keeps_head_and_tail() {
        assert_eq!(clip("abc", 3), "abc");
        assert_eq!(clip("abc", 0), "abc");
        let s: String = ('a'..='z').collect();
        let c = clip(&s, 8);
        assert!(c.starts_with("abcdef\n[… 18 chars cut"), "{c}");
        assert!(c.ends_with("\nyz"), "{c}");
        assert!(clip(&"あ".repeat(100), 10).starts_with("ああああああああ\n"));
    }

    #[test]
    fn masks_old_results_and_images() {
        let mut msgs = vec![Message::new("user", "go")];
        for i in 0..3 {
            let mut c = call("look", json!({"i": i}));
            c.id = format!("c{i}");
            msgs.push(reply(vec![c]));
            msgs.push(Message::tool_result(&format!("c{i}"), format!("result {i} ").repeat(50)));
            msgs.push(Message::with_parts("user", vec![Part::Text { text: "[images returned by look]".into() }, Part::image("image/png", b"x")]));
        }
        let before = approx_tokens(&msgs);
        assert_eq!(mask_observations(&mut msgs, 1), 4); // two results, two images
        assert!(approx_tokens(&msgs) < before);
        assert!(msgs[2].text().starts_with("[elided] older look output (450 chars)"));
        assert!(msgs[8].text().starts_with("result 2"), "the last result stays");
        assert!(matches!(&msgs[9].content, Some(Content::Parts(p)) if matches!(p[1], Part::ImageUrl { .. })), "its image stays");
        assert_eq!(msgs[3].text(), "[images returned by look]\n[elided] image");
        assert_eq!(mask_observations(&mut msgs, 1), 0, "masking again changes nothing");
        assert_eq!(mask_observations(&mut msgs, 0), 2);
        let mut user_img = vec![Message::with_parts("user", vec![Part::Text { text: "what is this".into() }, Part::image("image/png", b"x")])];
        assert_eq!(mask_observations(&mut user_img, 0), 0, "the user's own images stay");
    }

    #[test]
    fn late_results_are_masked_like_tool_results() {
        let mut msgs = vec![Message::new("user", "go"), Message::new("user", format!("{LATE_RESULTS}\n{}", "x".repeat(90)))];
        for i in 0..2 {
            msgs.push(Message::tool_result(&format!("c{i}"), "r".into()));
        }
        assert_eq!(mask_observations(&mut msgs, 2), 1);
        assert!(msgs[1].text().starts_with("[late results] [elided]") && !msgs[1].text().contains("xxx"));
        assert_eq!(mask_observations(&mut msgs, 2), 0, "masking again changes nothing");
        assert_eq!(msgs[0].text(), "go");
    }

    #[test]
    fn masking_in_batches_never_rewrites_earlier_messages() {
        let mut msgs = vec![Message::new("user", "go")];
        for i in 0..6 {
            let mut c = call("look", json!({"i": i}));
            c.id = format!("c{i}");
            msgs.push(reply(vec![c]));
            msgs.push(Message::tool_result(&format!("c{i}"), "x".repeat(100)));
        }
        mask_observations(&mut msgs, 4);
        let first = msgs.clone();
        // more steps arrive, then the next batch: what was masked stays byte-identical
        for i in 6..9 {
            let mut c = call("look", json!({"i": i}));
            c.id = format!("c{i}");
            msgs.push(reply(vec![c]));
            msgs.push(Message::tool_result(&format!("c{i}"), "y".repeat(100)));
        }
        mask_observations(&mut msgs, 4);
        let kept = first.iter().zip(&msgs).take_while(|(a, b)| a == b).count();
        assert!(kept >= 5, "the prefix up to the first newly masked result is unchanged: {kept}");
    }
}
