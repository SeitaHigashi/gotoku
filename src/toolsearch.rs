//! Pick the tools worth showing a small model: keyword search over tool definitions.
//!
//! A definition is an MCP-shaped JSON object (`name`, `title`, `description`, `keywords`, `always`).
//! No embeddings: the fields are tokenized (ASCII words, CJK as bigrams) and scored
//! `name 4 > keywords 3 > title 2 > description 1`, weighted by how rare the word is among the tools.
//! [`pick`] returns everything while the definitions fit a token budget, and `always` tools plus the
//! best matches once they do not.

use serde_json::Value;
use std::collections::HashMap;

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xff66..=0xff9f)
}

/// Lower-case words (letters, digits) split on anything else; CJK runs become bigrams
/// (a single CJK char stays as itself).
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    let mut cjk: Vec<char> = Vec::new();
    fn flush_word(word: &mut String, out: &mut Vec<String>) {
        if !word.is_empty() {
            out.push(std::mem::take(word));
        }
    }
    fn flush_cjk(cjk: &mut Vec<char>, out: &mut Vec<String>) {
        match cjk.len() {
            0 => {}
            1 => out.push(cjk[0].to_string()),
            _ => out.extend(cjk.windows(2).map(|w| w.iter().collect::<String>())),
        }
        cjk.clear();
    }
    for c in text.chars() {
        if is_cjk(c) {
            flush_word(&mut word, &mut out);
            cjk.push(c);
        } else if c.is_alphanumeric() {
            flush_cjk(&mut cjk, &mut out);
            word.extend(c.to_lowercase());
        } else {
            flush_word(&mut word, &mut out);
            flush_cjk(&mut cjk, &mut out);
        }
    }
    flush_word(&mut word, &mut out);
    flush_cjk(&mut cjk, &mut out);
    out
}

/// A rough token count of a definition as the model will see it (about 3 chars per token).
pub fn tokens_of(def: &Value) -> usize {
    def.to_string().chars().count().div_ceil(3)
}

struct Doc {
    name: Vec<String>,
    keywords: Vec<String>,
    title: Vec<String>,
    description: Vec<String>,
}

fn doc(def: &Value) -> Doc {
    let s = |k: &str| def.get(k).and_then(Value::as_str).unwrap_or("");
    let keywords = def.get("keywords").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).flat_map(tokenize).collect()).unwrap_or_default();
    Doc { name: tokenize(s("name")), keywords, title: tokenize(s("title")), description: tokenize(s("description")) }
}

/// Exact match, or an ASCII prefix of at least three letters (`brightn` finds `brightness`).
fn hit(term: &str, word: &str) -> bool {
    term == word || (term.len() >= 3 && term.is_ascii() && word.starts_with(term))
}

fn count(words: &[String], term: &str) -> usize {
    words.iter().filter(|w| hit(term, w)).count().min(2)
}

/// Indices into `defs`, best first, for the tools that match at least one word of `query`.
/// Ties go by name, so the order is stable.
pub fn search(defs: &[Value], query: &str, limit: usize) -> Vec<usize> {
    let mut terms = tokenize(query);
    terms.sort();
    terms.dedup();
    if terms.is_empty() || defs.is_empty() {
        return Vec::new();
    }
    let docs: Vec<Doc> = defs.iter().map(doc).collect();
    let n = docs.len() as f64;
    let weight: HashMap<&str, f64> = terms
        .iter()
        .map(|t| {
            let df = docs.iter().filter(|d| [&d.name, &d.keywords, &d.title, &d.description].iter().any(|f| count(f, t) > 0)).count() as f64;
            (t.as_str(), (1.0 + n / df.max(1.0)).ln())
        })
        .collect();
    let mut scored: Vec<(f64, usize)> = docs
        .iter()
        .enumerate()
        .filter_map(|(i, d)| {
            let s: f64 = terms
                .iter()
                .map(|t| {
                    let c = 4 * count(&d.name, t) + 3 * count(&d.keywords, t) + 2 * count(&d.title, t) + count(&d.description, t);
                    c as f64 * weight[t.as_str()]
                })
                .sum();
            (s > 0.0).then_some((s, i))
        })
        .collect();
    let name = |i: usize| defs[i].get("name").and_then(Value::as_str).unwrap_or("").to_string();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| name(a.1).cmp(&name(b.1))));
    scored.into_iter().take(limit).map(|(_, i)| i).collect()
}

/// Which definitions to show for `query` within `budget` tokens: all of them when they fit,
/// otherwise the `always` tools plus the best `limit` matches. Indices keep the order of `defs`.
///
/// The tool list is the start of the prompt, so a different pick evicts the server's prompt cache.
/// Call this once per turn (e.g. with the user's message) and keep the result for the turn's steps,
/// not again every step.
pub fn pick(defs: &[Value], query: &str, limit: usize, budget: usize) -> Vec<usize> {
    if defs.iter().map(tokens_of).sum::<usize>() <= budget {
        return (0..defs.len()).collect();
    }
    let mut keep: Vec<usize> = (0..defs.len()).filter(|&i| defs[i].get("always").and_then(Value::as_bool) == Some(true)).collect();
    for i in search(defs, query, limit) {
        if !keep.contains(&i) {
            keep.push(i);
        }
    }
    keep.sort_unstable();
    keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn defs() -> Vec<Value> {
        vec![
            json!({"name":"irori__volume_set","title":"Set the volume","description":"Set the output volume in percent.","keywords":["sound","音量"]}),
            json!({"name":"irori__brightness_set","title":"Set the screen brightness","description":"Dim or brighten the display."}),
            json!({"name":"irori__notify","title":"Show a notification","description":"Send a desktop notification with a title.","always":true}),
            json!({"name":"pomodoro__start","title":"Start the focus timer","description":"Start a pomodoro focus session."}),
        ]
    }

    #[test]
    fn tokenizes_ascii_and_cjk() {
        assert_eq!(tokenize("Set_volume, 50%"), vec!["set", "volume", "50"]);
        assert_eq!(tokenize("音量を上げる"), vec!["音量", "量を", "を上", "上げ", "げる"]);
        assert_eq!(tokenize("a音b"), vec!["a", "音", "b"]);
    }

    #[test]
    fn name_beats_description() {
        let d = defs();
        assert_eq!(search(&d, "volume", 5), vec![0]);
        assert_eq!(search(&d, "title", 5).first(), Some(&2));
    }

    #[test]
    fn keywords_and_japanese() {
        let d = defs();
        assert_eq!(search(&d, "音量を下げて", 5), vec![0]);
        assert_eq!(search(&d, "sound", 5), vec![0]);
    }

    #[test]
    fn prefix_needs_three_letters() {
        let d = defs();
        assert_eq!(search(&d, "brightn", 5), vec![1]);
        assert!(search(&d, "br", 5).is_empty());
    }

    #[test]
    fn limit_and_empty() {
        let d = defs();
        assert!(search(&d, "", 5).is_empty());
        assert!(search(&d, "zzz", 5).is_empty());
        assert_eq!(search(&d, "set", 1).len(), 1);
    }

    #[test]
    fn pick_all_when_it_fits() {
        let d = defs();
        assert_eq!(pick(&d, "x", 1, 100_000), vec![0, 1, 2, 3]);
    }

    #[test]
    fn pick_always_plus_matches_over_budget() {
        let d = defs();
        assert_eq!(pick(&d, "timer", 1, 10), vec![2, 3]);
        assert_eq!(pick(&d, "nothing", 1, 10), vec![2]);
    }
}
