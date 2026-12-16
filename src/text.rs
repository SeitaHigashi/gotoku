//! Small text and time helpers shared by the tools.

use chrono::{FixedOffset, NaiveDateTime, TimeZone};

/// First `n` chars, with `…` when cut.
pub fn truncate(s: &str, n: usize) -> String {
    let mut t: String = s.chars().take(n).collect();
    if t.len() < s.len() {
        t.push('…');
    }
    t
}

fn tz(offset_h: i32) -> FixedOffset {
    FixedOffset::east_opt(offset_h * 3600).unwrap_or_else(|| FixedOffset::east_opt(0).unwrap())
}

/// Parses local time "YYYY-MM-DD HH:MM" at a fixed UTC offset to unix ms.
pub fn parse_local(s: &str, offset_h: i32) -> Option<i64> {
    let naive = NaiveDateTime::parse_from_str(s.trim(), "%Y-%m-%d %H:%M").ok()?;
    tz(offset_h).from_local_datetime(&naive).single().map(|d| d.timestamp_millis())
}

/// Formats unix ms as local "YYYY-MM-DD HH:MM" at a fixed UTC offset.
pub fn fmt_local(ms: i64, offset_h: i32) -> String {
    tz(offset_h).timestamp_millis_opt(ms).single().map_or_else(|| ms.to_string(), |d| d.format("%Y-%m-%d %H:%M").to_string())
}

/// The string value of `key` in a JSON object that may still be streaming in (cut anywhere): what has
/// arrived of it, decoded. `None` until the value's opening quote has arrived.
pub fn partial_json_str(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let at = json.find(&pat)? + pat.len();
    let rest = json[at..].trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
    let mut out = String::new();
    let mut it = rest.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' => break,
            '\\' => {
                let Some(e) = it.next() else { break };
                match e {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    'u' => {
                        let hex = |it: &mut std::iter::Peekable<std::str::Chars>| -> Option<u32> {
                            let h: String = it.take(4).collect();
                            (h.len() == 4).then(|| u32::from_str_radix(&h, 16).ok()).flatten()
                        };
                        let Some(hi) = hex(&mut it) else { break };
                        if (0xD800..0xDC00).contains(&hi) {
                            // a surrogate pair: wait until the low half has arrived
                            let tail: String = it.clone().take(2).collect();
                            if tail.len() < 2 {
                                break;
                            }
                            if tail == "\\u" {
                                it.next();
                                it.next();
                                let Some(lo) = hex(&mut it) else { break };
                                out.extend(char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF)));
                                continue;
                            }
                        }
                        out.push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
                    }
                    other => out.push(other),
                }
            }
            c => out.push(c),
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_by_chars() {
        assert_eq!(truncate("あいうえお", 3), "あいう…");
        assert_eq!(truncate("abc", 3), "abc");
    }

    #[test]
    fn local_time_round_trip() {
        let ms = parse_local("2026-12-15 09:30", 9).unwrap();
        assert_eq!(ms, 1_797_294_600_000);
        assert_eq!(fmt_local(ms, 9), "2026-12-15 09:30");
        assert!(parse_local("tomorrow", 9).is_none());
    }

    #[test]
    fn partial_json_str_decodes_what_has_arrived() {
        let full = r#"{"text": "a\"b\nc \u3042\ud83d\ude00 end"}"#;
        assert_eq!(partial_json_str(full, "text").as_deref(), Some("a\"b\nc あ😀 end"));
        assert_eq!(partial_json_str(r#"{"te"#, "text"), None);
        assert_eq!(partial_json_str(r#"{"text":"#, "text"), None);
        assert_eq!(partial_json_str(r#"{"text":""#, "text").as_deref(), Some(""));
        assert_eq!(partial_json_str(r#"{"text":"ab\"#, "text").as_deref(), Some("ab"));
        assert_eq!(partial_json_str(r#"{"text":"ab\u30"#, "text").as_deref(), Some("ab"));
        assert_eq!(partial_json_str(r#"{"text":"ab\ud83d"#, "text").as_deref(), Some("ab"));
        assert_eq!(partial_json_str(r#"{"text":"ab\ud83d\ude0"#, "text").as_deref(), Some("ab"));
        // every prefix decodes to a prefix of the whole
        let whole = partial_json_str(full, "text").unwrap();
        for i in 0..=full.len() {
            if full.is_char_boundary(i) {
                if let Some(p) = partial_json_str(&full[..i], "text") {
                    assert!(whole.starts_with(&p), "{i}: {p:?}");
                }
            }
        }
    }
}
