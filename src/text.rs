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
}
