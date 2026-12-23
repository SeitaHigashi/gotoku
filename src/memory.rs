//! A small SQLite memory store and the `save_memory` / `update_memory` / `delete_memory` /
//! `search_memory` tools.
//!
//! Memories live in named scopes (e.g. `"desktop"`, or kiki's `"channel:<id>"` / `"guild:<id>"`).
//! A turn sees a list of scopes and saves into one of them.

use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use rusqlite::{params, params_from_iter, Connection, Row};
use serde_json::{json, Value};

use crate::text::{fmt_local, parse_local};
use crate::tool::{function, req_id, req_str, Output, Tool};

pub const MAX_MEMORY_CHARS: usize = 500;
pub const MAX_MEMORIES_PER_SCOPE: usize = 200;
const MAX_SEARCH_RESULTS: usize = 10;
const DAY_MS: i64 = 86_400_000;

#[derive(Debug, Clone, PartialEq)]
pub struct Memory {
    pub id: i64,
    pub scope: String,
    pub content: String,
    pub expires_at: Option<i64>,
    pub created_by: String,
    pub created_at: i64,
    pub updated_at: i64,
}

pub struct MemoryStore {
    conn: Connection,
}

const COLS: &str = "id, scope, content, expires_at, created_by, created_at, updated_at";

fn from_row(r: &Row) -> rusqlite::Result<Memory> {
    Ok(Memory {
        id: r.get(0)?,
        scope: r.get(1)?,
        content: r.get(2)?,
        expires_at: r.get(3)?,
        created_by: r.get(4)?,
        created_at: r.get(5)?,
        updated_at: r.get(6)?,
    })
}

/// `scope IN (?, ?, …)` for `n` scopes after `skip` other parameters.
fn in_scopes(skip: usize, n: usize) -> String {
    let qs: Vec<String> = (0..n).map(|i| format!("?{}", skip + i + 1)).collect();
    format!("scope IN ({})", qs.join(", "))
}

impl MemoryStore {
    /// Opens (and creates) the store; `":memory:"` for tests.
    pub fn open(path: &str) -> rusqlite::Result<Self> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS memories (
                 id INTEGER PRIMARY KEY,
                 scope TEXT NOT NULL,
                 content TEXT NOT NULL,
                 expires_at INTEGER,
                 created_by TEXT NOT NULL DEFAULT '',
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS memories_scope ON memories(scope);",
        )?;
        Ok(Self { conn })
    }

    pub fn add(&self, scope: &str, content: &str, expires_at: Option<i64>, by: &str, now_ms: i64) -> rusqlite::Result<i64> {
        self.conn.execute(
            "INSERT INTO memories (scope, content, expires_at, created_by, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?5)",
            params![scope, content, expires_at, by, now_ms],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Unexpired memories in `scopes`, newest first.
    pub fn visible(&self, scopes: &[String], now_ms: i64) -> rusqlite::Result<Vec<Memory>> {
        if scopes.is_empty() {
            return Ok(Vec::new());
        }
        let sql = format!("SELECT {COLS} FROM memories WHERE (expires_at IS NULL OR expires_at > ?1) AND {} ORDER BY id DESC", in_scopes(1, scopes.len()));
        let mut st = self.conn.prepare(&sql)?;
        let p: Vec<rusqlite::types::Value> = std::iter::once(now_ms.into()).chain(scopes.iter().map(|s| s.clone().into())).collect();
        let rows = st.query_map(params_from_iter(p), from_row)?;
        rows.collect()
    }

    /// Number of memories stored in exactly this scope (for the per-scope cap).
    pub fn scope_count(&self, scope: &str) -> rusqlite::Result<usize> {
        self.conn.query_row("SELECT COUNT(*) FROM memories WHERE scope = ?1", params![scope], |r| r.get::<_, i64>(0)).map(|n| n as usize)
    }

    /// Edits a memory visible in `scopes`. `expires_at`: `None` keeps it, `Some(None)` clears it.
    /// Returns false when there is no such visible memory.
    pub fn update(&self, id: i64, scopes: &[String], content: Option<&str>, expires_at: Option<Option<i64>>, now_ms: i64) -> rusqlite::Result<bool> {
        if scopes.is_empty() {
            return Ok(false);
        }
        let sql = format!(
            "UPDATE memories SET content = COALESCE(?1, content),
                 expires_at = CASE WHEN ?2 THEN ?3 ELSE expires_at END, updated_at = ?4
             WHERE id = ?5 AND (expires_at IS NULL OR expires_at > ?4) AND {}",
            in_scopes(5, scopes.len())
        );
        let (set_exp, exp) = match expires_at {
            None => (false, None),
            Some(e) => (true, e),
        };
        let p: Vec<rusqlite::types::Value> = [content.map(String::from).into(), set_exp.into(), exp.into(), now_ms.into(), id.into()]
            .into_iter()
            .chain(scopes.iter().map(|s| s.clone().into()))
            .collect();
        Ok(self.conn.execute(&sql, params_from_iter(p))? > 0)
    }

    /// Deletes a memory visible in `scopes`; returns whether it existed.
    pub fn delete(&self, id: i64, scopes: &[String], now_ms: i64) -> rusqlite::Result<bool> {
        if scopes.is_empty() {
            return Ok(false);
        }
        let sql = format!("DELETE FROM memories WHERE id = ?1 AND (expires_at IS NULL OR expires_at > ?2) AND {}", in_scopes(2, scopes.len()));
        let p: Vec<rusqlite::types::Value> = [id.into(), now_ms.into()].into_iter().chain(scopes.iter().map(|s| s.clone().into())).collect();
        Ok(self.conn.execute(&sql, params_from_iter(p))? > 0)
    }

    pub fn purge_expired(&self, now_ms: i64) -> rusqlite::Result<usize> {
        self.conn.execute("DELETE FROM memories WHERE expires_at <= ?1", params![now_ms])
    }
}

/// Where the memory tools of one turn read and write.
#[derive(Clone)]
pub struct MemoryScope {
    pub store: Arc<Mutex<MemoryStore>>,
    /// Scopes this turn can see, update and delete in.
    pub visible: Vec<String>,
    /// Scope new memories go to (should be one of `visible`).
    pub save_to: String,
    /// Recorded as `created_by`.
    pub by: String,
    /// Fixed UTC offset in hours for `expires_at`.
    pub tz_offset_h: i32,
    pub now_ms: i64,
}

impl MemoryScope {
    fn db<T>(&self, f: impl FnOnce(&MemoryStore) -> rusqlite::Result<T>) -> Result<T> {
        let s = self.store.lock().map_err(|_| anyhow!("memory store lock poisoned"))?;
        Ok(f(&s)?)
    }
}

/// The four memory tools over one [`MemoryScope`].
pub fn tools<C: Send>(scope: MemoryScope) -> Vec<Box<dyn Tool<C>>> {
    vec![Box::new(Save(scope.clone())), Box::new(Update(scope.clone())), Box::new(Delete(scope.clone())), Box::new(Search(scope))]
}

fn expiry_props() -> [(&'static str, Value); 2] {
    [
        ("expires_in_days", json!({"type": "integer", "description": "forget after this many days"})),
        ("expires_at", json!({"type": "string", "description": "forget at local time \"YYYY-MM-DD HH:MM\""})),
    ]
}

/// Resolves `expires_in_days` / `expires_at` to unix ms; `None` when neither is given.
pub fn expiry(args: &Value, now_ms: i64, tz: i32) -> Result<Option<i64>> {
    let at = args.get("expires_at").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let days = args.get("expires_in_days").filter(|v| !v.is_null());
    let when = match (at, days) {
        (None, None) => return Ok(None),
        (Some(at), None) => parse_local(at, tz).ok_or_else(|| anyhow!("expires_at must be local time \"YYYY-MM-DD HH:MM\", got {at:?}"))?,
        (None, Some(d)) => {
            let d = d.as_i64().filter(|&d| d > 0).ok_or_else(|| anyhow!("expires_in_days must be a positive integer"))?;
            now_ms.saturating_add(d.saturating_mul(DAY_MS))
        }
        _ => bail!("give at most one of expires_in_days or expires_at"),
    };
    if when <= now_ms {
        bail!("{} is in the past (now is {})", fmt_local(when, tz), fmt_local(now_ms, tz));
    }
    Ok(Some(when))
}

fn clean_content(args: &Value) -> Result<String> {
    let c = req_str(args, "content")?.trim();
    if c.is_empty() {
        bail!("content is empty");
    }
    if c.chars().count() > MAX_MEMORY_CHARS {
        bail!("content is longer than {MAX_MEMORY_CHARS} characters");
    }
    Ok(c.to_string())
}

pub struct Save(pub MemoryScope);
pub struct Update(pub MemoryScope);
pub struct Delete(pub MemoryScope);
pub struct Search(pub MemoryScope);

#[async_trait]
impl<C: Send> Tool<C> for Save {
    fn schema(&self) -> Value {
        let mut p = json!({"content": {"type": "string", "description": "the fact, self-contained, with names (not \"he\"/\"it\")"}});
        for (k, v) in expiry_props() {
            p[k] = v;
        }
        function(
            "save_memory",
            "Remember a durable fact (a person's name or role, a preference, a decision, a deadline) so that later turns \
             can find it with search_memory. Without an expiry it is kept until deleted; give `expires_in_days` or \
             `expires_at` for short-lived facts. Never store secrets, tokens or passwords, or small talk.",
            p,
            &["content"],
        )
    }
    async fn call(&self, _: &mut C, args: Value) -> Result<Output> {
        let s = &self.0;
        let content = clean_content(&args)?;
        let expires = expiry(&args, s.now_ms, s.tz_offset_h)?;
        let id = s.db(|db| {
            if db.scope_count(&s.save_to)? >= MAX_MEMORIES_PER_SCOPE {
                return Ok(None);
            }
            db.add(&s.save_to, &content, expires, &s.by, s.now_ms).map(Some)
        })?;
        let id = id.ok_or_else(|| anyhow!("there are already {MAX_MEMORIES_PER_SCOPE} memories; delete one first"))?;
        Ok(json!({"ok": true, "id": id, "expires_at": expires.map(|e| fmt_local(e, s.tz_offset_h))}).into())
    }
}

#[async_trait]
impl<C: Send> Tool<C> for Update {
    fn schema(&self) -> Value {
        let mut p = json!({
            "id": {"type": "string", "description": "memory id"},
            "content": {"type": "string", "description": "new text; omit to keep"},
            "no_expiry": {"type": "boolean", "description": "true: never expire"},
        });
        for (k, v) in expiry_props() {
            p[k] = v;
        }
        function("update_memory", "Edit a memory in place (keeps its id), e.g. to correct it or change its expiry.", p, &["id"])
    }
    async fn call(&self, _: &mut C, args: Value) -> Result<Output> {
        let s = &self.0;
        let id = req_id(&args, "id")?;
        let content = if args.get("content").is_some_and(|c| !c.is_null()) { Some(clean_content(&args)?) } else { None };
        let no_expiry = args.get("no_expiry").and_then(Value::as_bool).unwrap_or(false);
        let new_exp = expiry(&args, s.now_ms, s.tz_offset_h)?;
        if no_expiry && new_exp.is_some() {
            bail!("no_expiry conflicts with expires_in_days / expires_at");
        }
        if content.is_none() && !no_expiry && new_exp.is_none() {
            bail!("nothing to update: give content, an expiry or no_expiry");
        }
        let exp = if no_expiry { Some(None) } else { new_exp.map(Some) };
        if !s.db(|db| db.update(id as i64, &s.visible, content.as_deref(), exp, s.now_ms))? {
            bail!("no memory {id}");
        }
        Ok(json!({"ok": true, "id": id}).into())
    }
}

#[async_trait]
impl<C: Send> Tool<C> for Delete {
    fn schema(&self) -> Value {
        function("delete_memory", "Forget a memory by id.", json!({"id": {"type": "string", "description": "memory id"}}), &["id"])
    }
    async fn call(&self, _: &mut C, args: Value) -> Result<Output> {
        let s = &self.0;
        let id = req_id(&args, "id")?;
        if !s.db(|db| db.delete(id as i64, &s.visible, s.now_ms))? {
            bail!("no memory {id}");
        }
        Ok(json!({"ok": true, "id": id}).into())
    }
}

#[async_trait]
impl<C: Send> Tool<C> for Search {
    fn schema(&self) -> Value {
        function(
            "search_memory",
            "Search your memories. `query` is whitespace-separated keywords (any may match); empty returns the newest. \
             At most 10 results, best match first.",
            json!({"query": {"type": "string"}}),
            &[],
        )
    }
    async fn call(&self, _: &mut C, args: Value) -> Result<Output> {
        let s = &self.0;
        let all = s.db(|db| db.visible(&s.visible, s.now_ms))?;
        let query = args.get("query").and_then(Value::as_str).unwrap_or("").to_lowercase();
        let words: Vec<&str> = query.split_whitespace().collect();
        let hits = |m: &Memory| {
            let c = m.content.to_lowercase();
            words.iter().filter(|w| c.contains(**w)).count()
        };
        // ponytail: substring scan over a few hundred rows; switch to FTS5 trigram if the cap grows
        let mut found: Vec<(usize, Memory)> = all.into_iter().map(|m| (hits(&m), m)).filter(|(h, _)| words.is_empty() || *h > 0).collect();
        found.sort_by_key(|(h, _)| std::cmp::Reverse(*h)); // stable: newest first among equal hits
        let list: Vec<Value> = found
            .into_iter()
            .take(MAX_SEARCH_RESULTS)
            .map(|(_, m)| json!({"id": m.id, "content": m.content, "scope": m.scope, "expires_at": m.expires_at.map(|e| fmt_local(e, s.tz_offset_h)), "created_by": m.created_by}))
            .collect();
        Ok(json!({"memories": list}).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(store: &Arc<Mutex<MemoryStore>>, visible: &[&str], save_to: &str, now_ms: i64) -> MemoryScope {
        MemoryScope {
            store: Arc::clone(store),
            visible: visible.iter().map(|s| s.to_string()).collect(),
            save_to: save_to.into(),
            by: "test".into(),
            tz_offset_h: 9,
            now_ms,
        }
    }

    #[test]
    fn scopes_and_expiry() {
        let s = MemoryStore::open(":memory:").unwrap();
        let a = s.add("ch:10", "chan10", None, "alice", 0).unwrap();
        let g = s.add("guild:1", "guild1", Some(5_000), "alice", 0).unwrap();
        s.add("ch:11", "chan11", None, "bob", 0).unwrap();
        let v = |sc: &[&str], now| s.visible(&sc.iter().map(|x| x.to_string()).collect::<Vec<_>>(), now).unwrap().iter().map(|m| m.id).collect::<Vec<_>>();
        assert_eq!(v(&["ch:10", "guild:1"], 0), [g, a]);
        assert_eq!(v(&["ch:10", "guild:1"], 5_000), [a]);
        assert!(v(&[], 0).is_empty());
        let sc = vec!["ch:11".to_string()];
        assert!(!s.update(a, &sc, Some("x"), None, 1).unwrap(), "not visible from ch:11");
        let sc = vec!["ch:10".to_string()];
        assert!(s.update(a, &sc, Some("new"), Some(Some(9_000)), 1).unwrap());
        assert_eq!(s.visible(&sc, 1).unwrap()[0].content, "new");
        assert!(s.update(a, &sc, None, Some(None), 2).unwrap());
        assert_eq!(s.visible(&sc, 10_000).unwrap()[0].expires_at, None);
        assert!(s.delete(a, &sc, 3).unwrap());
        assert!(!s.delete(a, &sc, 3).unwrap());
        assert_eq!(s.purge_expired(6_000).unwrap(), 1);
        assert_eq!(s.scope_count("ch:11").unwrap(), 1);
    }

    #[tokio::test]
    async fn tools_save_search_update_delete() {
        let store = Arc::new(Mutex::new(MemoryStore::open(":memory:").unwrap()));
        let sc = scope(&store, &["desktop"], "desktop", 1_000);
        let ts = tools::<()>(sc);
        let by = |n: &str| ts.iter().find(|t| t.name() == n).unwrap();
        let v = by("save_memory").call(&mut (), json!({"content": "irori の Field はまだ 1 行", "expires_in_days": 2})).await.unwrap().value;
        let id = v["id"].as_i64().unwrap();
        assert!(by("save_memory").call(&mut (), json!({"content": " "})).await.is_err());
        assert!(by("save_memory").call(&mut (), json!({"content": "x".repeat(501)})).await.is_err());
        let found = by("search_memory").call(&mut (), json!({"query": "field"})).await.unwrap().value;
        assert_eq!(found["memories"][0]["id"], id);
        assert_eq!(by("search_memory").call(&mut (), json!({"query": "spotify"})).await.unwrap().value["memories"].as_array().unwrap().len(), 0);
        assert!(by("update_memory").call(&mut (), json!({"id": id.to_string()})).await.is_err(), "nothing to update");
        by("update_memory").call(&mut (), json!({"id": id, "no_expiry": true})).await.unwrap();
        by("delete_memory").call(&mut (), json!({"id": id})).await.unwrap();
        assert!(by("delete_memory").call(&mut (), json!({"id": id})).await.is_err());
    }

    #[test]
    fn expiry_rules() {
        let now = parse_local("2026-12-15 12:00", 9).unwrap();
        assert_eq!(expiry(&json!({}), now, 9).unwrap(), None);
        assert_eq!(expiry(&json!({"expires_in_days": 1}), now, 9).unwrap(), Some(now + DAY_MS));
        assert!(expiry(&json!({"expires_at": "2026-12-15 11:00"}), now, 9).is_err());
        assert!(expiry(&json!({"expires_at": "2026-12-16 11:00", "expires_in_days": 1}), now, 9).is_err());
        assert!(expiry(&json!({"expires_in_days": 0}), now, 9).is_err());
    }
}
