//! Coding tools for a sub-agent: read, write and edit files, list, grep, and a shell, all rooted in one
//! workspace directory (the Claude Code shape: a few sharp tools, not a personal assistant's).
//!
//! File paths are confined to the root: `..` and symlinks that lead out are refused. `bash` is **not**
//! sandboxed: it runs as the current user with the root as its working directory. Leave it out
//! (`code_tools(false)`) or run the process in a container when the model is not trusted.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::tool::{function, opt_id, opt_str, req_str, Output, Tool, Toolbox};

/// Directories the listing and search tools do not enter.
const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "__pycache__"];
const MAX_LIST: usize = 300;
const MAX_MATCHES: usize = 100;
const MAX_FILE_BYTES: u64 = 2_000_000;

/// The context of a coding sub-agent's tools.
#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
    /// Files written or edited, relative to the root.
    pub changed: BTreeSet<String>,
}

impl Workspace {
    /// A workspace rooted at an existing directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().canonicalize().with_context(|| format!("workspace root {}", root.as_ref().display()))?;
        if !root.is_dir() {
            bail!("workspace root {} is not a directory", root.display());
        }
        Ok(Self { root, changed: BTreeSet::new() })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Maps a path the model gave (relative to the root, or absolute inside it) to a real path
    /// inside the root.
    pub fn resolve(&self, path: &str) -> Result<PathBuf> {
        let p = Path::new(path.trim());
        let joined = if p.is_absolute() { p.to_path_buf() } else { self.root.join(p) };
        let mut norm = PathBuf::new();
        for c in joined.components() {
            match c {
                Component::ParentDir => {
                    norm.pop();
                }
                Component::CurDir => {}
                c => norm.push(c),
            }
        }
        // symlinks: the deepest existing ancestor must still be inside the root
        let mut existing = norm.as_path();
        while !existing.exists() {
            existing = existing.parent().ok_or_else(|| anyhow!("bad path"))?;
        }
        if !norm.starts_with(&self.root) || !existing.canonicalize()?.starts_with(&self.root) {
            bail!("path {path:?} is outside the workspace; use paths inside it");
        }
        Ok(norm)
    }

    fn rel(&self, p: &Path) -> String {
        p.strip_prefix(&self.root).unwrap_or(p).display().to_string()
    }

    /// Files under `dir` (depth-first, sorted), skipping [`SKIP_DIRS`].
    fn walk(&self, dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            if out.len() >= limit {
                return;
            }
            let path = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                if !SKIP_DIRS.contains(&e.file_name().to_string_lossy().as_ref()) {
                    self.walk(&path, out, limit);
                }
            } else if ft.is_file() {
                out.push(path);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Read,
    Write,
    Edit,
    List,
    Grep,
    Bash,
}

struct CodeTool(Kind);

/// The coding toolbox. `allow_bash` adds `bash` (see the module note on its lack of a sandbox).
pub fn code_tools(allow_bash: bool) -> Toolbox<Workspace> {
    let mut tb = Toolbox::new();
    for k in [Kind::Read, Kind::Write, Kind::Edit, Kind::List, Kind::Grep] {
        tb.add(CodeTool(k));
    }
    if allow_bash {
        tb.add(CodeTool(Kind::Bash));
    }
    tb
}

#[async_trait]
impl Tool<Workspace> for CodeTool {
    fn schema(&self) -> Value {
        match self.0 {
            Kind::Read => function(
                "read_file",
                "Read a text file with line numbers. Long files: use offset and limit.",
                json!({
                    "path": {"type": "string"},
                    "offset": {"type": "integer", "description": "first line, 1-based (default 1)"},
                    "limit": {"type": "integer", "description": "max lines (default 400)"},
                }),
                &["path"],
            ),
            Kind::Write => function(
                "write_file",
                "Create a file or replace it whole. For a small change to an existing file use edit_file.",
                json!({"path": {"type": "string"}, "content": {"type": "string"}}),
                &["path", "content"],
            ),
            Kind::Edit => function(
                "edit_file",
                "Replace text in a file. old must match the file exactly (whitespace included) and appear once, unless replace_all is true. Read the file first.",
                json!({
                    "path": {"type": "string"},
                    "old": {"type": "string", "description": "exact text to replace"},
                    "new": {"type": "string", "description": "replacement text"},
                    "replace_all": {"type": "boolean"},
                }),
                &["path", "old", "new"],
            ),
            Kind::List => function(
                "list_dir",
                "List a directory (default: the workspace root). Directories end with /. recursive lists files below it.",
                json!({"path": {"type": "string"}, "recursive": {"type": "boolean"}}),
                &[],
            ),
            Kind::Grep => function(
                "grep",
                "Find lines containing a text (not a regex) in the files under a path. Returns path:line: text.",
                json!({
                    "pattern": {"type": "string", "description": "text to find"},
                    "path": {"type": "string", "description": "file or directory (default: the root)"},
                    "ignore_case": {"type": "boolean"},
                }),
                &["pattern"],
            ),
            Kind::Bash => function(
                "bash",
                "Run a shell command in the workspace root (build, test, git, ...). Returns the exit code and the output.",
                json!({"command": {"type": "string"}, "timeout_secs": {"type": "integer", "description": "default 60, max 600"}}),
                &["command"],
            ),
        }
    }

    async fn call(&self, ws: &mut Workspace, args: Value) -> Result<Output> {
        let v = match self.0 {
            Kind::Read => read_file(ws, &args)?,
            Kind::Write => write_file(ws, &args)?,
            Kind::Edit => edit_file(ws, &args)?,
            Kind::List => list_dir(ws, &args)?,
            Kind::Grep => grep(ws, &args)?,
            Kind::Bash => bash(ws, &args).await?,
        };
        Ok(v.into())
    }
}

fn read_file(ws: &Workspace, args: &Value) -> Result<Value> {
    let path = ws.resolve(req_str(args, "path")?)?;
    check_text_file(&path)?;
    let text = std::fs::read_to_string(&path).map_err(|e| anyhow!("cannot read {}: {e} (binary file?)", ws.rel(&path)))?;
    let offset = opt_id(args, "offset")?.unwrap_or(1) as usize;
    let limit = opt_id(args, "limit")?.unwrap_or(400) as usize;
    let total = text.lines().count();
    let body: String = text.lines().enumerate().skip(offset - 1).take(limit).map(|(i, l)| format!("{}\t{l}\n", i + 1)).collect();
    let end = (offset - 1 + limit).min(total);
    Ok(json!({"path": ws.rel(&path), "lines": format!("{offset}-{end} of {total}"), "content": body}))
}

fn check_text_file(path: &Path) -> Result<()> {
    let md = std::fs::metadata(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    if md.is_dir() {
        bail!("{} is a directory: use list_dir", path.display());
    }
    if md.len() > MAX_FILE_BYTES {
        bail!("file is {} bytes: too big to read whole; use grep or bash (head, sed -n)", md.len());
    }
    Ok(())
}

fn write_file(ws: &mut Workspace, args: &Value) -> Result<Value> {
    let path = ws.resolve(req_str(args, "path")?)?;
    let content = req_str(args, "content")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let existed = path.exists();
    std::fs::write(&path, content)?;
    let rel = ws.rel(&path);
    ws.changed.insert(rel.clone());
    Ok(json!({"ok": true, "path": rel, "created": !existed, "lines": content.lines().count()}))
}

fn edit_file(ws: &mut Workspace, args: &Value) -> Result<Value> {
    let path = ws.resolve(req_str(args, "path")?)?;
    let (old, new) = (req_str(args, "old")?, req_str(args, "new")?);
    if old.is_empty() {
        bail!("old is empty: to create or replace a whole file use write_file");
    }
    check_text_file(&path)?;
    let text = std::fs::read_to_string(&path).map_err(|e| anyhow!("cannot read {}: {e}", ws.rel(&path)))?;
    let n = text.matches(old).count();
    let all = args.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
    match n {
        0 => bail!("old text not found in {}: it must match exactly, whitespace included; read_file and copy it", ws.rel(&path)),
        1 => {}
        _ if all => {}
        _ => bail!("old text appears {n} times in {}: add surrounding lines to make it unique, or set replace_all", ws.rel(&path)),
    }
    std::fs::write(&path, if all { text.replace(old, new) } else { text.replacen(old, new, 1) })?;
    let rel = ws.rel(&path);
    ws.changed.insert(rel.clone());
    Ok(json!({"ok": true, "path": rel, "replaced": if all { n } else { 1 }}))
}

fn list_dir(ws: &Workspace, args: &Value) -> Result<Value> {
    let dir = ws.resolve(opt_str(args, "path").unwrap_or("."))?;
    if !dir.is_dir() {
        bail!("{} is not a directory", ws.rel(&dir));
    }
    let mut names = Vec::new();
    if args.get("recursive").and_then(Value::as_bool).unwrap_or(false) {
        let mut files = Vec::new();
        ws.walk(&dir, &mut files, MAX_LIST + 1);
        names.extend(files.iter().map(|f| ws.rel(f)));
    } else {
        let mut entries: Vec<_> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let slash = if e.path().is_dir() { "/" } else { "" };
            names.push(format!("{}{slash}", e.file_name().to_string_lossy()));
        }
    }
    let truncated = names.len() > MAX_LIST;
    names.truncate(MAX_LIST);
    Ok(json!({"path": ws.rel(&dir), "entries": names, "truncated": truncated}))
}

fn grep(ws: &Workspace, args: &Value) -> Result<Value> {
    let pat = req_str(args, "pattern")?;
    let ci = args.get("ignore_case").and_then(Value::as_bool).unwrap_or(false);
    let needle = if ci { pat.to_lowercase() } else { pat.to_string() };
    let base = ws.resolve(opt_str(args, "path").unwrap_or("."))?;
    let mut files = Vec::new();
    if base.is_file() {
        files.push(base);
    } else {
        ws.walk(&base, &mut files, 5000);
    }
    let mut hits = Vec::new();
    'outer: for f in files {
        if std::fs::metadata(&f).is_ok_and(|m| m.len() > MAX_FILE_BYTES) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        for (i, line) in text.lines().enumerate() {
            if (ci && line.to_lowercase().contains(&needle)) || (!ci && line.contains(&needle)) {
                hits.push(format!("{}:{}: {}", ws.rel(&f), i + 1, crate::text::truncate(line.trim(), 200)));
                if hits.len() >= MAX_MATCHES {
                    break 'outer;
                }
            }
        }
    }
    let truncated = hits.len() >= MAX_MATCHES;
    Ok(json!({"matches": hits, "truncated": truncated}))
}

async fn bash(ws: &Workspace, args: &Value) -> Result<Value> {
    let cmd = req_str(args, "command")?;
    let secs = opt_id(args, "timeout_secs")?.unwrap_or(60).min(600);
    let child = tokio::process::Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .current_dir(&ws.root)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(Duration::from_secs(secs), child).await {
        Err(_) => bail!("timed out after {secs}s and was killed; run something shorter or in the background with output to a file"),
        Ok(r) => {
            let o = r.map_err(|e| anyhow!("cannot run sh: {e}"))?;
            let mut output = String::from_utf8_lossy(&o.stdout).into_owned();
            let err = String::from_utf8_lossy(&o.stderr);
            if !err.is_empty() {
                output.push_str("\n[stderr]\n");
                output.push_str(&err);
            }
            Ok(json!({"exit_code": o.status.code(), "output": output}))
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gotoku-{name}-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    async fn run(tb: &Toolbox<Workspace>, ws: &mut Workspace, name: &str, args: Value) -> Result<Value> {
        Ok(tb.get(name).unwrap().call(ws, args).await?.value)
    }

    #[tokio::test]
    async fn write_read_edit() {
        let root = tmp("rwe");
        let mut ws = Workspace::new(&root).unwrap();
        let tb = code_tools(false);
        run(&tb, &mut ws, "write_file", json!({"path": "src/a.txt", "content": "one\ntwo\nthree\ntwo\n"})).await.unwrap();
        let r = run(&tb, &mut ws, "read_file", json!({"path": "src/a.txt", "offset": 2, "limit": 1})).await.unwrap();
        assert_eq!(r["content"], "2\ttwo\n");
        assert_eq!(r["lines"], "2-2 of 4");
        // ambiguous, missing, then fine
        assert!(run(&tb, &mut ws, "edit_file", json!({"path": "src/a.txt", "old": "two", "new": "2"})).await.unwrap_err().to_string().contains("2 times"));
        assert!(run(&tb, &mut ws, "edit_file", json!({"path": "src/a.txt", "old": "four", "new": "4"})).await.is_err());
        run(&tb, &mut ws, "edit_file", json!({"path": "src/a.txt", "old": "three", "new": "3"})).await.unwrap();
        let r = run(&tb, &mut ws, "edit_file", json!({"path": "src/a.txt", "old": "two", "new": "2", "replace_all": true})).await.unwrap();
        assert_eq!(r["replaced"], 2);
        assert_eq!(std::fs::read_to_string(root.join("src/a.txt")).unwrap(), "one\n2\n3\n2\n");
        assert_eq!(ws.changed.iter().collect::<Vec<_>>(), ["src/a.txt"]);
    }

    #[tokio::test]
    async fn paths_stay_inside_the_root() {
        let root = tmp("conf");
        let mut ws = Workspace::new(&root).unwrap();
        let tb = code_tools(false);
        for p in ["../x", "/etc/passwd", "a/../../x"] {
            let e = run(&tb, &mut ws, "write_file", json!({"path": p, "content": "x"})).await.unwrap_err();
            assert!(e.to_string().contains("outside the workspace"), "{p}: {e}");
        }
        #[cfg(unix)]
        {
            let outside = tmp("conf-outside");
            std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
            assert!(run(&tb, &mut ws, "write_file", json!({"path": "link/x", "content": "x"})).await.is_err());
        }
        // an absolute path inside the root is fine
        let inside = ws.root().join("ok.txt");
        run(&tb, &mut ws, "write_file", json!({"path": inside.to_str().unwrap(), "content": "x"})).await.unwrap();
    }

    #[tokio::test]
    async fn list_and_grep_skip_build_dirs() {
        let root = tmp("lg");
        let mut ws = Workspace::new(&root).unwrap();
        let tb = code_tools(false);
        run(&tb, &mut ws, "write_file", json!({"path": "src/main.rs", "content": "fn main() {}\n// TODO fix\n"})).await.unwrap();
        run(&tb, &mut ws, "write_file", json!({"path": "target/junk.rs", "content": "TODO junk\n"})).await.unwrap();
        let l = run(&tb, &mut ws, "list_dir", json!({})).await.unwrap();
        assert_eq!(l["entries"], json!(["src/", "target/"]));
        let l = run(&tb, &mut ws, "list_dir", json!({"recursive": true})).await.unwrap();
        assert_eq!(l["entries"], json!(["src/main.rs"]));
        let g = run(&tb, &mut ws, "grep", json!({"pattern": "todo", "ignore_case": true})).await.unwrap();
        assert_eq!(g["matches"], json!(["src/main.rs:2: // TODO fix"]));
    }

    #[tokio::test]
    async fn bash_runs_in_the_root_and_times_out() {
        let root = tmp("sh");
        let mut ws = Workspace::new(&root).unwrap();
        let tb = code_tools(true);
        let r = run(&tb, &mut ws, "bash", json!({"command": "echo hi > f.txt; cat f.txt; echo oops >&2; exit 3"})).await.unwrap();
        assert_eq!(r["exit_code"], 3);
        assert!(r["output"].as_str().unwrap().starts_with("hi\n"));
        assert!(r["output"].as_str().unwrap().contains("[stderr]\noops"));
        assert!(root.join("f.txt").exists());
        let e = run(&tb, &mut ws, "bash", json!({"command": "sleep 5", "timeout_secs": 1})).await.unwrap_err();
        assert!(e.to_string().contains("timed out"));
        assert!(code_tools(false).get("bash").is_none());
    }
}
