//! Code mode: the model gets one `run_code` tool and calls the other tools as functions from a short
//! JavaScript program in an embedded QuickJS, so one round trip can look up, filter and act, and large
//! intermediate results stay out of its context. The idea and the engine come from irori-agent.
//!
//! The program has no file, network or process access: the only way out is a tool call. Limits:
//! [`CPU_LIMIT`] of JS time (waiting is not counted), [`MEMORY_LIMIT`], [`MAX_CALLS`] tool calls and
//! [`MAX_OUTPUT`] chars of output.
//!
//! Turn it on with [`crate::LoopConfig::code`]; the loop then runs each call like a direct one (argument
//! check, approval, hooks), one at a time in call order. A host that needs more (running reads together,
//! handing over results later) drives [`execute`] itself.

use std::collections::BTreeMap;
use std::sync::{mpsc as smpsc, Arc, Mutex};
use std::time::Duration;

use rquickjs::{Context, Ctx, Function, Runtime};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::text::truncate;
use crate::tool::function;
use crate::toolsearch;

pub const CPU_LIMIT: Duration = Duration::from_secs(10);
pub const MEMORY_LIMIT: usize = 32 << 20;
pub const MAX_CALLS: usize = 20;
pub const MAX_OUTPUT: usize = 7000;
/// Matches `tools.search()` returns.
const FOUND: usize = 6;
/// Empty lines before the program (`__body` in the prelude), to tell its stack frames from the prelude's.
const BODY_AT: usize = 1000;

/// The name of the tool.
pub const RUN_CODE: &str = "run_code";

/// How code mode shows the tools. See [`crate::LoopConfig::code`].
#[derive(Debug, Clone)]
pub struct CodeMode {
    /// Tools the model still calls directly and the program cannot call. `done` is always one.
    pub direct: Vec<String>,
    /// Token budget for the function signatures in the `run_code` description; the rest are listed by name.
    pub listing_tokens: usize,
}

impl Default for CodeMode {
    fn default() -> Self {
        Self { direct: Vec::new(), listing_tokens: 2000 }
    }
}

impl CodeMode {
    pub(crate) fn is_direct(&self, name: &str) -> bool {
        name == "done" || self.direct.iter().any(|d| d == name)
    }
}

/// From the JS thread.
#[derive(Debug)]
pub enum Msg {
    /// The program's `n`th call (from 1); `args` is JSON.
    Call { n: usize, name: String, args: String },
    /// The program's return (`ev`: "return"), one returned Promise's value ("slot") or its error ("throw").
    Out(Value),
}

/// The `{name, description, inputSchema}` form of an OpenAI function schema.
pub fn def(schema: &Value) -> Value {
    let f = &schema["function"];
    json!({"name": f["name"], "description": f["description"], "inputSchema": f["parameters"]})
}

/// The `run_code` schema for these definitions.
pub fn schema(defs: &[Value], listing_tokens: usize) -> Value {
    let (signatures, more) = listing(defs, listing_tokens);
    let mut text = String::from(
        "Run JavaScript (the body of an async function) that calls tools as functions. Each function takes one object of arguments \
         and returns a Promise of the tool's result: `const r = await web_search({query: \"x\"}); return r.results.map(x => x.url)`. \
         A call that fails throws. Calls run one at a time, in order. Return (or console.log) only what you need to see. \
         Pass ids as strings. `tools.search(\"words\")` finds tools and their full descriptions, `tools.list()` lists all names \
         (both without await). No files, network or imports: only tool calls.\nFunctions:\n",
    );
    text.push_str(&signatures);
    if !more.is_empty() {
        text.push_str(&format!("\nAlso: {} (see tools.search)", more.join(", ")));
    }
    function(RUN_CODE, &text, json!({"code": {"type": "string"}}), &["code"])
}

/// A JSON schema as a short TypeScript-like type.
fn ty(p: &Value) -> String {
    if let Some(e) = p["enum"].as_array() {
        return e.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("|");
    }
    match p["type"].as_str() {
        Some("array") => format!("Array<{}>", ty(&p["items"])),
        Some("object") if p["properties"].is_object() => fields(p),
        t => t.unwrap_or("any").to_string(),
    }
}

fn fields(s: &Value) -> String {
    let req: Vec<&str> = s["required"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let args: Vec<String> =
        s["properties"].as_object().into_iter().flatten().map(|(k, p)| format!("{k}{}: {}", if req.contains(&k.as_str()) { "" } else { "?" }, ty(p))).collect();
    format!("{{{}}}", args.join(", "))
}

/// The first sentence ("e.g. this" does not end one).
fn first_sentence(s: &str) -> &str {
    let end = s.char_indices().find_map(|(i, c)| match c {
        '。' => Some(i + c.len_utf8()),
        '.' => s[i + 1..].strip_prefix(' ').is_some_and(|r| !r.starts_with(|c: char| c.is_lowercase())).then_some(i + 1),
        _ => None,
    });
    s[..end.unwrap_or(s.len())].trim()
}

/// A tool in one line: `irori.volume_set({level: number, mute?: boolean}) — Set the volume.`
fn signature(d: &Value) -> String {
    let desc = d["description"].as_str().or(d["title"].as_str()).unwrap_or_default();
    format!("{}({}) — {}", d["name"].as_str().unwrap_or_default(), fields(&d["inputSchema"]), first_sentence(desc))
}

/// Signatures of the tools, in order, while they fit `budget` tokens, and the names of the rest.
pub fn listing(defs: &[Value], budget: usize) -> (String, Vec<String>) {
    let (mut lines, mut names, mut left) = (Vec::new(), Vec::new(), budget);
    for d in defs {
        let s = signature(d);
        let n = s.chars().count().div_ceil(3); // as toolsearch::tokens_of counts
        if n <= left {
            left -= n;
            lines.push(s);
        } else {
            names.extend(d["name"].as_str().map(String::from));
        }
    }
    (lines.join("\n"), names)
}

/// What `tools.search()` shows of a definition; `title` and `keywords` only rank it.
fn found(def: &Value) -> Value {
    let shown = ["name", "description", "inputSchema", "needsApproval"];
    Value::Object(shown.iter().filter_map(|&k| Some((k.to_string(), def.get(k)?.clone()))).collect())
}

/// Builds `name = (a) => __tool("name", a)` for every tool, nesting by dots.
///
/// What a tool function returns is a Proxy around its Promise: `await`, `.then` and `Promise.all` work as
/// usual, anything else (`.length`, `for..of`) means a forgotten `await` and throws saying so.
fn prelude(defs: &[Value]) -> String {
    let mut s = String::from(
        r#"const __body = 1000, __log = [], __calls = [], __made = new WeakMap();
const __text = (x) => typeof x == "string" ? x : JSON.stringify(x);
globalThis.console = { log: (...a) => __log.push(a.map(__text).join(" ")) };
console.error = console.warn = console.info = console.log;
function __tool(name, args) {
  // a long id written as a JS number has already lost digits: refuse it instead of passing a wrong one
  const json = JSON.stringify(args === undefined ? {} : args, (k, v) => {
    if (Number.isInteger(v) && !Number.isSafeInteger(v)) throw new Error(`${name}: "${k}" is too large for a number: pass it as a string, exactly as you were given it`);
    return v;
  });
  const c = { name, n: __calls.length + 1, used: false, open: true, at: new Error().stack };
  c.p = new Promise((ok, no) => { c.ok = ok; c.no = no; });
  __calls.push(c);
  __call(c.n, name, json);
  const bad = (k) => { throw new TypeError(`${name}() returns a Promise: write (await ${name}(...))${k}`); };
  const g = new Proxy(c.p, {
    get(t, k) {
      if (k === "then" || k === "catch" || k === "finally") { c.used = true; return t[k].bind(t); }
      if (k === "toJSON") return () => `[pending ${name}: await it]`;
      if (k === "constructor" || (typeof k === "symbol" && k !== Symbol.iterator)) return t[k];
      bad(typeof k === "symbol" ? "" : "." + k);
    },
    has() { bad(""); }, ownKeys() { bad(""); }, set(t, k) { bad("." + String(k)); },
  });
  __made.set(g, c);
  return g;
}
function __settle(n, json) {
  const c = __calls[n - 1], r = JSON.parse(json);
  c.open = false;
  if (r && r.__value !== undefined) return c.ok(r.__value);   // a value that only looks like an error
  if (r && r.error !== undefined) { const e = new Error(c.name + ": " + r.error); e.stack = c.at; return c.no(e); }
  c.ok(r);
}
function __send(m) { m.log = __log.splice(0).join("\n"); __out(JSON.stringify(m)); }
let __left = 0, __over = false;
function __return(v) {
  if (v === undefined) {   // no return: whatever the program did not use itself (all of it when it printed nothing)
    const cs = __calls.filter(c => !c.used || !__log.length);
    if (cs.length) v = cs.map(c => c.p);
    for (const c of cs) { c.used = true; __made.set(c.p, c); }
  }
  const slots = [], ps = [];
  const plain = v !== null && typeof v == "object" && (Array.isArray(v) || Object.getPrototypeOf(v) === Object.prototype);
  if (plain) {
    v = Array.isArray(v) ? v.slice() : Object.assign({}, v);
    for (const k of Object.keys(v)) {
      if (!(v[k] instanceof Promise)) continue;
      const c = __made.get(v[k]);
      if (c) c.used = true;
      slots.push({ key: Array.isArray(v) ? +k : k, call: c ? c.n : null });
      ps.push(c ? c.p : v[k]);
      v[k] = null;
    }
  }
  __left = ps.length; __over = true;
  __send({ ev: "return", value: v === undefined ? null : v, slots, unused: __calls.filter(c => !c.used).map(c => c.n) });
  ps.forEach((p, i) => p.then(
    value => { __left--; __send({ ev: "slot", i, value: value === undefined ? null : value }); },
    e => { __left--; __send({ ev: "slot", i, error: __explain(e) }); }));
}
function __throw(e) { __over = true; __send({ ev: "throw", error: __explain(e) }); }
function __state() { return (__over && !__left) ? 0 : __calls.some(c => c.open) ? 1 : 2; }
function __def(name) {
  const parts = name.split(".");
  let o = globalThis;
  for (const p of parts.slice(0, -1)) o = (o[p] ??= {});
  o[parts[parts.length - 1]] = (a) => __tool(name, a);
}
function __explain(e) {
  if (!(e instanceof Error)) return String(e);
  // the innermost line of the program itself (see BODY_AT)
  const f = String(e.stack || "").split("\n").filter(l => !l.includes("<eval>")).map(l => l.match(/eval_script:(\d+)/)).find(m => m && +m[1] > __body);
  return e.name + ": " + e.message + (f ? ` (${/^cannot read/.test(e.message) ? "at or after line" : "line"} ${f[1] - __body} of your code)` : "");
}
globalThis.tools = { list: () => JSON.parse(__list()), search: (q) => JSON.parse(__search(String(q))) };
"#,
    );
    for d in defs {
        if let Some(n) = d["name"].as_str() {
            s.push_str(&format!("__def({});\n", Value::from(n)));
        }
    }
    s
}

/// Runs the program on this (blocking) thread until it returned and every Promise it returned has settled.
/// `defs` are `{name, description, inputSchema}`. Each tool call arrives on `tx` as [`Msg::Call`]; answer it
/// on `settled` with its number and the result's JSON. An object with `error` rejects the Promise; send
/// `{"__value": v}` to resolve with a `v` that has such a key.
pub fn execute(code: &str, defs: &[Value], tx: &mpsc::UnboundedSender<Msg>, settled: &smpsc::Receiver<(usize, String)>) {
    if let Err(e) = run_js(code, defs, tx, settled) {
        let _ = tx.send(Msg::Out(json!({"ev": "throw", "error": e})));
    }
}

fn run_js(code: &str, defs: &[Value], tx: &mpsc::UnboundedSender<Msg>, settled: &smpsc::Receiver<(usize, String)>) -> Result<(), String> {
    let rt = Runtime::new().map_err(|e| format!("no JS runtime: {e}"))?;
    rt.set_memory_limit(MEMORY_LIMIT);
    let start = std::time::Instant::now();
    let paused = Arc::new(Mutex::new(Duration::ZERO));
    let over = {
        let paused = Arc::clone(&paused);
        move || start.elapsed().saturating_sub(*paused.lock().unwrap()) > CPU_LIMIT
    };
    rt.set_interrupt_handler(Some(Box::new(over.clone())));
    let ctx = Context::full(&rt).map_err(|e| format!("no JS context: {e}"))?;
    let names = Value::from(defs.iter().map(|d| d["name"].clone()).collect::<Vec<_>>()).to_string();
    let all = defs.to_vec();
    ctx.with(|ctx: Ctx| -> rquickjs::Result<()> {
        let g = ctx.globals();
        let t = tx.clone();
        g.set(
            "__call",
            Function::new(ctx.clone(), move |n: usize, name: String, args: String| {
                let _ = t.send(Msg::Call { n, name, args });
            })?,
        )?;
        let t = tx.clone();
        g.set(
            "__out",
            Function::new(ctx.clone(), move |s: String| {
                let _ = t.send(Msg::Out(serde_json::from_str(&s).unwrap_or(Value::Null)));
            })?,
        )?;
        g.set("__list", Function::new(ctx.clone(), move || names.clone())?)?;
        g.set(
            "__search",
            Function::new(ctx.clone(), move |q: String| -> String {
                let hits: Vec<Value> = toolsearch::search(&all, &q, FOUND).into_iter().map(|i| found(&all[i])).collect();
                Value::from(hits).to_string()
            })?,
        )?;
        Ok(())
    })
    .map_err(|e| format!("setup failed: {e}"))?;
    let timeout = || format!("stopped: over {} s of JS time", CPU_LIMIT.as_secs());
    // the prelude first, so the program's line numbers are its own
    let body = format!("{}(async () => {{ {code}\n}})().then(__return, __throw).catch(__throw);", "\n".repeat(BODY_AT));
    ctx.with(|ctx: Ctx| ctx.eval::<(), _>(prelude(defs)).and_then(|_| ctx.eval::<(), _>(body)).map_err(|e| exception(&ctx, &e))).map_err(|e| {
        if over() {
            timeout()
        } else {
            e
        }
    })?;
    loop {
        // Err: a job threw past every handler, or the time limit cut it
        while !over() && rt.execute_pending_job().unwrap_or(true) {}
        if over() {
            return Err(timeout());
        }
        match ctx.with(|ctx: Ctx| ctx.eval::<i32, _>("__state()")) {
            Ok(1) => {}
            Ok(0) => return Ok(()),
            _ => return Err("the program did not finish (a promise that never settles?)".into()),
        }
        let t0 = std::time::Instant::now();
        let Ok((n, v)) = settled.recv() else { return Ok(()) };
        *paused.lock().unwrap() += t0.elapsed();
        ctx.with(|ctx: Ctx| ctx.globals().get::<_, Function>("__settle").and_then(|f| f.call::<_, ()>((n, v))))
            .map_err(|e| format!("settling a call failed: {e}"))?;
    }
}

fn exception(ctx: &Ctx, e: &rquickjs::Error) -> String {
    if matches!(e, rquickjs::Error::Exception) {
        let v = ctx.catch();
        if let Some(ex) = v.as_exception() {
            return ex.message().unwrap_or_else(|| "exception".into());
        }
        if let Some(s) = v.as_string() {
            return s.to_string().unwrap_or_default();
        }
        return "exception".into();
    }
    e.to_string()
}

/// One running program, driven by its host: [`Run::next`] a call, [`Run::settle`] it, until `None`,
/// then [`Run::finish`].
pub struct Run {
    rx: mpsc::UnboundedReceiver<Msg>,
    settle: smpsc::Sender<(usize, String)>,
    /// (tool name, result) of the calls answered so far, by number.
    calls: BTreeMap<usize, (String, Value)>,
    /// The "return" or "throw" event.
    end: Option<Value>,
    slots: Vec<Value>,
}

/// A call to answer.
#[derive(Debug)]
pub struct Call {
    pub n: usize,
    pub name: String,
    /// JSON.
    pub args: String,
}

impl Run {
    pub fn start(code: String, defs: Vec<Value>) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        let (settle, settled) = smpsc::channel();
        tokio::task::spawn_blocking(move || execute(&code, &defs, &tx, &settled));
        Self { rx, settle, calls: BTreeMap::new(), end: None, slots: Vec::new() }
    }

    /// The next call, or `None` when the program is over and every call it made has been handed out.
    pub async fn next(&mut self) -> Option<Call> {
        loop {
            match self.rx.recv().await? {
                Msg::Call { n, name, args } => return Some(Call { n, name, args }),
                Msg::Out(v) if v["ev"] == "slot" => self.slots.push(v),
                Msg::Out(v) => {
                    self.end.get_or_insert(v);
                }
            }
        }
    }

    pub fn settle(&mut self, call: &Call, result: Value) {
        let _ = self.settle.send((call.n, result.to_string())); // the program may be gone
        self.calls.insert(call.n, (call.name.clone(), result));
    }

    /// What the model is told: the returned value, and the results of calls the program did not use.
    /// After an error it gets every call that ran, so it does not repeat a change.
    pub fn finish(mut self) -> Value {
        let end = self.end.take().unwrap_or_else(|| json!({"ev": "throw", "error": "run_code crashed"}));
        let failed = end["ev"] != "return";
        let mut out = if failed { json!({"error": end["error"]}) } else { json!({"ok": true}) };
        let mut value = end["value"].clone();
        for s in &self.slots {
            let Some(slot) = s["i"].as_u64().and_then(|i| end["slots"].get(i as usize)) else { continue };
            let got = match s.get("error") {
                Some(e) => json!({"error": e}),
                None => s["value"].clone(),
            };
            match &slot["key"] {
                Value::String(k) => value[k] = got,
                k => value[k.as_u64().unwrap_or(0) as usize] = got,
            }
        }
        if !value.is_null() {
            out["result"] = value;
        }
        let unused: Vec<usize> = end["unused"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|n| n as usize).collect();
        let other: Vec<Value> =
            self.calls.into_iter().filter(|(n, _)| failed || unused.contains(n)).map(|(_, (tool, result))| json!({"tool": tool, "result": result})).collect();
        if !other.is_empty() {
            out["other_calls"] = other.into();
        }
        // logs come with whichever event followed them
        let log: Vec<&str> = std::iter::once(&end).chain(&self.slots).filter_map(|v| v["log"].as_str()).filter(|l| !l.is_empty()).collect();
        if !log.is_empty() {
            out["log"] = log.join("\n").into();
        }
        cap(out)
    }
}

/// An argument the definition does not declare (it would be ignored silently; the model should learn it).
pub(crate) fn unknown_arg(schema: &Value, args: &Value) -> Option<String> {
    let props = schema["function"]["parameters"]["properties"].as_object()?;
    args.as_object()?.keys().find(|k| !props.contains_key(*k)).cloned()
}

/// Keeps the result within [`MAX_OUTPUT`] chars so one run cannot flood the context.
pub fn cap(v: Value) -> Value {
    let s = v.to_string();
    if s.chars().count() <= MAX_OUTPUT {
        return v;
    }
    json!({"ok": v.get("error").is_none(), "truncated": true, "output": truncate(&s, MAX_OUTPUT),
           "note": "output cut: return less (filter or summarise inside the code)"})
}
