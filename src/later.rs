//! Work that may outlive the model's round: a `run_code` program (and the calls it makes) answers with a
//! status and an id when it takes too long, goes on by itself, and its result is handed to the model before
//! a later round (see [`Table::take_late`] and [`crate::Hooks::late`]). Came from irori-agent.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{mpsc as smpsc, Arc, Mutex, MutexGuard};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, watch, Semaphore};
use tokio::time::Instant;

use crate::code::{cap, execute, Msg, MAX_CALLS};
use crate::llm::Part;

/// How long the model waits before it goes on without the result.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Waiting for the user's OK.
    pub ask: Duration,
    /// Running.
    pub run: Duration,
}

pub const LIMITS: Limits = Limits { ask: Duration::from_secs(3), run: Duration::from_secs(5) };
/// Chars of one late result the model gets.
const MAX_LATE: usize = 81_000;
/// Calls of a program that only read, running at once.
pub const READS: usize = 4;

pub const NOTE_WAITING: &str = "waiting = the user has not approved it yet: it has NOT run. The result comes later by itself. Go on with work that does not depend on it; do not call it again, and do not say it is done.";
pub const NOTE_RUNNING: &str = "running = it started and has not finished. The result comes later by itself. Go on with work that does not depend on it; do not call it again, and do not say it is done.";
pub const TURN_STOPPED: &str = "the user stopped the turn";
pub const CANCELLED: &str = "cancelled: the program failed before this call started";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// Not started.
    Queued,
    /// Waiting for the user's OK.
    Asking,
    Running,
}

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Phase::Queued => "queued",
            Phase::Asking => "asking",
            Phase::Running => "running",
        }
    }
    /// What the model reads.
    pub fn status(self) -> &'static str {
        if self == Phase::Running {
            "running"
        } else {
            "waiting"
        }
    }
}

pub struct Unit {
    /// The app's row for it (None: nothing to show).
    pub call: Option<String>,
    pub tool: String,
    pub args: Value,
    pub phase: Phase,
    pub since: Instant,
    pub result: Option<Value>,
    /// Pictures it returned that the model has not been given yet.
    images: Vec<Part>,
    /// What the model knows it by, once it was told that it is still open.
    pub id: Option<String>,
    /// Its result goes to the model as a late result (calls inside a waiting program have an id but
    /// only the program's own result is handed over).
    late: bool,
    abort: Option<tokio::task::AbortHandle>,
    /// Why it was aborted.
    cancel: Option<&'static str>,
}

/// A finished unit that has a row.
pub struct Finished<'a> {
    pub call: &'a str,
    pub tool: &'a str,
    pub args: &'a Value,
    pub result: &'a Value,
    pub images: usize,
    /// Why it was cancelled, when it never ran.
    pub never_ran: Option<&'static str>,
}

/// How the app watches the work (a panel, a log). Every method does nothing by default.
#[async_trait]
pub trait Observer: Send + Sync {
    async fn phase(&self, _call: &str, _phase: Phase) {}
    async fn finished(&self, _unit: Finished<'_>) {}
    /// [`Table::wait`] started (true) or stopped waiting.
    async fn idle(&self, _on: bool) {}
}

/// An [`Observer`] that watches nothing.
pub struct NoObserver;
impl Observer for NoObserver {}

#[derive(Default)]
struct State {
    units: BTreeMap<u64, Unit>,
    next: u64,
    ids: u64,
    /// Programs that have not wound up yet.
    programs: usize,
    /// The turn is over: nothing starts any more.
    closed: bool,
}

/// The work of one turn.
#[derive(Clone)]
pub struct Table {
    pub limits: Limits,
    observer: Arc<dyn Observer>,
    state: Arc<Mutex<State>>,
    changed: watch::Sender<()>,
}

impl Table {
    pub fn new(observer: Arc<dyn Observer>) -> Self {
        Self { limits: LIMITS, observer, state: Arc::default(), changed: watch::channel(()).0 }
    }
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }
    pub fn subscribe(&self) -> watch::Receiver<()> {
        self.changed.subscribe()
    }
    fn bump(&self) {
        self.changed.send_replace(());
    }

    pub fn add(&self, call: Option<String>, tool: &str, args: Value, phase: Phase) -> u64 {
        let mut s = self.lock();
        s.next += 1;
        let key = s.next;
        s.units.insert(key, Unit { call, tool: tool.into(), args, phase, since: Instant::now(), result: None, images: Vec::new(), id: None, late: false, abort: None, cancel: None });
        key
    }
    pub fn get<T>(&self, key: u64, f: impl FnOnce(&Unit) -> T) -> T {
        f(&self.lock().units[&key])
    }

    /// Keeps a call's pictures for the model; set before the call finishes.
    pub fn put_images(&self, key: u64, images: Vec<Part>) {
        self.lock().units.get_mut(&key).expect("unit").images = images;
    }
    /// The pictures of finished calls the model has not been given yet.
    pub fn take_images(&self) -> Vec<Part> {
        self.lock().units.values_mut().filter(|u| u.result.is_some()).flat_map(|u| std::mem::take(&mut u.images)).collect()
    }

    pub async fn phase(&self, key: u64, phase: Phase) {
        let call = {
            let mut s = self.lock();
            let u = s.units.get_mut(&key).expect("unit");
            if u.phase == phase || u.result.is_some() {
                return;
            }
            (u.phase, u.since) = (phase, Instant::now());
            u.call.clone()
        };
        if let Some(c) = call {
            self.observer.phase(&c, phase).await;
        }
        self.bump();
    }

    /// An open unit the model was already told about that `is` the same call.
    pub fn open_like(&self, is: impl Fn(&Unit) -> bool) -> Option<u64> {
        self.lock().units.iter().find(|(_, u)| u.id.is_some() && u.result.is_none() && is(u)).map(|(k, _)| *k)
    }

    /// Runs `fut` as the unit's work, in a task that can be aborted, and records how it ended.
    pub async fn run(&self, key: u64, fut: impl Future<Output = Value> + Send + 'static) -> Value {
        let task = {
            let mut s = self.lock();
            let closed = s.closed;
            let u = s.units.get_mut(&key).expect("unit");
            if let Some(v) = &u.result {
                return v.clone(); // cancelled before its turn came
            }
            // still a task, so the end is recorded in one place
            let t = tokio::spawn(async move { if closed { json!({"error": TURN_STOPPED}) } else { fut.await } });
            u.abort = Some(t.abort_handle());
            t
        };
        let v = match task.await {
            Ok(v) => v,
            Err(e) if e.is_cancelled() => json!({"error": self.get(key, |u| u.cancel).unwrap_or(TURN_STOPPED)}),
            Err(e) => json!({"error": format!("the tool crashed: {e}")}),
        };
        self.finish(key, v.clone()).await;
        v
    }

    /// Records the result.
    pub async fn finish(&self, key: u64, v: Value) {
        let row = {
            let mut s = self.lock();
            let u = s.units.get_mut(&key).expect("unit");
            if u.result.is_some() {
                return;
            }
            u.result = Some(v.clone());
            u.abort = None;
            let never_ran = u.cancel.filter(|_| u.phase != Phase::Running);
            u.call.clone().map(|c| (c, u.tool.clone(), u.args.clone(), u.images.len(), never_ran))
        };
        if let Some((call, tool, args, images, never_ran)) = row {
            self.observer.finished(Finished { call: &call, tool: &tool, args: &args, result: &v, images, never_ran }).await;
        }
        self.bump();
    }

    /// Aborts the running unit of a row. Holds no strong reference, so the app's own event source
    /// (which the [`Observer`] may hold) can keep it without a cycle.
    pub fn stopper(&self) -> impl Fn(&str, &'static str) + Send + Sync {
        let state = Arc::downgrade(&self.state);
        move |call, why| {
            let Some(state) = state.upgrade() else { return };
            // the abort ends the task, and its finish() tells the observer and the model
            for u in state.lock().unwrap().units.values_mut().filter(|u| u.call.as_deref() == Some(call) && u.phase == Phase::Running && u.result.is_none()) {
                if let Some(a) = &u.abort {
                    u.cancel = Some(why);
                    a.abort();
                }
            }
        }
    }

    /// Ends a call that has not started; one that is running goes on.
    pub async fn cancel_unstarted(&self, key: u64, why: &'static str) {
        let abort = {
            let mut s = self.lock();
            let u = s.units.get_mut(&key).expect("unit");
            if u.result.is_some() || u.phase == Phase::Running {
                return;
            }
            u.cancel = Some(why);
            u.abort.clone()
        };
        match abort {
            Some(a) => a.abort(),
            None => self.finish(key, json!({"error": why})).await,
        }
    }

    /// Tells the model to go on: gives the unit an id (or keeps `id`) and says how it stands.
    /// `late`: its result is handed over when it comes.
    pub fn detach(&self, key: u64, id: Option<&str>, late: bool) -> Value {
        let mut s = self.lock();
        let new = s.ids + 1;
        let u = s.units.get_mut(&key).expect("unit");
        let fresh = u.id.is_none() && id.is_none();
        let id = u.id.get_or_insert_with(|| id.map_or_else(|| format!("w{new}"), String::from)).clone();
        u.late |= late;
        let v = json!({"status": u.phase.status(), "id": id});
        if fresh {
            s.ids = new;
        }
        v
    }

    /// The results that came in since the model was last told, one JSON line each.
    pub fn take_late(&self) -> Option<String> {
        let mut lines = Vec::new();
        for u in self.lock().units.values_mut().filter(|u| u.late) {
            let Some(v) = &u.result else { continue };
            u.late = false;
            let s = v.to_string();
            let v = if s.chars().count() > MAX_LATE { crate::context::clip(&s, MAX_LATE).into() } else { v.clone() };
            lines.push(json!({"id": u.id, "tool": u.tool, "result": v}).to_string());
        }
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    /// (results ready to hand over, still open)
    pub fn late_counts(&self) -> (usize, usize) {
        let s = self.lock();
        let ready = s.units.values().filter(|u| u.late && u.result.is_some()).count();
        (ready, s.units.values().filter(|u| u.late).count() - ready)
    }

    /// Waits until a result is ready to hand over (`all`: until nothing is open).
    pub async fn wait(&self, all: bool) {
        let mut ch = self.subscribe();
        let mut told = false;
        loop {
            ch.borrow_and_update();
            let (ready, open) = self.late_counts();
            if open == 0 || (!all && ready > 0) {
                if told {
                    self.observer.idle(false).await;
                }
                return;
            }
            if !std::mem::replace(&mut told, true) {
                self.observer.idle(true).await;
            }
            let _ = ch.changed().await;
        }
    }

    /// The turn is over: stops what runs, and returns the late results, the stopped ones included.
    pub async fn stop_all(&self) -> Option<String> {
        let open: Vec<u64> = {
            let mut s = self.lock();
            s.closed = true;
            for u in s.units.values_mut().filter(|u| u.result.is_none()) {
                u.cancel = Some(TURN_STOPPED);
                if let Some(a) = &u.abort {
                    a.abort();
                }
            }
            s.units.iter().filter(|(_, u)| u.result.is_none() && u.abort.is_none()).map(|(k, _)| *k).collect()
        };
        for k in open {
            self.finish(k, json!({"error": TURN_STOPPED})).await;
        }
        // aborted tasks drop their commands (and kill them) as they unwind
        let mut ch = self.subscribe();
        let _ = tokio::time::timeout(Duration::from_millis(500), async {
            loop {
                ch.borrow_and_update();
                {
                    let s = self.lock();
                    if s.programs == 0 && s.units.values().all(|u| u.result.is_some()) {
                        return;
                    }
                }
                let _ = ch.changed().await;
            }
        })
        .await;
        self.take_late()
    }
}

/// The work of one call, given its unit's key. It marks the unit [`Phase::Running`] when it starts (after
/// any approval): until then the model is told the call is waiting.
pub type Job = Box<dyn FnOnce(u64) -> Pin<Box<dyn Future<Output = Value> + Send>> + Send>;

/// What a program's call turns into.
pub enum Prepared {
    /// The same call is already open: its result settles this one too.
    Same(u64),
    Run {
        /// The app's row for it.
        row: Option<String>,
        /// Only reads: may run next to others. Anything else runs in call order.
        reads: bool,
        job: Job,
    },
}

/// The app behind one program.
#[async_trait]
pub trait Host: Send + 'static {
    /// The program's `n`th call; `args` is an object. An `Err` rejects its Promise.
    async fn prepare(&mut self, n: usize, name: &str, args: &Value) -> Result<Prepared, String>;
    /// The JSON a call's Promise resolves with (see [`crate::code::execute`]).
    fn to_js(v: &Value) -> String {
        v.to_string()
    }
    /// The program wound up: its whole value.
    async fn ended(&mut self, _value: &Value) {}
}

/// Runs a program and answers as soon as it is done, or after [`Table::limits`] with a status and an id;
/// the program then goes on by itself and its value comes as a late result of the tool `run_code`.
pub async fn run_program(table: &Table, code: String, defs: Vec<Value>, args: Value, host: impl Host) -> Value {
    let (tx, rx) = mpsc::unbounded_channel::<Msg>();
    let (settle, settled) = smpsc::channel();
    tokio::task::spawn_blocking(move || execute(&code, &defs, &tx, &settled));
    let (lane, mut jobs) = mpsc::unbounded_channel::<Lane>();
    tokio::spawn(async move {
        while let Some(j) = jobs.recv().await {
            j().await;
        }
    });
    let unit = table.add(None, "run_code", args, Phase::Running);
    let p = Program {
        table: table.clone(),
        host,
        unit,
        start: Instant::now(),
        settle,
        lane,
        reads: Arc::new(Semaphore::new(READS)),
        calls: Vec::new(),
        sent: 0,
        ret: None,
        slots: Vec::new(),
        told: false,
    };
    table.lock().programs += 1;
    let (front, answer) = oneshot::channel();
    tokio::spawn(p.drive(rx, front));
    answer.await.unwrap_or_else(|_| json!({"error": "run_code crashed"}))
}

type Lane = Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = ()> + Send>> + Send>;

/// How the program ended: its value with nulls where Promises go, or its error.
struct Ret {
    value: Value,
    error: Option<String>,
    log: String,
}

/// Something returned that settles by itself.
struct Slot {
    /// Key in the returned array / object; None: a call the program neither used nor returned.
    key: Option<Value>,
    unit: u64,
    /// The call (its unit) behind a returned Promise, None for one made of several.
    of: Option<u64>,
}

struct Program<H> {
    table: Table,
    host: H,
    /// The program as a whole, for when it is still going.
    unit: u64,
    start: Instant,
    settle: smpsc::Sender<(usize, String)>,
    lane: mpsc::UnboundedSender<Lane>,
    reads: Arc<Semaphore>,
    /// Units of the calls, by their number - 1 (None: refused before it became one).
    calls: Vec<Option<u64>>,
    sent: usize,
    ret: Option<Ret>,
    slots: Vec<Slot>,
    /// The model has its answer (the first one).
    told: bool,
}

impl<H: Host> Program<H> {
    async fn drive(mut self, mut rx: mpsc::UnboundedReceiver<Msg>, front: oneshot::Sender<Value>) {
        let mut front = Some(front);
        let mut ch = self.table.subscribe();
        let mut js = true;
        loop {
            ch.borrow_and_update();
            let at = self.answer_at();
            if !self.told {
                if at.is_none_or(|t| Instant::now() >= t) {
                    let v = self.answer();
                    let _ = front.take().expect("first answer").send(v);
                    self.told = true;
                }
            } else if self.ret.is_some() && !self.done(self.unit) {
                // it was still going when the model went on: its value is a late result
                let v = self.answer();
                self.table.finish(self.unit, v).await;
            }
            if !js && self.told && self.open() == 0 && self.calls.iter().flatten().all(|k| self.done(*k)) && self.done(self.unit) {
                break;
            }
            let timer = at.filter(|_| !self.told);
            tokio::select! {
                m = rx.recv(), if js => match m {
                    Some(Msg::Call { n, name, args }) => self.start_call(n, name, args).await,
                    Some(Msg::Out(v)) => self.out(v).await,
                    None => {
                        js = false;
                        if self.ret.is_none() {
                            self.fail("run_code crashed".into(), String::new()).await;
                        }
                    }
                },
                _ = ch.changed() => {}
                () = tokio::time::sleep_until(timer.unwrap_or_else(Instant::now)), if timer.is_some() => {}
            }
        }
        let whole = self.value(false);
        self.host.ended(&whole).await;
        self.table.lock().programs -= 1;
        self.table.bump();
    }

    fn done(&self, unit: u64) -> bool {
        self.table.get(unit, |u| u.result.is_some())
    }
    fn open(&self) -> usize {
        self.slots.iter().filter(|s| !self.done(s.unit)).count()
    }

    /// When the model gets its answer if nothing else happens; None: now.
    fn answer_at(&self) -> Option<Instant> {
        if self.ret.is_some() && self.open() == 0 {
            return None;
        }
        let l = self.table.limits;
        let (mut asking, mut running, mut last) = (None, false, self.start);
        for k in self.calls.iter().flatten() {
            self.table.get(*k, |u| {
                if u.result.is_none() {
                    match u.phase {
                        Phase::Asking => asking = Some(u.since.max(self.start)), // the card may be older than this program
                        Phase::Running => {
                            running = true;
                            last = last.max(u.since); // a card answered late starts the clock again
                        }
                        Phase::Queued => {}
                    }
                }
            });
        }
        Some(match asking {
            Some(t) if !running => t + l.ask,
            _ => last + l.run,
        })
    }

    /// What the model is told now; whatever is still open gets an id and comes later.
    fn answer(&mut self) -> Value {
        if self.ret.is_some() {
            return self.value(true);
        }
        let phase = self.waiting_for(None);
        let mut v = self.table.detach(self.unit, None, true);
        v["status"] = phase.status().into();
        let id = v["id"].as_str().unwrap_or_default().to_string();
        let open: Vec<Value> = self
            .calls
            .iter()
            .flatten()
            .filter(|k| !self.done(**k))
            .map(|k| {
                self.table.detach(*k, Some(&id), false);
                self.table.get(*k, |u| {
                    // long arguments (text piped into a command) would fill the model's context
                    let s = u.args.to_string();
                    let args = if s.chars().count() > MAX_LATE { crate::context::clip(&s, MAX_LATE).into() } else { u.args.clone() };
                    json!({"tool": u.tool, "args": args, "status": u.phase.status()})
                })
            })
            .collect();
        v["calls"] = open.into();
        v["note"] = format!("The program is still going; its result comes later. {}", if phase == Phase::Running { NOTE_RUNNING } else { NOTE_WAITING }).into();
        v
    }

    /// How a call stands, or (None, a finished call) the program: it waits for the user once a card is up.
    fn waiting_for(&self, call: Option<u64>) -> Phase {
        match call.map(|k| self.table.get(k, |u| (u.phase, u.result.is_some()))) {
            Some((p, false)) if p != Phase::Queued => p,
            _ if self.calls.iter().flatten().any(|k| self.table.get(*k, |u| u.result.is_none() && u.phase == Phase::Asking)) => Phase::Asking,
            _ => Phase::Running,
        }
    }

    /// The program's value with every slot filled in; `tell`: hand the open ones over later.
    fn value(&self, tell: bool) -> Value {
        let r = self.ret.as_ref().expect("returned");
        let mut out = match &r.error {
            Some(e) => json!({"error": e}),
            None => json!({"ok": true}),
        };
        let mut value = r.value.clone();
        let (mut other, mut notes) = (Vec::new(), [false; 2]);
        for s in &self.slots {
            let got = self.table.get(s.unit, |u| u.result.clone());
            let v = got.unwrap_or_else(|| {
                let phase = self.waiting_for(s.of.or(if s.key.is_none() { Some(s.unit) } else { None }));
                notes[usize::from(phase == Phase::Running)] = true;
                let mut v = if tell { self.table.detach(s.unit, None, true) } else { json!({}) };
                v["status"] = phase.status().into();
                if let (true, Some(k), Some(id)) = (tell, s.of, v["id"].as_str()) {
                    self.table.detach(k, Some(id), false);
                }
                v
            });
            match &s.key {
                Some(Value::String(k)) => value[k] = v,
                Some(k) => value[k.as_u64().unwrap_or(0) as usize] = v,
                None => other.push(json!({"tool": self.table.get(s.unit, |u| u.tool.clone()), "result": v})),
            }
        }
        if !value.is_null() {
            out["result"] = value;
        }
        if !other.is_empty() {
            out["other_calls"] = other.into();
        }
        if !r.log.is_empty() {
            out["log"] = r.log.clone().into();
        }
        let mut out = cap(out);
        if tell && notes != [false; 2] {
            let n: Vec<&str> = [NOTE_WAITING, NOTE_RUNNING].into_iter().zip(notes).filter(|(_, on)| *on).map(|(n, _)| n).collect();
            out["note"] = n.join(" ").into();
        }
        out
    }

    async fn start_call(&mut self, n: usize, name: String, args: String) {
        self.sent += 1;
        self.calls.resize(n, None);
        if let Err(e) = self.try_call(n, &name, &args).await {
            let _ = self.settle.send((n, json!({"error": e}).to_string()));
        }
    }

    async fn try_call(&mut self, n: usize, name: &str, args: &str) -> Result<(), String> {
        if self.sent > MAX_CALLS {
            return Err(format!("more than {MAX_CALLS} tool calls in one run_code"));
        }
        let args: Value = match serde_json::from_str(args) {
            Ok(v @ Value::Object(_)) => v,
            Ok(Value::Null) => json!({}),
            _ => return Err("pass one object of arguments".into()),
        };
        let (row, reads, job) = match self.host.prepare(n, name, &args).await? {
            Prepared::Same(k) => {
                // no second run: its result settles this one too
                self.calls[n - 1] = Some(k);
                let (t, settle) = (self.table.clone(), self.settle.clone());
                tokio::spawn(async move {
                    let mut ch = t.subscribe();
                    loop {
                        ch.borrow_and_update();
                        if let Some(v) = t.get(k, |u| u.result.clone()) {
                            let _ = settle.send((n, H::to_js(&v)));
                            return;
                        }
                        let _ = ch.changed().await;
                    }
                });
                return Ok(());
            }
            Prepared::Run { row, reads, job } => (row, reads, job),
        };
        let key = self.table.add(row, name, args, Phase::Queued);
        if self.told && !self.done(self.unit) {
            // a program the model already waits for: its calls answer to the same id
            if let Some(id) = self.table.get(self.unit, |u| u.id.clone()) {
                self.table.detach(key, Some(&id), false);
            }
        }
        self.calls[n - 1] = Some(key);
        let (table, settle) = (self.table.clone(), self.settle.clone());
        let run = move || async move {
            let v = table.run(key, job(key)).await;
            let _ = settle.send((n, H::to_js(&v)));
        };
        if reads {
            let sem = Arc::clone(&self.reads);
            tokio::spawn(async move {
                let _permit = sem.acquire_owned().await;
                run().await;
            });
        } else {
            let _ = self.lane.send(Box::new(move || Box::pin(run())));
        }
        Ok(())
    }

    /// `__out` from the prelude.
    async fn out(&mut self, v: Value) {
        let log = v["log"].as_str().unwrap_or_default().to_string();
        let unit_of = |calls: &[Option<u64>], n: &Value| n.as_u64().and_then(|n| calls.get(n as usize - 1).copied().flatten());
        match v["ev"].as_str() {
            Some("return") => {
                for s in v["slots"].as_array().into_iter().flatten() {
                    let of = unit_of(&self.calls, &s["call"]);
                    let tool = of.map_or_else(|| format!("run_code: {}", s["key"]), |k| self.table.get(k, |u| u.tool.clone()));
                    let unit = self.table.add(None, &tool, Value::Null, Phase::Running);
                    self.slots.push(Slot { key: Some(s["key"].clone()), unit, of });
                }
                for n in v["unused"].as_array().into_iter().flatten() {
                    if let Some(unit) = unit_of(&self.calls, n) {
                        self.slots.push(Slot { key: None, unit, of: None });
                    }
                }
                self.ret = Some(Ret { value: v["value"].clone(), error: None, log });
                if !self.told {
                    self.table.finish(self.unit, Value::Null).await;
                }
            }
            Some("slot") => {
                if let Some(s) = v["i"].as_u64().and_then(|i| self.slots.get(i as usize)) {
                    let unit = s.unit;
                    let got = match v["error"].as_str() {
                        Some(e) => json!({"error": e}),
                        None => cap(v["value"].clone()),
                    };
                    self.table.finish(unit, got).await;
                }
            }
            _ => self.fail(v["error"].as_str().unwrap_or("the program failed").into(), log).await,
        }
    }

    /// The program is over without a value: calls that have not started are cancelled, the rest is reported.
    async fn fail(&mut self, error: String, log: String) {
        for i in 0..self.slots.len() {
            self.table.finish(self.slots[i].unit, json!({"error": error})).await;
        }
        if self.ret.is_some() {
            return; // only Promises it had returned were left
        }
        let open: Vec<u64> = self.calls.iter().flatten().copied().filter(|k| !self.done(*k)).collect();
        for k in open {
            self.table.cancel_unstarted(k, CANCELLED).await;
            self.slots.push(Slot { key: None, unit: k, of: None });
        }
        self.ret = Some(Ret { value: Value::Null, error: Some(error), log });
        if !self.told {
            self.table.finish(self.unit, Value::Null).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `sleep({ms})` takes that long and returns it.
    struct Sleeper(Table);

    #[async_trait]
    impl Host for Sleeper {
        async fn prepare(&mut self, _: usize, _: &str, args: &Value) -> Result<Prepared, String> {
            let ms = args["ms"].as_u64().unwrap_or(0);
            let t = self.0.clone();
            let job: Job = Box::new(move |key| {
                Box::pin(async move {
                    t.phase(key, Phase::Running).await;
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                    json!({"slept": ms})
                })
            });
            Ok(Prepared::Run { row: None, reads: true, job })
        }
    }

    async fn run(table: &Table, code: &str) -> Value {
        let defs = vec![json!({"name": "sleep", "inputSchema": {}})];
        run_program(table, code.into(), defs, json!({}), Sleeper(table.clone())).await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_slow_program_answers_first_and_delivers_later() {
        let mut t = Table::new(Arc::new(NoObserver));
        t.limits = Limits { ask: Duration::from_millis(100), run: Duration::from_millis(200) };
        assert_eq!(run(&t, "return sleep({ms: 1})").await, json!({"ok": true, "result": {"slept": 1}}));
        assert!(t.take_late().is_none());
        let v = run(&t, "const r = await sleep({ms: 600}); return r.slept").await;
        assert_eq!((v["status"].as_str(), v["id"].as_str()), (Some("running"), Some("w1")), "{v}");
        t.wait(true).await;
        let late: Value = serde_json::from_str(&t.take_late().unwrap()).unwrap();
        assert_eq!(late, json!({"id": "w1", "tool": "run_code", "result": {"ok": true, "result": 600}}));
        let v = run(&t, "return sleep({ms: 5000})").await;
        assert_eq!((v["status"].as_str(), v["calls"][0]["status"].as_str()), (Some("running"), Some("running")), "{v}");
        assert!(t.stop_all().await.unwrap().contains(TURN_STOPPED));
    }
}
