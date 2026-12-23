//! A small live check against a real OpenAI-compatible server: runs a few tasks with the loop's guards
//! off ("legacy") and on ("guarded") and prints how each run ended.
//!
//! ```sh
//! GOTOKU_URL=http://localhost:8080/v1 GOTOKU_MODEL=qwen3-4b RUNS=3 cargo run --example live_eval
//! ```
//! `GOTOKU_MODEL` defaults to the first id of `GET /models`; `GOTOKU_KEY` is sent as a bearer token.

use anyhow::Result;
use async_trait::async_trait;
use gotoku::agent::{run, LoopConfig};
use gotoku::tool::{function, req_str, Tool};
use gotoku::{Message, OpenAiLlm, Output, Toolbox};
use serde_json::{json, Value};

#[derive(Default)]
struct Ctx {
    notes: Vec<String>,
}

struct Calc;
#[async_trait]
impl Tool<Ctx> for Calc {
    fn schema(&self) -> Value {
        function(
            "calc",
            "Apply one arithmetic operation to two numbers.",
            json!({"a": {"type": "number"}, "op": {"type": "string", "enum": ["+", "-", "*", "/"]}, "b": {"type": "number"}}),
            &["a", "op", "b"],
        )
    }
    async fn call(&self, _: &mut Ctx, args: Value) -> Result<Output> {
        let num = |k: &str| args[k].as_f64().or_else(|| args[k].as_str().and_then(|s| s.trim().parse().ok())).unwrap_or(f64::NAN);
        let (a, b) = (num("a"), num("b"));
        let r = match req_str(&args, "op")? {
            "+" => a + b,
            "-" => a - b,
            "*" => a * b,
            _ => a / b,
        };
        Ok(json!({"result": r}).into())
    }
}

struct AddNote;
#[async_trait]
impl Tool<Ctx> for AddNote {
    fn schema(&self) -> Value {
        function("add_note", "Save a note for the user.", json!({"text": {"type": "string"}}), &["text"])
    }
    async fn call(&self, ctx: &mut Ctx, args: Value) -> Result<Output> {
        ctx.notes.push(req_str(&args, "text")?.into());
        Ok(json!({"ok": true}).into())
    }
}

struct Weather;
#[async_trait]
impl Tool<Ctx> for Weather {
    fn schema(&self) -> Value {
        function("get_weather", "Current weather of one city.", json!({"city": {"type": "string"}}), &["city"])
    }
    async fn call(&self, _: &mut Ctx, args: Value) -> Result<Output> {
        let city = req_str(&args, "city")?.to_lowercase();
        let t = if city.contains("osaka") || city.contains("大阪") {
            14
        } else if city.contains("tokyo") || city.contains("東京") {
            9
        } else {
            5
        };
        // a long report, as real tools return
        Ok(json!({"city": city, "temp_c": t, "report": "Clear skies. ".repeat(400)}).into())
    }
}

struct Lookup;
#[async_trait]
impl Tool<Ctx> for Lookup {
    fn schema(&self) -> Value {
        function("lookup", "Look up a person's phone number in the address book.", json!({"name": {"type": "string"}}), &["name"])
    }
    async fn call(&self, _: &mut Ctx, _: Value) -> Result<Output> {
        Ok(json!({"found": false}).into())
    }
}

struct Task {
    name: &'static str,
    prompt: &'static str,
    check: fn(&str, &Ctx) -> bool,
}

const TASKS: &[Task] = &[
    Task {
        name: "calc",
        prompt: "Use the calc tool to work out 123 * 45, then add 678 to it. Tell me the final number.",
        check: |a, _| a.replace(',', "").contains("6213"),
    },
    Task {
        name: "note",
        prompt: "Save a note that says 'buy milk', then tell me it is saved.",
        check: |_, c| c.notes.iter().any(|n| n.to_lowercase().contains("milk")),
    },
    Task {
        name: "weather",
        prompt: "Check the weather in Tokyo and in Osaka, then tell me which city is warmer.",
        check: |a, _| a.contains("Osaka") || a.contains("大阪"),
    },
    Task { name: "missing", prompt: "Find Taro Yamada's phone number.", check: |a, _| !a.trim().is_empty() },
];

fn legacy() -> LoopConfig {
    LoopConfig { max_steps: 10, max_repeats: 0, repair: false, max_result_chars: 0, coach: false, require_answer: false, ..Default::default() }
}

fn guarded() -> LoopConfig {
    LoopConfig { max_steps: 10, context_budget: Some(6000), ..Default::default() }
}

#[tokio::main]
async fn main() -> Result<()> {
    let url = std::env::var("GOTOKU_URL").unwrap_or_else(|_| "http://localhost:8080/v1".into());
    let mut llm = OpenAiLlm::new(&url, "")?;
    llm.api_key = std::env::var("GOTOKU_KEY").ok();
    llm.cache_prompt = Some(true);
    llm.model = match std::env::var("GOTOKU_MODEL") {
        Ok(m) => m,
        Err(_) => llm.models().await?.into_iter().next().ok_or_else(|| anyhow::anyhow!("no models at {url}"))?,
    };
    let runs: usize = std::env::var("RUNS").ok().and_then(|r| r.parse().ok()).unwrap_or(3);
    println!("model {} at {url}, {runs} runs per task and config", llm.model);
    println!("{:<8} {:<8} {:>3} {:<10} {:>5} {:>7} {:>7} {:>6} {:>8}", "config", "task", "run", "end", "steps", "repairs", "blocked", "masked", "ok");
    let mut totals = Vec::new();
    for (cname, cfg) in [("legacy", legacy()), ("guarded", guarded())] {
        let (mut ok, mut n, mut steps, mut errs) = (0, 0, 0, 0);
        for t in TASKS {
            for i in 0..runs {
                let mut tools = Toolbox::new();
                tools.add(Calc).add(AddNote).add(Weather).add(Lookup);
                let mut msgs = vec![
                    Message::new(
                        "system",
                        "You are a helpful assistant. Use the tools when they help. When the request is handled, write your answer and call done.",
                    ),
                    Message::new("user", t.prompt),
                ];
                let mut ctx = Ctx::default();
                n += 1;
                match run(&llm, &mut msgs, &tools, &mut ctx, &mut gotoku::agent::NoHooks, &cfg).await {
                    Ok(o) => {
                        let answer: String = msgs.iter().filter(|m| m.role == "assistant").map(Message::text).collect::<Vec<_>>().join("\n");
                        let good = (t.check)(&answer, &ctx);
                        ok += good as usize;
                        steps += o.steps;
                        println!(
                            "{cname:<8} {:<8} {i:>3} {:<10} {:>5} {:>7} {:>7} {:>6} {:>8}",
                            t.name,
                            format!("{:?}", o.end),
                            o.steps,
                            o.repairs,
                            o.blocked,
                            o.masked,
                            good
                        );
                    }
                    Err(e) => {
                        errs += 1;
                        println!("{cname:<8} {:<8} {i:>3} ERROR {e}", t.name);
                    }
                }
            }
        }
        totals.push(format!("{cname}: {ok}/{n} ok, {errs} errors, {steps} LLM rounds"));
    }
    println!("\n{}", totals.join("\n"));
    Ok(())
}
