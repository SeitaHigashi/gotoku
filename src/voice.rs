//! A spoken conversation on [`crate::run`].
//!
//! The app transcribes speech and calls [`Voice::hear`] whenever someone has said something. Its loop takes
//! the words with [`Voice::listen`], puts them into the messages ([`push_words`]) and runs
//! [`Voice::answer`]; the sentences to read out come out of the channel while the model writes them.
//! Whether the messages last for the whole call or are built for each answer is up to the app.

use std::{
    fmt,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};

use anyhow::Result;
use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::{mpsc::UnboundedSender, Notify};

use crate::{run, Content, Delta, Hooks, Llm, LoopConfig, Message, Outcome, Reply, Toolbox};

/// An LLM that is listened to: its text goes out sentence by sentence while it streams.
///
/// `W` is what the app knows of an utterance: the text alone, or also who said it and when.
pub struct Voice<'a, W = String> {
    llm: &'a dyn Llm,
    /// Said before a tool runs when nothing else was, so the wait is not silent. Empty: say nothing.
    filler: String,
    mouth: UnboundedSender<String>,
    /// What was said and not yet given to the model.
    said: Mutex<Vec<W>>,
    new: Notify,
    /// Nothing has been spoken in this turn.
    quiet: AtomicBool,
}

/// Someone spoke before this round said anything: the round is thrown away and starts over with their words.
#[derive(Debug)]
struct Interrupted;

impl fmt::Display for Interrupted {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("interrupted")
    }
}

impl std::error::Error for Interrupted {}

impl<'a, W> Voice<'a, W> {
    pub fn new(llm: &'a dyn Llm, filler: &str, mouth: UnboundedSender<String>) -> Self {
        Self { llm, filler: filler.into(), mouth, said: Mutex::new(Vec::new()), new: Notify::new(), quiet: AtomicBool::new(true) }
    }

    /// Takes what someone said, at any time.
    pub fn hear(&self, words: W) {
        self.said.lock().unwrap().push(words);
        self.new.notify_one();
    }

    /// Reads `text` out without the model.
    pub fn say(&self, text: String) {
        self.quiet.store(false, Ordering::Relaxed);
        let _ = self.mouth.send(text); // closed only when the call is over
    }

    /// Waits until something was said and takes all of it.
    pub async fn listen(&self) -> Vec<W> {
        self.wait().await;
        self.quiet.store(true, Ordering::Relaxed);
        std::mem::take(&mut *self.said.lock().unwrap())
    }

    /// Answers `msgs`, appending to them. `None`: someone went on speaking before the answer began; put their
    /// words into the same `msgs` and call it again.
    ///
    /// The reply is plain text, so set [`LoopConfig::done_tool`] to false.
    pub async fn answer<C: Send, H: Hooks>(
        &self,
        msgs: &mut Vec<Message>,
        tools: &Toolbox<C>,
        ctx: &mut C,
        hooks: &mut H,
        cfg: &LoopConfig,
    ) -> Result<Option<Outcome>>
    where
        W: Send,
    {
        match run(self, msgs, tools, ctx, hooks, cfg).await {
            Ok(o) => Ok(Some(o)),
            Err(e) if e.is::<Interrupted>() => Ok(None),
            Err(e) => Err(e),
        }
    }

    async fn wait(&self) {
        while self.said.lock().unwrap().is_empty() {
            self.new.notified().await;
        }
    }
}

#[async_trait]
impl<W: Send> Llm for Voice<'_, W> {
    async fn chat(&self, messages: &[Message], tools: &[Value], on_delta: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) -> Result<Reply> {
        let spoke = AtomicBool::new(false);
        let mut sentences = Sentences::default();
        let say = |s: String| {
            spoke.store(true, Ordering::Relaxed);
            self.say(s);
        };
        let mut each = |d: Delta| {
            if let Delta::Text(t) = &d {
                sentences.push(t).into_iter().for_each(&say);
            }
            on_delta(d);
        };
        let reply = {
            let mut round = std::pin::pin!(self.llm.chat(messages, tools, &mut each));
            loop {
                tokio::select! {
                    biased;
                    () = self.wait(), if !spoke.load(Ordering::Relaxed) => {
                        // it may have started to speak while we waited: then the words keep until the next round
                        if !spoke.load(Ordering::Relaxed) {
                            return Err(Interrupted.into());
                        }
                    }
                    r = &mut round => break r?,
                }
            }
        };
        sentences.rest().into_iter().for_each(&say);
        let calls = reply.message.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
        if calls && self.quiet.load(Ordering::Relaxed) && !self.filler.is_empty() {
            self.say(self.filler.clone()); // the channel takes it, and the next turn needs it again
        }
        Ok(reply)
    }
}

/// Adds what was said as a user message, or to the last one when that is still unanswered: some chat templates
/// reject two user turns in a row.
pub fn push_words(msgs: &mut Vec<Message>, text: String) {
    match msgs.last_mut() {
        Some(Message { role, content: Some(Content::Text(t)), .. }) if role == "user" => {
            t.push('\n');
            t.push_str(&text);
        }
        _ => msgs.push(Message::new("user", text)),
    }
}

/// Cuts streamed text into sentences to read out.
#[derive(Default)]
struct Sentences(String);

impl Sentences {
    fn push(&mut self, t: &str) -> Vec<String> {
        self.0.push_str(t);
        let mut out = Vec::new();
        // shortcut: cuts at Japanese marks, "!", "?" and line ends; an English "." waits for the end of the line
        while let Some((i, c)) = self.0.char_indices().find(|(_, c)| "。！？!?\n".contains(*c)) {
            // small models sometimes write a tool call as text; `repair` runs it, but nobody should hear it
            if self.0.contains("<tool") {
                break;
            }
            let rest = self.0.split_off(i + c.len_utf8());
            out.extend(readable(&std::mem::replace(&mut self.0, rest)));
        }
        out
    }

    fn rest(self) -> Option<String> {
        readable(&self.0).filter(|s| !s.contains("<tool"))
    }
}

/// None when there is nothing to pronounce.
fn readable(s: &str) -> Option<String> {
    let s = s.replace(['*', '#', '`'], "");
    s.contains(char::is_alphanumeric).then(|| s.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{call, reply, text, ScriptedLlm};
    use crate::{agent::NoHooks, tool::function, Output, Tool};
    use serde_json::json;
    use std::time::Duration;
    use tokio::{sync::mpsc::unbounded_channel, time::sleep};

    /// Thinks for a second before each scripted reply.
    struct Slow(ScriptedLlm);

    #[async_trait]
    impl Llm for Slow {
        async fn chat(&self, m: &[Message], t: &[Value], d: &mut (dyn for<'d> FnMut(Delta<'d>) + Send)) -> Result<Reply> {
            sleep(Duration::from_secs(1)).await;
            self.0.chat(m, t, d).await
        }
    }

    /// Takes a second.
    struct Weather;

    #[async_trait]
    impl Tool<()> for Weather {
        fn schema(&self) -> Value {
            function("weather", "", json!({}), &[])
        }
        async fn call(&self, _: &mut (), _: Value) -> Result<Output> {
            sleep(Duration::from_secs(1)).await;
            Ok(json!("晴れ").into())
        }
    }

    /// A call in which each utterance comes at its millisecond. Returns what was read out, the history as
    /// "role:text" and how each turn went.
    async fn a_call(replies: Vec<Message>, said: &[(u64, &str)]) -> (Vec<String>, Vec<String>, Vec<&'static str>) {
        let (mouth, mut spoken) = unbounded_channel();
        let llm = Slow(ScriptedLlm::new(replies));
        let voice = Voice::new(&llm, "待ってね", mouth);
        let mut tools = Toolbox::new();
        tools.add(Weather);
        let (mut msgs, mut turns) = (vec![Message::new("system", "s")], Vec::new());
        let cfg = LoopConfig { done_tool: false, ..Default::default() };
        let t0 = tokio::time::Instant::now();
        let people = async {
            for (at, text) in said {
                tokio::time::sleep_until(t0 + Duration::from_millis(*at)).await;
                voice.hear((*text).to_owned());
            }
            sleep(Duration::from_secs(60)).await;
        };
        let answers = async {
            loop {
                push_words(&mut msgs, voice.listen().await.join("\n"));
                turns.push(match voice.answer(&mut msgs, &tools, &mut (), &mut NoHooks, &cfg).await {
                    Ok(Some(_)) => "answered",
                    Ok(None) => "interrupted",
                    Err(_) => "failed",
                });
            }
        };
        tokio::select! { () = people => {}, () = answers => {} }
        spoken.close();
        let spoken = std::iter::from_fn(|| spoken.try_recv().ok()).collect();
        (spoken, msgs[1..].iter().map(|m| format!("{}:{}", m.role, m.text())).collect(), turns)
    }

    #[tokio::test(start_paused = true)]
    async fn weather_after_good_morning_is_the_same_conversation() {
        let replies = vec![text("おはよう！今日もよろしくね。"), reply(vec![call("weather", json!({}))]), text("晴れだよ。傘はいらないね。")];
        let (spoken, history, turns) = a_call(replies, &[(0, "おはよう"), (5000, "今日の天気は？"), (6500, "傘はいる？")]).await;
        assert_eq!(spoken, ["おはよう！", "今日もよろしくね。", "待ってね", "晴れだよ。", "傘はいらないね。"]);
        assert_eq!(turns, ["answered", "interrupted", "answered"]);
        assert_eq!(
            history,
            [
                "user:おはよう",
                "assistant:おはよう！今日もよろしくね。",
                "user:今日の天気は？",
                "assistant:",
                "tool:\"晴れ\"",
                "user:傘はいる？",
                "assistant:晴れだよ。傘はいらないね。"
            ],
            "what was said while the tool ran comes right after its result"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn speaking_before_the_answer_starts_it_over() {
        let (spoken, history, turns) = a_call(vec![text("おはよう、晴れだよ")], &[(0, "おはよう"), (500, "今日の天気は？")]).await;
        assert_eq!((spoken, turns), (vec!["おはよう、晴れだよ".to_owned()], vec!["interrupted", "answered"]));
        assert_eq!(history, ["user:おはよう\n今日の天気は？", "assistant:おはよう、晴れだよ"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_turn_keeps_the_words_for_the_next_one() {
        let (spoken, history, turns) = a_call(vec![], &[(0, "おはよう"), (5000, "聞こえる？")]).await;
        assert_eq!((spoken.len(), turns), (0, vec!["failed", "failed"]));
        assert_eq!(history, ["user:おはよう\n聞こえる？"]);
    }

    #[test]
    fn sentences_are_cut_as_they_stream() {
        let mut s = Sentences::default();
        assert_eq!(s.push("うん、**3.5"), [""; 0]);
        assert_eq!(s.push("度**だよ！？寒"), ["うん、3.5度だよ！"]);
        assert_eq!(s.push("いね。\n"), ["寒いね。"]);
        assert_eq!(s.push("<tool_call>\n{}"), [""; 0]);
        assert_eq!(s.rest(), None);
        assert_eq!(Sentences("またね".into()).rest().as_deref(), Some("またね"));
    }
}
