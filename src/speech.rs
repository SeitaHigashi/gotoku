//! Speech to text and text to speech over the OpenAI audio endpoints (OpenRouter, a local server).

use std::time::Duration;

use anyhow::{bail, Context, Result};
use reqwest::{header::CONTENT_TYPE, multipart, Client, RequestBuilder, Response};
use serde_json::{json, Value};

/// One server that has `/audio/transcriptions`, `/audio/speech` or both.
pub struct SpeechApi {
    client: Client,
    base_url: String,
    pub api_key: Option<String>,
}

/// Speech that is still being downloaded: 16-bit mono PCM.
pub struct Speech {
    body: Response,
    pub rate: u32,
    /// A sample cut in two by the network.
    odd: Vec<u8>,
}

impl Speech {
    /// The next samples, or `None` at the end.
    pub async fn next(&mut self) -> Result<Option<Vec<i16>>> {
        let Some(chunk) = self.body.chunk().await? else { return Ok(None) };
        self.odd.extend_from_slice(&chunk);
        let pcm: Vec<i16> = self.odd.chunks(2).filter_map(|b| Some(i16::from_le_bytes(b.try_into().ok()?))).collect();
        self.odd.drain(..pcm.len() * 2);
        Ok(Some(pcm))
    }
}

impl SpeechApi {
    pub fn new(base_url: &str) -> Result<Self> {
        let client = Client::builder().connect_timeout(Duration::from_secs(15)).timeout(Duration::from_secs(60)).build()?;
        Ok(Self { client, base_url: base_url.trim_end_matches('/').into(), api_key: None })
    }

    /// Mono `pcm` at `rate` Hz to text. `language` is an ISO 639-1 code.
    pub async fn transcribe(&self, model: &str, language: &str, pcm: &[i16], rate: u32) -> Result<String> {
        let file = multipart::Part::bytes(wav(pcm, rate)).file_name("speech.wav").mime_str("audio/wav")?;
        let form =
            multipart::Form::new().text("model", model.to_owned()).text("language", language.to_owned()).text("response_format", "json").part("file", file);
        let v: Value = self.send(self.post("/audio/transcriptions").multipart(form)).await?.json().await?;
        Ok(v["text"].as_str().with_context(|| format!("no text in {v}"))?.trim().to_owned())
    }

    /// Returns as soon as the server answers; read the sound with [`Speech::next`].
    pub async fn speak(&self, model: &str, voice: &str, text: &str) -> Result<Speech> {
        let body = json!({"model": model, "voice": voice, "input": text, "response_format": "pcm"});
        let body = self.send(self.post("/audio/speech").json(&body)).await?;
        let rate = pcm_rate(body.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or_default());
        Ok(Speech { body, rate, odd: Vec::new() })
    }

    fn post(&self, path: &str) -> RequestBuilder {
        let r = self.client.post(format!("{}{path}", self.base_url));
        match &self.api_key {
            Some(k) => r.bearer_auth(k),
            None => r,
        }
    }

    async fn send(&self, r: RequestBuilder) -> Result<Response> {
        let r = r.send().await?;
        let status = r.status();
        if status.is_success() {
            return Ok(r);
        }
        let body: String = r.text().await.unwrap_or_default().chars().take(400).collect();
        bail!("{status}: {body}")
    }
}

/// `audio/pcm;rate=24000;channels=1` -> 24000, which is also what a server that names no rate usually means.
fn pcm_rate(content_type: &str) -> u32 {
    content_type.split(';').find_map(|p| p.trim().strip_prefix("rate=")?.parse().ok()).unwrap_or(24_000)
}

/// 16-bit mono WAV.
fn wav(pcm: &[i16], rate: u32) -> Vec<u8> {
    let len = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend(pcm.iter().flat_map(|s| s.to_le_bytes()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    /// Answers one request with `head` + `body`; the task returns what it was sent.
    async fn server(head: &'static str, body: &'static [u8]) -> (SpeechApi, tokio::task::JoinHandle<Vec<u8>>) {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut api = SpeechApi::new(&format!("http://{}/v1/", l.local_addr().unwrap())).unwrap();
        api.client = Client::builder().no_proxy().build().unwrap();
        api.api_key = Some("k".into());
        let task = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let (mut got, mut buf) = (Vec::new(), [0u8; 4096]);
            loop {
                let n = s.read(&mut buf).await.unwrap();
                got.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&got).to_lowercase();
                let Some(end) = got.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                let len: usize = text.lines().find_map(|l| l.strip_prefix("content-length: ")?.parse().ok()).unwrap();
                if got.len() >= end + 4 + len {
                    break;
                }
            }
            s.write_all(format!("HTTP/1.1 {head}\r\ncontent-length: {}\r\n\r\n", body.len()).as_bytes()).await.unwrap();
            s.write_all(body).await.unwrap();
            got
        });
        (api, task)
    }

    #[tokio::test]
    async fn transcribe_sends_an_openai_form() {
        let (api, seen) = server("200 OK\r\ncontent-type: application/json", r#"{"text":" おはよう "}"#.as_bytes()).await;
        assert_eq!(api.transcribe("m/stt", "ja", &[7; 160], 16_000).await.unwrap(), "おはよう");
        let seen = seen.await.unwrap();
        let text = String::from_utf8_lossy(&seen);
        assert!(text.starts_with("POST /v1/audio/transcriptions "), "{text}");
        for part in ["name=\"model\"\r\n\r\nm/stt", "name=\"language\"\r\n\r\nja", "filename=\"speech.wav\"", "RIFF"] {
            assert!(text.contains(part), "{part} missing in {text}");
        }
        assert!(text.to_lowercase().contains("authorization: bearer k"));
    }

    #[tokio::test]
    async fn speak_reads_the_rate_from_the_header() {
        let (api, seen) = server("200 OK\r\ncontent-type: audio/pcm;rate=22050;channels=1", &[1, 0, 0xfe, 0xff]).await;
        let mut s = api.speak("m/tts", "v", "はい").await.unwrap();
        s.odd.extend([5, 0, 1]); // as if the chunk before had ended in the middle of a sample
        assert_eq!((s.next().await.unwrap(), s.rate), (Some(vec![5, 257, -512]), 22_050));
        assert_eq!(s.odd, [0xff]);
        assert!(s.next().await.unwrap().is_none());
        assert!(String::from_utf8_lossy(&seen.await.unwrap()).contains(r#""response_format":"pcm""#));
        assert_eq!(pcm_rate("audio/pcm"), 24_000);
    }

    #[tokio::test]
    async fn an_error_carries_the_servers_words() {
        let (api, _seen) = server("402 Payment Required", b"no credits").await;
        let e = api.transcribe("m", "ja", &[0; 16], 16_000).await.unwrap_err().to_string();
        assert!(e.contains("402") && e.contains("no credits"), "{e}");
    }

    #[test]
    fn wav_has_a_44_byte_header() {
        let w = wav(&[1, -2], 16_000);
        assert_eq!((w.len(), &w[..4], &w[36..40]), (48, &b"RIFF"[..], &b"data"[..]));
        assert_eq!(w[24..28], 16_000u32.to_le_bytes());
        assert_eq!(w[44..], [1, 0, 0xfe, 0xff]);
    }
}
