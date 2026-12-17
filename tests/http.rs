//! The routes and the stream on stand-in models: token, codes, labelled stretches, the reasons a sample is refused,
//! the stream's events and closes.

use std::collections::HashMap;
use std::sync::Arc;

use futures_util::{SinkExt, StreamExt};
use mercurius_voiceprint::config::{DIMENSION, Settings};
use mercurius_voiceprint::engine::{Diarizer, StandInDiarizer, StandInEmbedder};
use mercurius_voiceprint::http::{self, close};
use mercurius_voiceprint::service::{Models, Service};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

const TOKEN: &str = "0123456789abcdef";

async fn serve(pairs: &[(&str, &str)], ready: bool) -> String {
    let mut env: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    env.insert("VOICEPRINT_TOKEN".into(), TOKEN.into());
    let service = Service::new(Settings::from_env(&env).unwrap());
    if ready {
        service.ready(Models {
            diarizers: vec![Box::new(StandInDiarizer::default()) as Box<dyn Diarizer>],
            embedder: Arc::new(StandInEmbedder),
        });
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = http::router(service);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("127.0.0.1:{}", addr.port())
}

fn print(up: f32, down: f32) -> Vec<f32> {
    let mut v = vec![0.0; DIMENSION];
    v[0] = up;
    v[1] = down;
    v
}

/// Voice 0 for `a` seconds, a second of silence, voice 1 for `b` seconds.
fn two_voices(a: usize, b: usize) -> Vec<u8> {
    let mut v = Vec::new();
    let pcm: Vec<i16> = std::iter::repeat_n(3000i16, 16_000 * a)
        .chain(std::iter::repeat_n(0, 16_000))
        .chain(std::iter::repeat_n(-3000, 16_000 * b))
        .collect();
    let data = (pcm.len() * 2) as u32;
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&16_000u32.to_le_bytes());
    v.extend_from_slice(&32_000u32.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data.to_le_bytes());
    pcm.iter()
        .for_each(|s| v.extend_from_slice(&s.to_le_bytes()));
    v
}

/// A multipart POST by hand: status and body.
async fn post(
    addr: &str,
    path: &str,
    token: &str,
    file: &[u8],
    speakers: Option<&str>,
) -> (u16, Value) {
    let mut body = Vec::new();
    body.extend_from_slice(
        b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n",
    );
    body.extend_from_slice(file);
    if let Some(s) = speakers {
        body.extend_from_slice(
            b"\r\n--b\r\nContent-Disposition: form-data; name=\"speakers\"\r\n\r\n",
        );
        body.extend_from_slice(s.as_bytes());
    }
    body.extend_from_slice(b"\r\n--b--\r\n");
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {token}\r\nContent-Type: multipart/form-data; boundary=b\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(head.as_bytes()).await.unwrap();
    let _ = s.write_all(&body).await;
    let mut out = Vec::new();
    let _ = s.read_to_end(&mut out).await;
    let text = String::from_utf8_lossy(&out);
    let status = text[9..12].parse().unwrap();
    let json = text
        .split("\r\n\r\n")
        .nth(1)
        .and_then(|b| serde_json::from_str(b).ok())
        .unwrap_or(Value::Null);
    (status, json)
}

#[tokio::test(flavor = "multi_thread")]
async fn diarize_names_known_voices() {
    let addr = serve(&[], true).await;
    let known = json!([{"id": "member:2", "vector": print(0.0, 1.0)}]).to_string();
    let (status, body) = post(&addr, "/v1/diarize", TOKEN, &two_voices(2, 3), Some(&known)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["speakers"], 2);
    assert_eq!(body["duration"], 6.0);
    assert_eq!(
        body["segments"][0],
        json!({"start": 0.0, "end": 2.0, "speaker": 0})
    );
    assert_eq!(body["segments"][1]["id"], "member:2");
    assert_eq!(body["segments"][1]["score"], 1.0);
}

#[tokio::test(flavor = "multi_thread")]
async fn refusals() {
    let addr = serve(&[], false).await;
    assert_eq!(
        post(&addr, "/v1/diarize", "wrong-token-wrong", b"x", None)
            .await
            .0,
        401
    );
    let (status, body) = post(&addr, "/v1/diarize", TOKEN, &two_voices(1, 1), None).await;
    assert_eq!(
        (status, body["error"]["code"].as_str()),
        (503, Some("not_ready"))
    );

    let addr = serve(&[], true).await;
    let (status, body) = post(&addr, "/v1/diarize", TOKEN, &two_voices(1, 1), Some("[1]")).await;
    assert_eq!(status, 400, "{body}");
    let (status, body) = post(&addr, "/v1/embed", TOKEN, b"not a sound", None).await;
    assert_eq!(
        (status, body["error"]["code"].as_str()),
        (422, Some("unreadable_audio"))
    );
    let (status, body) = post(&addr, "/v1/embed", TOKEN, &two_voices(5, 5), None).await;
    assert_eq!(
        (status, body["error"]["code"].as_str()),
        (422, Some("several_voices"))
    );
    let (status, body) = post(&addr, "/v1/embed", TOKEN, &two_voices(2, 0), None).await;
    assert_eq!(
        (status, body["error"]["code"].as_str()),
        (422, Some("too_short"))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn embed_gives_a_unit_print() {
    let addr = serve(&[], true).await;
    let (status, body) = post(&addr, "/v1/embed", TOKEN, &two_voices(0, 6), None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["dimension"], DIMENSION);
    assert_eq!(body["speech"], 6.0);
    assert_eq!(body["vector"][1], 1.0);
}

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn connect(addr: &str, token: &str) -> Result<Ws, u16> {
    let mut req = format!("ws://{addr}/v1/stream")
        .into_client_request()
        .unwrap();
    req.headers_mut()
        .insert("Authorization", format!("Bearer {token}").parse().unwrap());
    match tokio_tungstenite::connect_async(req).await {
        Ok((ws, _)) => Ok(ws),
        Err(tokio_tungstenite::tungstenite::Error::Http(r)) => Err(r.status().as_u16()),
        Err(e) => panic!("{e}"),
    }
}

/// Reads the text events until the close frame; the events and the close code.
async fn drain(ws: &mut Ws) -> (Vec<Value>, Option<u16>) {
    let (mut events, mut code) = (Vec::new(), None);
    while let Some(Ok(m)) = ws.next().await {
        match m {
            Message::Text(t) => events.push(serde_json::from_str(t.as_str()).unwrap()),
            Message::Close(Some(f)) => code = Some(u16::from(f.code)),
            _ => {}
        }
    }
    (events, code)
}

fn pcm(value: i16, seconds: usize) -> Vec<u8> {
    std::iter::repeat_n(value, 16_000 * seconds)
        .flat_map(|s| s.to_le_bytes())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn stream_segments_and_a_name() {
    let addr = serve(&[], true).await;
    let mut ws = connect(&addr, TOKEN).await.unwrap();
    let start = json!({"type": "start", "speakers": [{"id": "anna", "vector": print(1.0, 0.0)}]});
    ws.send(Message::text(start.to_string())).await.unwrap();
    for _ in 0..5 {
        ws.send(Message::binary(pcm(3000, 1))).await.unwrap();
    }
    ws.send(Message::text(r#"{"type":"end"}"#)).await.unwrap();
    let (events, code) = drain(&mut ws).await;
    assert_eq!(code, Some(close::END));
    let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        [
            "segment", "segment", "segment", "speaker", "segment", "segment", "final"
        ]
    );
    assert_eq!(
        events[0],
        json!({"type": "segment", "start": 0.0, "end": 1.0, "speaker": 0})
    );
    assert_eq!(
        events[3],
        json!({"type": "speaker", "speaker": 0, "id": "anna", "score": 1.0})
    );
    assert_eq!(events[4]["id"], "anna");
    assert_eq!(events[6]["duration"], 5.0);
}

#[tokio::test(flavor = "multi_thread")]
async fn stream_refusals_and_limits() {
    let addr = serve(&[("VOICEPRINT_STREAM_SECONDS", "10")], true).await;
    assert_eq!(connect(&addr, "wrong-token-wrong").await.err(), Some(401));
    let mut first = connect(&addr, TOKEN).await.unwrap();
    assert_eq!(connect(&addr, TOKEN).await.err(), Some(503));
    for _ in 0..3 {
        first.send(Message::binary(pcm(3000, 4))).await.unwrap();
    }
    assert_eq!(drain(&mut first).await.1, Some(close::TOO_LONG));
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let mut ws = connect(&addr, TOKEN).await.unwrap();
    ws.send(Message::binary(vec![0u8; http::MAX_CHUNK_BYTES + 2]))
        .await
        .unwrap();
    assert_eq!(drain(&mut ws).await.1, Some(close::BROKEN));
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let mut ws = connect(&addr, TOKEN).await.unwrap();
    ws.send(Message::text(
        r#"{"type":"start","speakers":[{"id":"a b","vector":[]}]}"#,
    ))
    .await
    .unwrap();
    let (events, code) = drain(&mut ws).await;
    assert_eq!(code, Some(close::BROKEN));
    assert_eq!(events[0]["type"], "error");
}
