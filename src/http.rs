//! The routes: health, the models, who speaks when in a file, the voiceprint of a sample, and a live stream of voices
//! over a WebSocket. The token is checked before any body is read and before the handshake; prints and known voices
//! never reach the log.
// spec: services/voiceprint/BRIEF.md#как-устроено
// ref: services/parakeet/src/http.rs — the same token check, error shape, refusals and close codes

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::ws::{CloseFrame, Message, Utf8Bytes, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Multipart, State as AxumState};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;

use crate::audio;
use crate::config::{DIMENSION, MAX_VOICES};
use crate::service::{Held, Refusal, Service, State};
use crate::stream::Stream;
use crate::voices::{self, Known};

pub const MODULE: &str = "voiceprint";
/// The longest sound in one binary message of the stream: four seconds of 16 kHz 16-bit mono.
pub const MAX_CHUNK_BYTES: usize = 4 * 16_000 * 2;
/// The longest text message: the start of a stream with the known voices.
pub const MAX_TEXT_BYTES: usize = 2 * 1024 * 1024;
/// The most text one known voice takes in a request: an id and 192 numbers.
const KNOWN_BYTES: usize = 4096;

pub fn router(service: Arc<Service>) -> Router {
    let limit = service.settings().max_bytes + MAX_TEXT_BYTES; // the form around the file
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route(
            "/v1/diarize",
            post(diarize).layer(DefaultBodyLimit::max(limit)),
        )
        .route("/v1/embed", post(embed).layer(DefaultBodyLimit::max(limit)))
        .route("/v1/stream", get(stream))
        .fallback(|| async { error(StatusCode::NOT_FOUND, "not found", "not_found") })
        .with_state(service)
}

fn error(status: StatusCode, message: &str, code: &str) -> Response {
    let kind = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        axum::Json(json!({"error": {"message": message, "type": kind, "code": code}})),
    )
        .into_response()
}

fn unavailable(message: &str, code: &str, retry: &'static str) -> Response {
    let mut r = error(StatusCode::SERVICE_UNAVAILABLE, message, code);
    r.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static(retry));
    r
}

fn refusal(r: Refusal, service: &Service) -> Response {
    match r {
        Refusal::NotReady => unavailable("the models are not loaded yet", "not_ready", "30"),
        Refusal::Busy => unavailable("busy, try again shortly", "busy", "5"),
        Refusal::Audio(e) => {
            tracing::info!(reason = %e, "unreadable audio");
            error(StatusCode::UNPROCESSABLE_ENTITY, &e.0, "unreadable_audio")
        }
        Refusal::Sample(s) => error(
            StatusCode::UNPROCESSABLE_ENTITY,
            &s.message(service.settings().sample_seconds),
            s.code(),
        ),
        Refusal::TimedOut(limit) => error(
            StatusCode::GATEWAY_TIMEOUT,
            &format!("the work took longer than {limit} seconds"),
            "timeout",
        ),
        Refusal::Failed(e) => {
            tracing::error!(error = %e, "the model failed");
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the model failed",
                "server_error",
            )
        }
    }
}

fn authorized(service: &Service, headers: &HeaderMap) -> bool {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|given| {
            given
                .as_bytes()
                .ct_eq(service.settings().token.as_bytes())
                .into()
        })
}

fn unauthorized() -> Response {
    error(
        StatusCode::UNAUTHORIZED,
        "a valid token is required",
        "invalid_api_key",
    )
}

/// The length the client declares: required, and within the limit, before the body is read.
fn length_checked(service: &Service, headers: &HeaderMap) -> Option<Response> {
    let Some(length) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok())
    else {
        return Some(error(
            StatusCode::LENGTH_REQUIRED,
            "Content-Length is required",
            "length_required",
        ));
    };
    (length > service.settings().max_bytes + MAX_TEXT_BYTES).then(|| {
        error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "the file is over the limit",
            "file_too_large",
        )
    })
}

async fn health(AxumState(service): AxumState<Arc<Service>>) -> Response {
    let state = service.state();
    let mut body = json!({"status": state.name(), "module": MODULE});
    match state {
        State::Ready => (StatusCode::OK, axum::Json(body)).into_response(),
        State::Failed(class) => {
            body["error"] = Value::String(class);
            (StatusCode::SERVICE_UNAVAILABLE, axum::Json(body)).into_response()
        }
        State::Loading => (StatusCode::SERVICE_UNAVAILABLE, axum::Json(body)).into_response(),
    }
}

async fn models(AxumState(service): AxumState<Arc<Service>>, headers: HeaderMap) -> Response {
    if !authorized(&service, &headers) {
        return unauthorized();
    }
    let ready = matches!(service.state(), State::Ready);
    axum::Json(json!({"object": "list", "data": [{
        "id": "nemotron-3-diarization",
        "object": "model",
        "owned_by": "mercurius-voiceprint",
        "kind": "voices",
        "traits": ["diarize", "stream", "embed"],
        "max_speakers": MAX_VOICES,
        "dimension": DIMENSION,
        "embedding": "campplus-zh-en-advanced",
        "ready": ready,
    }]}))
    .into_response()
}

struct Form {
    file: Vec<u8>,
    known: Vec<Known>,
}

/// The form: `file` (required) and, for `/v1/diarize`, `speakers` — the known voices as JSON.
async fn read_form(mut form: Multipart, service: &Service) -> Result<Form, Response> {
    let bad = |m: &str| error(StatusCode::BAD_REQUEST, m, "invalid_request");
    let (mut file, mut known) = (None, Vec::new());
    loop {
        let field = match form.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(_) => return Err(bad("a broken form")),
        };
        match field.name().unwrap_or("") {
            "file" => {
                let data = field.bytes().await.map_err(|_| bad("a broken form"))?;
                if data.len() > service.settings().max_bytes {
                    return Err(error(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "the file is over the limit",
                        "file_too_large",
                    ));
                }
                file = Some(data.to_vec());
            }
            "speakers" => {
                let text = field.text().await.map_err(|_| bad("a broken form"))?;
                if text.len() > service.settings().max_known * KNOWN_BYTES {
                    return Err(bad("the known voices are over the limit"));
                }
                if !text.trim().is_empty() {
                    known = voices::parse_known(&text, service.settings().max_known)
                        .map_err(|m| bad(&m))?;
                }
            }
            _ => {
                let _ = field.bytes().await;
            }
        }
    }
    let file = file.ok_or_else(|| bad("the form has no file"))?;
    Ok(Form { file, known })
}

async fn diarize(
    AxumState(service): AxumState<Arc<Service>>,
    headers: HeaderMap,
    form: Multipart,
) -> Response {
    if !authorized(&service, &headers) {
        return unauthorized();
    }
    if let Some(r) = length_checked(&service, &headers) {
        return r;
    }
    // the queue first: a request that would be refused does not get its body read
    let ticket = match service.ticket() {
        Ok(t) => t,
        Err(r) => return refusal(r, &service),
    };
    let form = match read_form(form, &service).await {
        Ok(f) => f,
        Err(r) => return r,
    };
    let started = Instant::now();
    let known = form.known.len();
    match service.diarize(ticket, form.file, form.known).await {
        Ok((segments, seconds)) => {
            let speakers = segments.iter().map(|s| s.speaker + 1).max().unwrap_or(0);
            let named = segments
                .iter()
                .filter(|s| s.id.is_some())
                .map(|s| s.speaker)
                .collect::<std::collections::HashSet<_>>()
                .len();
            tracing::info!(
                seconds = format!("{seconds:.1}"),
                ms = started.elapsed().as_millis() as u64,
                speakers,
                known,
                named,
                "file diarized"
            );
            axum::Json(json!({"duration": seconds, "speakers": speakers, "segments": segments}))
                .into_response()
        }
        Err(r) => refusal(r, &service),
    }
}

async fn embed(
    AxumState(service): AxumState<Arc<Service>>,
    headers: HeaderMap,
    form: Multipart,
) -> Response {
    if !authorized(&service, &headers) {
        return unauthorized();
    }
    if let Some(r) = length_checked(&service, &headers) {
        return r;
    }
    let ticket = match service.ticket() {
        Ok(t) => t,
        Err(r) => return refusal(r, &service),
    };
    let form = match read_form(form, &service).await {
        Ok(f) => f,
        Err(r) => return r,
    };
    match service.embed(ticket, form.file).await {
        Ok((vector, seconds)) => {
            tracing::info!(seconds = format!("{seconds:.1}"), "voiceprint taken");
            axum::Json(json!({"vector": vector, "dimension": vector.len(), "speech": seconds}))
                .into_response()
        }
        Err(r) => refusal(r, &service),
    }
}

async fn stream(
    AxumState(service): AxumState<Arc<Service>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if !authorized(&service, &headers) {
        return unauthorized();
    }
    // the diarizer is taken before the handshake and given back whatever ends the stream
    let held = match service.place() {
        Ok(h) => h,
        Err(r) => return refusal(r, &service),
    };
    ws.max_message_size(MAX_TEXT_BYTES)
        .max_frame_size(MAX_TEXT_BYTES)
        .on_upgrade(move |socket| voices_of(socket, service, held))
}

/// The longest a stream may stay open: its sound limit, half again for pauses, and half a minute.
pub fn wall(stream_seconds: u64) -> Duration {
    Duration::from_secs(stream_seconds + stream_seconds / 2 + 30)
}

/// Close codes of the stream.
pub mod close {
    pub const END: u16 = 1000;
    pub const IDLE: u16 = 1001;
    pub const BROKEN: u16 = 1002;
    pub const TOO_LONG: u16 = 1009;
    pub const FAILED: u16 = 1011;
}

async fn send(socket: &mut WebSocket, value: &Value) -> bool {
    socket
        .send(Message::Text(Utf8Bytes::from(value.to_string())))
        .await
        .is_ok()
}

async fn finish(mut socket: WebSocket, code: u16, message: Option<&str>) {
    if let Some(m) = message {
        let _ = send(&mut socket, &json!({"type": "error", "message": m})).await;
    }
    let _ = socket
        .send(Message::Close(Some(CloseFrame {
            code,
            reason: Utf8Bytes::from(""),
        })))
        .await;
}

/// Runs a step of the stream on a blocking thread and gives the stream back.
async fn step(
    mut stream: Box<Stream>,
    samples: Option<Vec<f32>>,
) -> Option<(Box<Stream>, Result<Vec<Value>, String>)> {
    tokio::task::spawn_blocking(move || {
        let r = match samples {
            Some(s) => stream.push(&s),
            None => stream.finish(),
        };
        (stream, r.map_err(|e| e.0))
    })
    .await
    .ok()
}

async fn voices_of(mut socket: WebSocket, service: Arc<Service>, held: Held) {
    let settings = service.settings().clone();
    let idle = Duration::from_secs(settings.idle);
    let limit = settings.stream_seconds as f32;
    let started = Instant::now();
    // the diarizer is held at most this long, whatever the client sends; pings do not count as speech
    let until = started + wall(settings.stream_seconds);
    let mut spoke = started;
    let embedder = match service.stream_embedder() {
        Ok(e) => e,
        Err(_) => return finish(socket, close::FAILED, Some("the models are not ready")).await,
    };
    let mut stream = match Stream::new(held, embedder, settings.threshold, settings.sample_seconds)
    {
        Ok(s) => Box::new(s),
        Err(e) => {
            tracing::error!(error = %e, "the stream did not open");
            return finish(socket, close::FAILED, Some("the model failed")).await;
        }
    };
    let (mut began, mut events_sent) = (false, 0usize);
    loop {
        let now = Instant::now();
        if now >= until {
            return finish(socket, close::TOO_LONG, Some("the stream is open too long")).await;
        }
        let wait = (spoke + idle)
            .saturating_duration_since(now)
            .min(until - now);
        let message = match tokio::time::timeout(wait, socket.recv()).await {
            Err(_) if Instant::now() >= until => {
                return finish(socket, close::TOO_LONG, Some("the stream is open too long")).await;
            }
            Err(_) => return finish(socket, close::IDLE, Some("the client is silent")).await,
            Ok(None) | Ok(Some(Err(_))) => return,
            Ok(Some(Ok(m))) => m,
        };
        if matches!(message, Message::Text(_) | Message::Binary(_)) {
            spoke = Instant::now();
        }
        let samples = match message {
            Message::Text(text) => {
                let Ok(v) = serde_json::from_str::<Value>(text.as_str()) else {
                    return finish(socket, close::BROKEN, Some("a message is not JSON")).await;
                };
                match v.get("type").and_then(Value::as_str) {
                    Some("start") if !began => {
                        began = true;
                        if let Some(list) = v.get("speakers").filter(|l| !l.is_null()) {
                            match voices::parse_known_value(list.clone(), settings.max_known) {
                                Ok(known) => stream.know(known),
                                Err(m) => return finish(socket, close::BROKEN, Some(&m)).await,
                            }
                        }
                        continue;
                    }
                    Some("end") => None,
                    _ => return finish(socket, close::BROKEN, Some("an unknown message")).await,
                }
            }
            Message::Binary(bytes) => {
                began = true;
                if bytes.len() < 2 {
                    return finish(socket, close::BROKEN, Some("a message holds no sound")).await;
                }
                if bytes.len() > MAX_CHUNK_BYTES {
                    return finish(
                        socket,
                        close::BROKEN,
                        Some("a message holds more than four seconds"),
                    )
                    .await;
                }
                let samples = audio::pcm16(&bytes);
                if stream.seconds() + samples.len() as f32 / audio::RATE as f32 > limit {
                    return finish(
                        socket,
                        close::TOO_LONG,
                        Some("the stream is over the limit"),
                    )
                    .await;
                }
                Some(samples)
            }
            Message::Close(_) => return,
            Message::Ping(_) | Message::Pong(_) => continue,
        };
        let end = samples.is_none();
        let Some((s, r)) = step(stream, samples).await else {
            return finish(socket, close::FAILED, Some("the model failed")).await;
        };
        stream = s;
        let events = match r {
            Ok(e) => e,
            Err(e) => {
                tracing::error!(error = %e, "the stream failed");
                return finish(socket, close::FAILED, Some("the model failed")).await;
            }
        };
        for e in &events {
            if !send(&mut socket, e).await {
                return;
            }
        }
        events_sent += events.len();
        if end {
            tracing::info!(
                seconds = format!("{:.1}", stream.seconds()),
                ms = started.elapsed().as_millis() as u64,
                events = events_sent,
                "stream ended"
            );
            let _ = send(
                &mut socket,
                &json!({"type": "final", "duration": stream.seconds()}),
            )
            .await;
            return finish(socket, close::END, None).await;
        }
    }
}
