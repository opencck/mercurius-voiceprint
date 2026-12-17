//! The real models: Nemotron-3 Diarization through parakeet-rs (`Sortformer`, one per place of the pool — it carries
//! the state of its stream) and the CAM++ voiceprint model on the same ONNX Runtime. Files are downloaded on the first
//! start and checked by size and SHA-256.
// spec: services/voiceprint/BRIEF.md#как-устроено
// ref: services/parakeet/references/parakeet-rs/src/sortformer.rs@ddf25e4:L331-L345 (Sortformer::with_config),
// L617 (diarize), L708 (feed), L774 (flush), L186-L209 (StreamingProfile) — a file with the offline profile, a stream
// with the chosen latency; segments in samples at 16 kHz
// ref: services/parakeet/src/model.rs (fetch) — the same download and checks

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use parakeet_rs::ExecutionConfig;
use parakeet_rs::ort::session::Session;
use parakeet_rs::ort::value::Tensor;
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer, SpeakerSegment, StreamingProfile};
use sha2::{Digest, Sha256};

use crate::config::{DIARIZATION, DIMENSION, EMBEDDING, Latency, ModelFile, Settings};
use crate::engine::{Diarizer, Embedder, EngineError, Segment, TIMED_OUT};
use crate::fbank::{BINS, Fbank};
use crate::service::Models;

fn failed(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

/// Downloads what is missing and loads the models. The error is for the log; health shows only its class.
pub fn load(settings: &Settings) -> Result<Models, String> {
    let dir = PathBuf::from(&settings.models_dir);
    let diarization = fetch(&DIARIZATION, &dir)?;
    let embedding = fetch(&EMBEDDING, &dir)?;
    let env = parakeet_rs::ort::init()
        .build()
        .map_err(|e| format!("onnxruntime: {e}"))?;
    let config = ExecutionConfig::new()
        .with_intra_threads(settings.threads)
        .with_environment(env);
    let stream_profile = match settings.latency {
        Latency::Low => StreamingProfile::low_latency(),
        Latency::VeryLow => StreamingProfile::very_low_latency(),
        Latency::UltraLow => StreamingProfile::ultra_low_latency(),
    };
    let mut diarizers: Vec<Box<dyn Diarizer>> = Vec::new();
    for _ in 0..settings.instances {
        let model = Sortformer::with_config(
            &diarization,
            Some(config.clone()),
            DiarizationConfig::default(),
        )
        .map_err(|e| format!("load: {e}"))?;
        diarizers.push(Box::new(Nemotron {
            model,
            stream_profile,
        }));
    }
    let session = config
        .build_session(&embedding)
        .map_err(|e| format!("load: {e}"))?;
    Ok(Models {
        diarizers,
        embedder: Arc::new(CamPlus {
            session: Mutex::new(session),
            fbank: Fbank::new(),
        }),
    })
}

fn fetch(file: &ModelFile, dir: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(dir).map_err(|e| format!("models dir: {e}"))?;
    let path = dir.join(file.name);
    // a file kept from an earlier start is checked again: a changed volume is not trusted
    if fs::metadata(&path)
        .map(|m| m.len() == file.size)
        .unwrap_or(false)
    {
        if sha256_of(&path)? == file.sha256 {
            return Ok(path);
        }
        tracing::warn!(file = %file.name, "a kept model file differs from the pinned one, downloading again");
    }
    let name = file.name;
    tracing::info!(file = %name, bytes = file.size, "downloading a model");
    let part = dir.join(format!("{name}.part"));
    let response = ureq::get(file.url)
        .call()
        .map_err(|e| format!("download {name}: {e}"))?;
    let mut reader = response.into_reader();
    let mut out = fs::File::create(&part).map_err(|e| format!("write {name}: {e}"))?;
    let mut hasher = Sha256::new();
    let (mut buf, mut total) = (vec![0u8; 1 << 20], 0u64);
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("download {name}: {e}"))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > file.size {
            let _ = fs::remove_file(&part);
            return Err(format!("{name}: larger than pinned"));
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])
            .map_err(|e| format!("write {name}: {e}"))?;
    }
    out.sync_all().map_err(|e| format!("write {name}: {e}"))?;
    if total != file.size || format!("{:x}", hasher.finalize()) != file.sha256 {
        let _ = fs::remove_file(&part);
        return Err(format!(
            "{name}: size or checksum differs from the pinned one"
        ));
    }
    fs::rename(&part, &path).map_err(|e| format!("write {name}: {e}"))?;
    Ok(path)
}

fn sha256_of(path: &Path) -> Result<String, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("read model: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read model: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// A file is fed to the model a minute at a time: the deadline is checked between the pieces, and the model's own
/// state (its cache of voices) keeps the numbers of voices across them.
const PIECE_SAMPLES: usize = 60 * 16_000;

/// Stretches of one voice that touch, split by the model's windows, joined again.
fn join(mut found: Vec<Segment>) -> Vec<Segment> {
    found.sort_by(|a, b| {
        (a.speaker, a.start)
            .partial_cmp(&(b.speaker, b.start))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut out: Vec<Segment> = Vec::new();
    for s in found {
        match out.last_mut() {
            Some(last) if last.speaker == s.speaker && s.start - last.end <= 0.02 => {
                last.end = last.end.max(s.end);
            }
            _ => out.push(s),
        }
    }
    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    out
}

struct Nemotron {
    model: Sortformer,
    stream_profile: StreamingProfile,
}

fn segments(found: Vec<SpeakerSegment>) -> Vec<Segment> {
    found
        .into_iter()
        .filter(|s| s.end > s.start)
        .map(|s| Segment {
            start: s.start as f32 / 16_000.0,
            end: s.end as f32 / 16_000.0,
            speaker: s.speaker_id,
        })
        .collect()
}

impl Diarizer for Nemotron {
    fn diarize(
        &mut self,
        samples: &[f32],
        deadline: std::time::Instant,
    ) -> Result<Vec<Segment>, EngineError> {
        // a new profile resets the state of whatever this model did before
        self.model
            .set_profile(StreamingProfile::offline())
            .map_err(failed)?;
        let mut found = Vec::new();
        for piece in samples.chunks(PIECE_SAMPLES) {
            if std::time::Instant::now() > deadline {
                return Err(EngineError(TIMED_OUT.into()));
            }
            found.extend(self.model.feed(piece).map_err(failed)?);
        }
        found.extend(self.model.flush().map_err(failed)?);
        Ok(join(segments(found)))
    }

    fn open(&mut self) -> Result<(), EngineError> {
        // a new profile resets the state of the previous stream
        self.model.set_profile(self.stream_profile).map_err(failed)
    }

    fn feed(&mut self, samples: &[f32]) -> Result<Vec<Segment>, EngineError> {
        self.model.feed(samples).map(segments).map_err(failed)
    }

    fn flush(&mut self) -> Result<Vec<Segment>, EngineError> {
        self.model.flush().map(segments).map_err(failed)
    }
}

struct CamPlus {
    session: Mutex<Session>,
    fbank: Fbank,
}

impl Embedder for CamPlus {
    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, EngineError> {
        let rows = self.fbank.features(samples);
        if rows.is_empty() {
            return Err(EngineError("no sound".into()));
        }
        let frames = rows.len();
        let data: Vec<f32> = rows.into_iter().flatten().collect();
        let input = Tensor::from_array(([1usize, frames, BINS], data)).map_err(failed)?;
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let outputs = session
            .run(parakeet_rs::ort::inputs!("x" => input))
            .map_err(failed)?;
        let (_, v) = outputs["embedding"]
            .try_extract_tensor::<f32>()
            .map_err(failed)?;
        if v.len() != DIMENSION {
            return Err(EngineError(format!("a print of {} numbers", v.len())));
        }
        Ok(crate::voices::unit(v.to_vec()))
    }
}
