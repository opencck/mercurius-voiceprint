//! The models' state and the limits: loading in the background, a pool of diarization models (each file or stream
//! holds one while it works), a bounded queue of files, the time limit of a file. The routes ask it and never touch
//! the models directly.
// spec: services/voiceprint/BRIEF.md#безопасность-и-пределы
// ref: services/parakeet/src/recognizer.rs — the same states and limits; a pool instead of one shared model, because
// a Sortformer carries the state of its stream

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::audio::{self, AudioError};
use crate::config::Settings;
use crate::engine::{Diarizer, Embedder, EngineError, Segment, TIMED_OUT};
use crate::voices::{self, Known, SampleRefusal};

/// The loaded models: diarizers for the pool and the shared embedder.
pub struct Models {
    pub diarizers: Vec<Box<dyn Diarizer>>,
    pub embedder: Arc<dyn Embedder>,
}

#[derive(Clone)]
pub enum State {
    Loading,
    Ready,
    /// the class of the error, not its text (the text may carry a path)
    Failed(String),
}

impl State {
    pub fn name(&self) -> &'static str {
        match self {
            State::Loading => "loading",
            State::Ready => "ok",
            State::Failed(_) => "failed",
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum Refusal {
    NotReady,
    Busy,
    Audio(AudioError),
    Sample(SampleRefusal),
    TimedOut(u64),
    Failed(String),
}

/// A labelled stretch of a voice: its number and, when it matched a known voice, the id and the similarity.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Labelled {
    pub start: f32,
    pub end: f32,
    pub speaker: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}

/// The longest speech of one voice a print is taken from.
const PRINT_SECONDS: f32 = 30.0;

pub struct Service {
    settings: Settings,
    state: RwLock<State>,
    pool: Mutex<Vec<Box<dyn Diarizer>>>,
    embedder: RwLock<Option<Arc<dyn Embedder>>>,
    /// a diarizer each: files and streams
    places: Arc<Semaphore>,
    /// files waiting for a place, beyond those running
    waiting: Arc<Semaphore>,
}

/// A diarizer taken from the pool; it goes back when the holder drops it, whatever ended the work.
pub struct Held {
    service: Arc<Service>,
    diarizer: Option<Box<dyn Diarizer>>,
    _place: OwnedSemaphorePermit,
}

impl Held {
    pub fn diarizer(&mut self) -> &mut dyn Diarizer {
        self.diarizer.as_deref_mut().expect("held until dropped")
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(d) = self.diarizer.take() {
            self.service
                .pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(d);
        }
    }
}

impl Service {
    pub fn new(settings: Settings) -> Arc<Service> {
        Arc::new(Service {
            places: Arc::new(Semaphore::new(0)),
            waiting: Arc::new(Semaphore::new(0)),
            state: RwLock::new(State::Loading),
            pool: Mutex::new(Vec::new()),
            embedder: RwLock::new(None),
            settings,
        })
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn state(&self) -> State {
        self.state.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn fail(&self, class: String) {
        *self.state.write().unwrap_or_else(|e| e.into_inner()) = State::Failed(class);
    }

    /// The models are loaded: the pool opens with one place per diarizer, the queue with room for the rest.
    pub fn ready(&self, models: Models) {
        let places = models.diarizers.len();
        *self.pool.lock().unwrap_or_else(|e| e.into_inner()) = models.diarizers;
        *self.embedder.write().unwrap_or_else(|e| e.into_inner()) = Some(models.embedder);
        self.places.add_permits(places);
        self.waiting.add_permits(places + self.settings.queue);
        *self.state.write().unwrap_or_else(|e| e.into_inner()) = State::Ready;
    }

    fn embedder(&self) -> Result<Arc<dyn Embedder>, Refusal> {
        match self.state() {
            State::Ready => self
                .embedder
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .ok_or(Refusal::NotReady),
            _ => Err(Refusal::NotReady),
        }
    }

    fn take(self: &Arc<Self>, place: OwnedSemaphorePermit) -> Result<Held, Refusal> {
        let diarizer = self
            .pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .ok_or(Refusal::Busy)?;
        Ok(Held {
            service: self.clone(),
            diarizer: Some(diarizer),
            _place: place,
        })
    }

    /// A diarizer for a stream, taken before the handshake: refused when the models are not ready or all are busy.
    pub fn place(self: &Arc<Self>) -> Result<Held, Refusal> {
        self.embedder()?;
        let place = self
            .places
            .clone()
            .try_acquire_owned()
            .map_err(|_| Refusal::Busy)?;
        self.take(place)
    }

    /// A place in the queue of files, taken before the file is read: refused at once when the queue is full.
    pub fn ticket(&self) -> Result<OwnedSemaphorePermit, Refusal> {
        self.embedder()?;
        self.waiting
            .clone()
            .try_acquire_owned()
            .map_err(|_| Refusal::Busy)
    }

    /// Runs `work` on a blocking thread with a diarizer once the file's turn comes; the file is decoded there.
    async fn with_file<T: Send + 'static>(
        self: &Arc<Self>,
        ticket: OwnedSemaphorePermit,
        data: Vec<u8>,
        work: impl FnOnce(&mut dyn Diarizer, &dyn Embedder, Vec<f32>, Instant) -> Result<T, Refusal>
        + Send
        + 'static,
    ) -> Result<T, Refusal> {
        let embedder = self.embedder()?;
        let place = self
            .places
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| Refusal::Busy)?;
        let mut held = self.take(place)?;
        let timeout = self.settings.timeout;
        // the models hear many times faster than speech; the bound keeps the decoded sound within memory
        let max_seconds = timeout.saturating_mul(4).min(4 * 3600);
        let deadline = Instant::now() + Duration::from_secs(timeout);
        tokio::task::spawn_blocking(move || {
            let _ticket = ticket;
            let samples = audio::decode(data, max_seconds, Some(deadline)).map_err(|e| {
                if e.0 == audio::TIMED_OUT {
                    Refusal::TimedOut(timeout)
                } else {
                    Refusal::Audio(e)
                }
            })?;
            work(held.diarizer(), embedder.as_ref(), samples, deadline)
        })
        .await
        .map_err(|_| Refusal::Failed("the working thread stopped".into()))?
    }

    /// Who speaks when in a whole file, voices named by the known prints when similar enough. Also the length of the
    /// sound in seconds.
    pub async fn diarize(
        self: &Arc<Self>,
        ticket: OwnedSemaphorePermit,
        data: Vec<u8>,
        known: Vec<Known>,
    ) -> Result<(Vec<Labelled>, f32), Refusal> {
        let threshold = self.settings.threshold;
        let timeout = self.settings.timeout;
        self.with_file(
            ticket,
            data,
            move |diarizer, embedder, samples, deadline| {
                let segments = diarizer
                    .diarize(&samples, deadline)
                    .map_err(|e| timed(e, timeout))?;
                if Instant::now() > deadline {
                    return Err(Refusal::TimedOut(timeout));
                }
                let names = if known.is_empty() {
                    HashMap::new()
                } else {
                    name_voices(embedder, &samples, &segments, &known, threshold)?
                };
                Ok((
                    label(&segments, &names),
                    samples.len() as f32 / audio::RATE as f32,
                ))
            },
        )
        .await
    }

    /// The voiceprint of a sample of one voice, with the seconds of its speech; refused with a reason when the
    /// sample has no speech, too little of it, or more than one voice.
    pub async fn embed(
        self: &Arc<Self>,
        ticket: OwnedSemaphorePermit,
        data: Vec<u8>,
    ) -> Result<(Vec<f32>, f32), Refusal> {
        let least = self.settings.sample_seconds;
        let timeout = self.settings.timeout;
        self.with_file(
            ticket,
            data,
            move |diarizer, embedder, samples, deadline| {
                let segments = diarizer
                    .diarize(&samples, deadline)
                    .map_err(|e| timed(e, timeout))?;
                if Instant::now() > deadline {
                    return Err(Refusal::TimedOut(timeout));
                }
                let voice = voices::sample_voice(&segments, least).map_err(Refusal::Sample)?;
                let speech = voices::speech_of(&samples, &segments, voice, PRINT_SECONDS);
                let seconds = speech.len() as f32 / audio::RATE as f32;
                if seconds < least {
                    return Err(Refusal::Sample(SampleRefusal::TooShort));
                }
                let v = embedder.embed(&speech).map_err(failed)?;
                Ok((v, seconds))
            },
        )
        .await
    }

    /// The embedder for a stream that names its voices as they speak.
    pub fn stream_embedder(&self) -> Result<Arc<dyn Embedder>, Refusal> {
        self.embedder()
    }
}

fn failed(e: EngineError) -> Refusal {
    Refusal::Failed(e.0)
}

fn timed(e: EngineError, timeout: u64) -> Refusal {
    if e.0 == TIMED_OUT {
        Refusal::TimedOut(timeout)
    } else {
        failed(e)
    }
}

/// Prints of every voice (from its own speech, if long enough) matched against the known ones.
pub fn name_voices(
    embedder: &dyn Embedder,
    samples: &[f32],
    segments: &[Segment],
    known: &[Known],
    threshold: f32,
) -> Result<HashMap<usize, (String, f32)>, Refusal> {
    let mut speakers: Vec<usize> = segments.iter().map(|s| s.speaker).collect();
    speakers.sort_unstable();
    speakers.dedup();
    let mut prints = Vec::new();
    for speaker in speakers {
        let speech = voices::speech_of(samples, segments, speaker, PRINT_SECONDS);
        // under a second of speech a print says little
        if speech.len() < audio::RATE as usize {
            continue;
        }
        prints.push((speaker, embedder.embed(&speech).map_err(failed)?));
    }
    Ok(voices::assign(&prints, known, threshold))
}

pub fn label(segments: &[Segment], names: &HashMap<usize, (String, f32)>) -> Vec<Labelled> {
    segments
        .iter()
        .map(|s| {
            let name = names.get(&s.speaker);
            Labelled {
                start: s.start,
                end: s.end,
                speaker: s.speaker,
                id: name.map(|n| n.0.clone()),
                score: name.map(|n| (n.1 * 1000.0).round() / 1000.0),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{StandInDiarizer, StandInEmbedder};

    fn settings(pairs: &[(&str, &str)]) -> Settings {
        let mut env: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        env.insert("VOICEPRINT_TOKEN".into(), "0123456789abcdef".into());
        Settings::from_env(&env).unwrap()
    }

    pub fn ready(pairs: &[(&str, &str)], diarizers: usize) -> Arc<Service> {
        let s = Service::new(settings(pairs));
        s.ready(Models {
            diarizers: (0..diarizers)
                .map(|_| Box::new(StandInDiarizer::default()) as Box<dyn Diarizer>)
                .collect(),
            embedder: Arc::new(StandInEmbedder),
        });
        s
    }

    /// Voice 0 for `a` seconds, silence for a second, voice 1 for `b` seconds.
    fn two_voices(a: usize, b: usize) -> Vec<u8> {
        let mut pcm = vec![3000i16; 16_000 * a];
        pcm.extend(vec![0i16; 16_000]);
        pcm.extend(vec![-3000i16; 16_000 * b]);
        crate::audio::tests_support::wav(&pcm, 16_000)
    }

    fn print(up: f32, down: f32) -> Vec<f32> {
        let mut v = vec![0.0; crate::config::DIMENSION];
        v[0] = up;
        v[1] = down;
        v
    }

    #[tokio::test]
    async fn not_ready_until_loaded() {
        let s = Service::new(settings(&[]));
        assert!(matches!(s.ticket(), Err(Refusal::NotReady)));
        assert!(matches!(s.place(), Err(Refusal::NotReady)));
    }

    #[tokio::test]
    async fn voices_are_found_and_named() {
        let s = ready(&[], 1);
        let known = vec![Known {
            id: "boris".into(),
            vector: print(0.0, 1.0),
        }];
        let (segments, seconds) = s
            .diarize(s.ticket().unwrap(), two_voices(2, 3), known)
            .await
            .unwrap();
        assert_eq!(seconds, 6.0);
        assert_eq!(segments.len(), 2);
        assert_eq!(
            (segments[0].start, segments[0].end, segments[0].speaker),
            (0.0, 2.0, 0)
        );
        assert_eq!(segments[0].id, None);
        assert_eq!(
            (segments[1].start, segments[1].end, segments[1].speaker),
            (3.0, 6.0, 1)
        );
        assert_eq!(segments[1].id.as_deref(), Some("boris"));
        assert_eq!(segments[1].score, Some(1.0));
    }

    #[tokio::test]
    async fn samples_give_prints_or_reasons() {
        let s = ready(&[], 1);
        let one = crate::audio::tests_support::wav(&vec![3000i16; 16_000 * 5], 16_000);
        let (v, seconds) = s.embed(s.ticket().unwrap(), one).await.unwrap();
        assert_eq!(seconds, 5.0);
        assert!((voices::cosine(&v, &print(1.0, 0.0)) - 1.0).abs() < 1e-6);
        assert_eq!(
            s.embed(s.ticket().unwrap(), two_voices(5, 5))
                .await
                .unwrap_err(),
            Refusal::Sample(SampleRefusal::SeveralVoices)
        );
        let short = crate::audio::tests_support::wav(&vec![3000i16; 16_000 * 2], 16_000);
        assert_eq!(
            s.embed(s.ticket().unwrap(), short).await.unwrap_err(),
            Refusal::Sample(SampleRefusal::TooShort)
        );
        let silent = crate::audio::tests_support::wav(&vec![0i16; 16_000 * 5], 16_000);
        assert_eq!(
            s.embed(s.ticket().unwrap(), silent).await.unwrap_err(),
            Refusal::Sample(SampleRefusal::NoSpeech)
        );
    }

    #[tokio::test]
    async fn the_pool_bounds_streams_and_takes_them_back() {
        let s = ready(&[], 1);
        let held = s.place().unwrap();
        assert!(matches!(s.place(), Err(Refusal::Busy)));
        drop(held);
        assert!(s.place().is_ok());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn files_wait_in_a_bounded_queue() {
        let s = ready(&[("VOICEPRINT_QUEUE", "0")], 1);
        let held = s.place().unwrap();
        // the only place is taken and the queue has no room beyond the one place: refused at once
        let s2 = s.clone();
        let waiting = tokio::spawn(async move {
            let ticket = s2.ticket().unwrap();
            s2.diarize(ticket, two_voices(1, 1), vec![]).await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(matches!(s.ticket(), Err(Refusal::Busy)));
        drop(held);
        assert!(waiting.await.unwrap().is_ok());
    }
}
