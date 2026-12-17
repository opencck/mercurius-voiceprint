//! A live stream of voices: sound in, stretches of voices out as they become known, and a name for a voice once it
//! has said enough to be matched against the known prints. The name, once given, stays with the voice to the end of
//! the stream; it is tried again on twice as much speech while it is missing.
// spec: services/voiceprint/BRIEF.md#как-устроено
// spec: brief/client-app.md#живой-разговор

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::engine::{Embedder, EngineError, Segment};
use crate::service::Held;
use crate::voices::{self, Known};

const RATE: f32 = crate::audio::RATE as f32;
/// The sound kept to cut the speech of voices from: stretches come back within a few seconds.
const HISTORY_SECONDS: usize = 30;
/// The longest speech of one voice kept for its print.
const PRINT_SECONDS: usize = 30;

pub struct Stream {
    held: Held,
    embedder: Arc<dyn Embedder>,
    known: Vec<Known>,
    threshold: f32,
    /// seconds of speech of a voice before its first try
    least: f32,
    history: VecDeque<f32>,
    /// the index of the first sample of the history in the stream
    history_start: usize,
    heard: usize,
    speech: HashMap<usize, Vec<f32>>,
    next_try: HashMap<usize, f32>,
    named: HashMap<usize, (String, f32)>,
    used: HashSet<String>,
}

impl Stream {
    pub fn new(
        mut held: Held,
        embedder: Arc<dyn Embedder>,
        threshold: f32,
        least: f32,
    ) -> Result<Stream, EngineError> {
        held.diarizer().open()?;
        Ok(Stream {
            held,
            embedder,
            known: Vec::new(),
            threshold,
            least,
            history: VecDeque::new(),
            history_start: 0,
            heard: 0,
            speech: HashMap::new(),
            next_try: HashMap::new(),
            named: HashMap::new(),
            used: HashSet::new(),
        })
    }

    pub fn know(&mut self, known: Vec<Known>) {
        self.known = known;
    }

    /// Seconds of sound heard.
    pub fn seconds(&self) -> f32 {
        self.heard as f32 / RATE
    }

    /// More sound: the events it brings, in order.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<Value>, EngineError> {
        self.history.extend(samples.iter().copied());
        self.heard += samples.len();
        let keep = HISTORY_SECONDS * RATE as usize;
        if self.history.len() > keep {
            let drop = self.history.len() - keep;
            self.history.drain(..drop);
            self.history_start += drop;
        }
        let segments = self.held.diarizer().feed(samples)?;
        self.events(segments)
    }

    /// The end of the sound: the last stretches.
    pub fn finish(&mut self) -> Result<Vec<Value>, EngineError> {
        let segments = self.held.diarizer().flush()?;
        self.events(segments)
    }

    fn events(&mut self, segments: Vec<Segment>) -> Result<Vec<Value>, EngineError> {
        let mut out = Vec::new();
        let mut fresh = Vec::new();
        for s in &segments {
            self.collect(s, &segments);
            if !self.named.contains_key(&s.speaker) {
                fresh.push(s.speaker);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        for speaker in fresh {
            if let Some((id, score)) = self.try_name(speaker)? {
                out.push(json!({"type": "speaker", "speaker": speaker, "id": id, "score": score}));
            }
        }
        for s in segments {
            let mut e = json!({"type": "segment", "start": round(s.start), "end": round(s.end), "speaker": s.speaker});
            if let Some((id, score)) = self.named.get(&s.speaker) {
                e["id"] = json!(id);
                e["score"] = json!(score);
            }
            out.push(e);
        }
        Ok(out)
    }

    /// Keeps the part of `s` no other stretch of the same batch covers, while it is still in the history.
    fn collect(&mut self, s: &Segment, batch: &[Segment]) {
        if self.known.is_empty() || self.named.contains_key(&s.speaker) {
            return;
        }
        let own = voices::speech_of_range(|from, to| self.slice(from, to), s, batch);
        let buffer = self.speech.entry(s.speaker).or_default();
        let room = (PRINT_SECONDS * RATE as usize).saturating_sub(buffer.len());
        buffer.extend(own.into_iter().take(room));
    }

    fn slice(&self, from: usize, to: usize) -> Vec<f32> {
        let from = from.max(self.history_start);
        let to = to.min(self.history_start + self.history.len());
        if to <= from {
            return Vec::new();
        }
        self.history
            .range(from - self.history_start..to - self.history_start)
            .copied()
            .collect()
    }

    fn try_name(&mut self, speaker: usize) -> Result<Option<(String, f32)>, EngineError> {
        if self.known.is_empty() {
            return Ok(None);
        }
        let speech = match self.speech.get(&speaker) {
            Some(s) => s,
            None => return Ok(None),
        };
        let seconds = speech.len() as f32 / RATE;
        let due = *self.next_try.get(&speaker).unwrap_or(&self.least);
        if seconds < due {
            return Ok(None);
        }
        self.next_try.insert(speaker, due * 2.0);
        let print = self.embedder.embed(speech)?;
        let free: Vec<Known> = self
            .known
            .iter()
            .filter(|k| !self.used.contains(&k.id))
            .cloned()
            .collect();
        let named = voices::assign(&[(speaker, print)], &free, self.threshold);
        Ok(named.get(&speaker).map(|(id, score)| {
            let score = (score * 1000.0).round() / 1000.0;
            self.used.insert(id.clone());
            self.named.insert(speaker, (id.clone(), score));
            self.speech.remove(&speaker);
            (id.clone(), score)
        }))
    }
}

fn round(x: f32) -> f32 {
    (x * 100.0).round() / 100.0
}
