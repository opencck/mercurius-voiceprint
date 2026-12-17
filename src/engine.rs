//! The models behind two interfaces — a diarizer (who speaks when) and an embedder (a voiceprint of a sample) — real
//! ones with the `model` feature and stand-ins for the tests, so the routes, the stream and the limits are tested
//! without downloading anything.
// spec: services/voiceprint/BRIEF.md#как-устроено

use std::fmt;

/// A stretch of one voice, seconds from the start of the sound; voices are numbered by first appearance.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub speaker: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError(pub String);

/// The error of work that ran past its deadline.
pub const TIMED_OUT: &str = "timed out";

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// One diarization model with its own state: a whole sound, or a stream fed piece by piece. Calls come from blocking
/// threads; one holder at a time.
pub trait Diarizer: Send {
    /// The whole sound (mono, 16 kHz), in pieces with the deadline checked between them ([`TIMED_OUT`] past it).
    fn diarize(
        &mut self,
        samples: &[f32],
        deadline: std::time::Instant,
    ) -> Result<Vec<Segment>, EngineError>;
    /// Forgets the previous stream and starts a new one.
    fn open(&mut self) -> Result<(), EngineError>;
    /// More sound of the stream: the segments that became known, times from the start of the stream.
    fn feed(&mut self, samples: &[f32]) -> Result<Vec<Segment>, EngineError>;
    /// The end of the stream: the rest.
    fn flush(&mut self) -> Result<Vec<Segment>, EngineError>;
}

/// The voiceprint model, shared; an implementation serialises its own calls.
pub trait Embedder: Send + Sync {
    /// A unit-length vector of [`crate::config::DIMENSION`] numbers for the speech of one voice.
    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, EngineError>;
}

/// A diarizer for the tests: sound above zero is voice 0, below zero voice 1, near zero silence; decided per
/// quarter-second, so a test writes whole blocks of one sign.
#[derive(Default)]
pub struct StandInDiarizer {
    fed: usize,
    pub fail: bool,
}

const BLOCK: usize = 4000;

impl StandInDiarizer {
    fn voice(block: &[f32]) -> Option<usize> {
        let mean = block.iter().sum::<f32>() / block.len().max(1) as f32;
        if mean > 0.001 {
            Some(0)
        } else if mean < -0.001 {
            Some(1)
        } else {
            None
        }
    }

    fn segments(samples: &[f32], offset: usize) -> Vec<Segment> {
        let mut out: Vec<Segment> = Vec::new();
        for (i, block) in samples.chunks(BLOCK).enumerate() {
            let Some(v) = Self::voice(block) else {
                continue;
            };
            let start = (offset + i * BLOCK) as f32 / 16_000.0;
            let end = start + block.len() as f32 / 16_000.0;
            match out.last_mut() {
                Some(last) if last.speaker == v && (last.end - start).abs() < 1e-4 => {
                    last.end = end
                }
                _ => out.push(Segment {
                    start,
                    end,
                    speaker: v,
                }),
            }
        }
        out
    }
}

impl Diarizer for StandInDiarizer {
    fn diarize(
        &mut self,
        samples: &[f32],
        deadline: std::time::Instant,
    ) -> Result<Vec<Segment>, EngineError> {
        if std::time::Instant::now() > deadline {
            return Err(EngineError(TIMED_OUT.into()));
        }
        if self.fail {
            return Err(EngineError("boom".into()));
        }
        Ok(Self::segments(samples, 0))
    }

    fn open(&mut self) -> Result<(), EngineError> {
        self.fed = 0;
        Ok(())
    }

    fn feed(&mut self, samples: &[f32]) -> Result<Vec<Segment>, EngineError> {
        if self.fail {
            return Err(EngineError("boom".into()));
        }
        let out = Self::segments(samples, self.fed);
        self.fed += samples.len();
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<Segment>, EngineError> {
        Ok(Vec::new())
    }
}

/// An embedder for the tests: the share of sound above and below zero, so voice 0 and voice 1 of the stand-in
/// diarizer get different prints; the rest of the vector is zeros.
pub struct StandInEmbedder;

impl Embedder for StandInEmbedder {
    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, EngineError> {
        let up = samples.iter().filter(|x| **x > 0.0).count() as f32;
        let down = samples.iter().filter(|x| **x < 0.0).count() as f32;
        let mut v = vec![0.0f32; crate::config::DIMENSION];
        v[0] = up;
        v[1] = down;
        Ok(crate::voices::unit(v))
    }
}
