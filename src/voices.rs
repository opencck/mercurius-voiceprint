//! Voices and names: the known voiceprints a request carries, the speech of one voice cut out of the sound, the
//! naming of voices by similarity, and the check of a sample. Nothing here is stored or logged: the prints live only
//! for the request.
// spec: brief/internet.md#известные-голоса
// spec: services/voiceprint/BRIEF.md#как-устроено

use std::collections::HashMap;

use serde::Deserialize;

use crate::config::DIMENSION;
use crate::engine::Segment;

/// A known voice: the name the application gave it and its print.
#[derive(Debug, Clone, PartialEq)]
pub struct Known {
    pub id: String,
    pub vector: Vec<f32>,
}

#[derive(Deserialize)]
struct RawKnown {
    id: String,
    vector: Vec<f32>,
}

/// The vector scaled to unit length; a zero vector stays zero.
pub fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Known voices from JSON `[{"id": "...", "vector": [...]}]`: at most `max`, ids of 1–64 letters, digits, `-`, `_`,
/// `.` or `:` without repeats, vectors of the model's size with finite numbers. The message never quotes the input.
pub fn parse_known(json: &str, max: usize) -> Result<Vec<Known>, String> {
    let value: serde_json::Value = serde_json::from_str(json)
        .map_err(|_| "speakers must be a list of {id, vector}".to_string())?;
    parse_known_value(value, max)
}

/// The same from JSON already read (the start of a stream); the count is checked before the voices are read.
pub fn parse_known_value(value: serde_json::Value, max: usize) -> Result<Vec<Known>, String> {
    if value.as_array().is_some_and(|a| a.len() > max) {
        return Err(format!("at most {max} known voices in one request"));
    }
    let raw: Vec<RawKnown> = serde_json::from_value(value)
        .map_err(|_| "speakers must be a list of {id, vector}".to_string())?;
    if raw.len() > max {
        return Err(format!("at most {max} known voices in one request"));
    }
    let mut seen = std::collections::HashSet::new();
    raw.into_iter()
        .map(|r| {
            let id_ok = (1..=64).contains(&r.id.len())
                && r.id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.:".contains(c));
            if !id_ok {
                return Err("an id is 1-64 letters, digits, '-', '_', '.' or ':'".to_string());
            }
            if !seen.insert(r.id.clone()) {
                return Err("ids of known voices repeat".to_string());
            }
            if r.vector.len() != DIMENSION || !r.vector.iter().all(|x| x.is_finite()) {
                return Err(format!("a vector has {DIMENSION} finite numbers"));
            }
            Ok(Known {
                id: r.id,
                vector: r.vector,
            })
        })
        .collect()
}

/// The parts of `s` that no stretch of another voice covers, seconds.
pub fn own_parts(s: &Segment, segments: &[Segment]) -> Vec<(f32, f32)> {
    let mut parts = vec![(s.start, s.end)];
    for o in segments.iter().filter(|o| o.speaker != s.speaker) {
        parts = parts
            .into_iter()
            .flat_map(|(a, b)| {
                if o.end <= a || o.start >= b {
                    vec![(a, b)]
                } else {
                    [(a, o.start), (o.end, b)]
                        .into_iter()
                        .filter(|(x, y)| y > x)
                        .collect()
                }
            })
            .collect();
    }
    parts
}

/// The sound of the own parts of `s`, taken by `slice(from, to)` in samples of the stream.
pub fn speech_of_range(
    slice: impl Fn(usize, usize) -> Vec<f32>,
    s: &Segment,
    segments: &[Segment],
) -> Vec<f32> {
    let rate = crate::audio::RATE as f32;
    own_parts(s, segments)
        .into_iter()
        .flat_map(|(a, b)| slice((a * rate) as usize, (b * rate) as usize))
        .collect()
}

/// The sound where `speaker` speaks alone (overlaps with other voices left out), at most `max_seconds` of it.
pub fn speech_of(
    samples: &[f32],
    segments: &[Segment],
    speaker: usize,
    max_seconds: f32,
) -> Vec<f32> {
    let limit = (max_seconds * crate::audio::RATE as f32) as usize;
    let slice = |from: usize, to: usize| {
        let (from, to) = (from.min(samples.len()), to.min(samples.len()));
        samples[from..to].to_vec()
    };
    let mut out = Vec::new();
    for s in segments.iter().filter(|s| s.speaker == speaker) {
        out.extend(speech_of_range(slice, s, segments));
        if out.len() >= limit {
            out.truncate(limit);
            break;
        }
    }
    out
}

/// Seconds of sound covered by any voice.
pub fn speech_seconds(segments: &[Segment]) -> f32 {
    let mut spans: Vec<(f32, f32)> = segments.iter().map(|s| (s.start, s.end)).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut total, mut reach) = (0.0f32, f32::MIN);
    for (a, b) in spans {
        if b > reach {
            total += b - a.max(reach);
            reach = b;
        }
    }
    total
}

/// Names for voices: the best pairs of a voice and a known voice above the threshold, each known voice given to one
/// voice at most (the most similar pair first). Voice → (id, similarity).
pub fn assign(
    prints: &[(usize, Vec<f32>)],
    known: &[Known],
    threshold: f32,
) -> HashMap<usize, (String, f32)> {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (voice, v) in prints {
        for (k, kn) in known.iter().enumerate() {
            let score = cosine(v, &kn.vector);
            if score >= threshold {
                pairs.push((score, *voice, k));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut named, mut used) = (HashMap::new(), std::collections::HashSet::new());
    for (score, voice, k) in pairs {
        if named.contains_key(&voice) || used.contains(&k) {
            continue;
        }
        used.insert(k);
        named.insert(voice, (known[k].id.clone(), score));
    }
    named
}

/// Why a sample does not make a voiceprint.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum SampleRefusal {
    NoSpeech,
    TooShort,
    SeveralVoices,
}

impl SampleRefusal {
    pub fn code(self) -> &'static str {
        match self {
            SampleRefusal::NoSpeech => "no_speech",
            SampleRefusal::TooShort => "too_short",
            SampleRefusal::SeveralVoices => "several_voices",
        }
    }

    pub fn message(self, least: f32) -> String {
        match self {
            SampleRefusal::NoSpeech => "no speech in the sample".into(),
            SampleRefusal::TooShort => {
                format!("the sample has less than {least:.0} seconds of speech")
            }
            SampleRefusal::SeveralVoices => "more than one voice speaks in the sample".into(),
        }
    }
}

/// The voice of a sample: the one that speaks most, if it says at least `least` seconds alone and other voices
/// together say under a tenth of the speech.
pub fn sample_voice(segments: &[Segment], least: f32) -> Result<usize, SampleRefusal> {
    let total = speech_seconds(segments);
    if total <= 0.0 {
        return Err(SampleRefusal::NoSpeech);
    }
    let mut by_voice: HashMap<usize, f32> = HashMap::new();
    for s in segments {
        *by_voice.entry(s.speaker).or_default() += s.end - s.start;
    }
    let (voice, own) = by_voice
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(v, t)| (*v, *t))
        .unwrap_or((0, 0.0));
    let others: f32 = by_voice
        .iter()
        .filter(|(v, _)| **v != voice)
        .map(|(_, t)| t)
        .sum();
    if others > 0.1 * (own + others) {
        return Err(SampleRefusal::SeveralVoices);
    }
    if own < least {
        return Err(SampleRefusal::TooShort);
    }
    Ok(voice)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: f32, end: f32, speaker: usize) -> Segment {
        Segment {
            start,
            end,
            speaker,
        }
    }

    fn vector(first: f32, second: f32) -> Vec<f32> {
        let mut v = vec![0.0; DIMENSION];
        v[0] = first;
        v[1] = second;
        v
    }

    #[test]
    fn known_voices_are_checked() {
        let one = |id: &str, n: usize| {
            format!(
                r#"[{{"id":"{id}","vector":[{}]}}]"#,
                vec!["0.5"; n].join(",")
            )
        };
        assert_eq!(
            parse_known(&one("member:7", DIMENSION), 5).unwrap()[0].id,
            "member:7"
        );
        assert!(parse_known(&one("a b", DIMENSION), 5).is_err());
        assert!(parse_known(&one("a", 3), 5).is_err());
        assert!(parse_known("{}", 5).is_err());
        let two = format!(
            "[{},{}]",
            &one("a", DIMENSION)[1..one("a", DIMENSION).len() - 1],
            &one("a", DIMENSION)[1..one("a", DIMENSION).len() - 1]
        );
        assert_eq!(
            parse_known(&two, 5).unwrap_err(),
            "ids of known voices repeat"
        );
        assert!(parse_known(&two, 1).unwrap_err().starts_with("at most 1"));
        let e = parse_known(r#"[{"id":"secret-name","vector":"x"}]"#, 5).unwrap_err();
        assert!(!e.contains("secret-name"));
    }

    #[test]
    fn speech_of_one_voice_leaves_out_overlaps() {
        let samples: Vec<f32> = (0..16_000 * 4).map(|i| i as f32).collect();
        let segments = [seg(0.0, 2.0, 0), seg(1.5, 3.0, 1), seg(3.0, 4.0, 0)];
        let own = speech_of(&samples, &segments, 0, 60.0);
        assert_eq!(own.len(), 16_000 * 5 / 2);
        assert_eq!(own[24_000 - 1], 23_999.0);
        assert_eq!(own[24_000], 48_000.0);
        assert_eq!(speech_of(&samples, &segments, 0, 1.0).len(), 16_000);
    }

    #[test]
    fn speech_seconds_counts_overlap_once() {
        assert_eq!(
            speech_seconds(&[seg(0.0, 2.0, 0), seg(1.0, 3.0, 1), seg(5.0, 6.0, 0)]),
            4.0
        );
        assert_eq!(speech_seconds(&[]), 0.0);
    }

    #[test]
    fn names_go_to_the_most_similar_voice_once() {
        let known = vec![
            Known {
                id: "anna".into(),
                vector: vector(1.0, 0.0),
            },
            Known {
                id: "boris".into(),
                vector: vector(0.0, 1.0),
            },
        ];
        let prints = vec![
            (0, vector(1.0, 0.1)),
            (1, vector(0.9, 0.3)),
            (2, vector(0.0, 1.0)),
        ];
        let named = assign(&prints, &known, 0.5);
        assert_eq!(named[&0].0, "anna");
        assert_eq!(named[&2].0, "boris");
        assert!(!named.contains_key(&1));
        assert!(!assign(&prints, &known, 0.999_99).contains_key(&1));
    }

    #[test]
    fn samples_are_judged() {
        assert_eq!(sample_voice(&[], 4.0), Err(SampleRefusal::NoSpeech));
        assert_eq!(
            sample_voice(&[seg(0.0, 3.0, 0)], 4.0),
            Err(SampleRefusal::TooShort)
        );
        assert_eq!(
            sample_voice(&[seg(0.0, 5.0, 0), seg(5.0, 6.0, 1)], 4.0),
            Err(SampleRefusal::SeveralVoices)
        );
        assert_eq!(
            sample_voice(&[seg(0.0, 9.0, 1), seg(9.0, 9.5, 0)], 4.0),
            Ok(1)
        );
    }

    #[test]
    fn cosine_and_unit() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 1.0]) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
        assert_eq!(unit(vec![3.0, 4.0]), vec![0.6, 0.8]);
    }
}
