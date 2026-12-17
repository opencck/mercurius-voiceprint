//! Sound in: a whole file of any common format (WAV, MP3, FLAC, M4A, OGG and WebM with Opus or Vorbis) or the
//! 16-bit PCM of a stream, out: mono f32 samples at 16 kHz, the rate of the models. Decoded in memory, never written
//! to disk.
// spec: services/voiceprint/BRIEF.md#как-устроено
// ref: services/parakeet/src/audio.rs — the same decoding as the speech service of this host: symphonia,
// libopus for Opus

use std::fmt;
use std::io::Cursor;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, CODEC_TYPE_OPUS, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const RATE: u32 = 16_000;

/// The sound cannot be read; the message is for the log and the 422 answer, it carries no audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioError(pub String);

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn bad(what: impl fmt::Display) -> AudioError {
    let mut s = what.to_string();
    s.truncate(300);
    AudioError(s)
}

/// The error of a decoding that ran past its deadline.
pub const TIMED_OUT: &str = "decoding took too long";
/// The highest sample rate taken: above it a small file could decode to a huge sound.
pub const MAX_RATE: u32 = 192_000;

/// Decodes a whole file to mono 16 kHz, resampled packet by packet so only the 16 kHz sound is kept. `max_seconds`
/// bounds the decoded length (a small file can hold hours of silence): past it the rest is not decoded and the error
/// says so; past `deadline` the error is [`TIMED_OUT`].
pub fn decode(
    data: Vec<u8>,
    max_seconds: u64,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<f32>, AudioError> {
    let mss = MediaSourceStream::new(Box::new(Cursor::new(data)), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|_| bad("not an audio file the service can read"))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| bad("no audio stream"))?;
    let track_id = track.id;
    let params = track.codec_params.clone();
    let opus = params.codec == CODEC_TYPE_OPUS;
    let rate = if opus {
        48_000
    } else {
        params.sample_rate.ok_or_else(|| bad("no sample rate"))?
    };
    if rate == 0 || rate > MAX_RATE {
        return Err(bad("the sample rate is not one the service takes"));
    }
    let limit = (max_seconds.saturating_mul(RATE as u64)) as usize;

    let mut resampler = Resampler::new(rate, RATE);
    let mut out: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    let mut push = |interleaved: &[f32], ch: usize| -> Result<(), AudioError> {
        if deadline.is_some_and(|d| std::time::Instant::now() > d) {
            return Err(AudioError(TIMED_OUT.into()));
        }
        mono.clear();
        mono.extend(
            interleaved
                .chunks(ch)
                .map(|frame| frame.iter().sum::<f32>() / ch as f32),
        );
        resampler.push(&mono, &mut out);
        if out.len() > limit {
            return Err(bad(format!(
                "the sound is longer than {max_seconds} seconds"
            )));
        }
        Ok(())
    };

    if opus {
        // libopus decodes any Opus stream to the channels asked for; two cover mono and stereo
        let mut decoder = audiopus::coder::Decoder::new(
            audiopus::SampleRate::Hz48000,
            audiopus::Channels::Stereo,
        )
        .map_err(|_| bad("cannot start the Opus decoder"))?;
        let mut pcm = vec![0f32; 5760 * 2];
        loop {
            let packet = match format.next_packet() {
                Ok(p) => p,
                Err(e) if end_of_stream(&e) => break,
                Err(e) => return Err(bad(e)),
            };
            if packet.track_id() != track_id || packet.data.is_empty() {
                continue;
            }
            // a damaged packet is skipped, as with the other codecs
            let Ok(n) = decoder.decode_float(Some(&packet.data[..]), &mut pcm[..], false) else {
                continue;
            };
            push(&pcm[..n * 2], 2)?;
        }
    } else {
        let mut decoder = symphonia::default::get_codecs()
            .make(&params, &DecoderOptions::default())
            .map_err(|_| bad("the codec of this file is not supported"))?;
        let mut buf: Option<SampleBuffer<f32>> = None;
        loop {
            let packet = match format.next_packet() {
                Ok(p) => p,
                Err(e) if end_of_stream(&e) => break,
                Err(e) => return Err(bad(e)),
            };
            if packet.track_id() != track_id {
                continue;
            }
            let decoded = match decoder.decode(&packet) {
                Ok(d) => d,
                // a damaged packet is skipped, as players do; the rest of the file still counts
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(e) => return Err(bad(e)),
            };
            let spec = *decoded.spec();
            let b = buf.get_or_insert_with(|| SampleBuffer::new(decoded.capacity() as u64, spec));
            if b.capacity() < decoded.capacity() * spec.channels.count() {
                *b = SampleBuffer::new(decoded.capacity() as u64, spec);
            }
            b.copy_interleaved_ref(decoded);
            push(b.samples(), spec.channels.count().max(1))?;
        }
    }
    resampler.finish(&mut out);
    if out.is_empty() {
        return Err(bad("no sound in the file"));
    }
    out.truncate(limit);
    Ok(out)
}

fn end_of_stream(e: &SymphoniaError) -> bool {
    matches!(e, SymphoniaError::IoError(io) if io.kind() == std::io::ErrorKind::UnexpectedEof)
        || matches!(e, SymphoniaError::ResetRequired)
}

/// 16-bit little-endian PCM (the stream) to f32 in [-1, 1); an odd last byte is dropped.
pub fn pcm16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b) as f32 / 32768.0)
        .collect()
}

/// Band-limited resampling with a Hann-windowed sinc: the cut-off follows the lower of the two rates, so
/// downsampling (48 → 16 kHz) does not fold high frequencies into speech. Whole sound at once; see [`Resampler`].
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    let mut out = Vec::new();
    let mut r = Resampler::new(from, to);
    r.push(input, &mut out);
    r.finish(&mut out);
    out
}

/// A streaming resampler for a rational ratio: the windowed-sinc taps of every phase are computed once, so a sample
/// out costs one dot product, and only the input still needed by the filter is kept.
pub struct Resampler {
    /// output samples per `down` input samples, after the common divisor
    up: u64,
    down: u64,
    half: i64,
    /// taps of each phase, `2 * half` of them, for input offsets `-half + 1 ..= half` from the centre
    taps: Vec<Vec<f32>>,
    /// input not yet consumed; `pending[0]` is input sample `start`
    pending: Vec<f32>,
    start: u64,
    /// input samples seen
    seen: u64,
    /// the next output sample
    next: u64,
    pass: bool,
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Resampler {
        let pass = from == to || from == 0 || to == 0;
        let g = gcd(from as u64, to as u64).max(1);
        let (up, down) = (to as u64 / g, from as u64 / g);
        let ratio = to as f64 / from.max(1) as f64;
        let cutoff = ratio.min(1.0) * 0.95;
        let half = (16.0 / cutoff.min(1.0)).ceil() as i64; // taps on each side, wider when downsampling
        let taps = if pass {
            Vec::new()
        } else {
            (0..up)
                .map(|phase| {
                    let frac = phase as f64 / up as f64;
                    (-half + 1..=half)
                        .map(|j| {
                            let x = frac - j as f64;
                            let w = 0.5 * (1.0 + (std::f64::consts::PI * x / half as f64).cos());
                            let arg = std::f64::consts::PI * cutoff * x;
                            let sinc = if arg.abs() < 1e-9 {
                                1.0
                            } else {
                                arg.sin() / arg
                            };
                            (sinc * cutoff * w) as f32
                        })
                        .collect()
                })
                .collect()
        };
        Resampler {
            up,
            down,
            half,
            taps,
            pending: Vec::new(),
            start: 0,
            seen: 0,
            next: 0,
            pass,
        }
    }

    /// More input: the output samples it completes go to `out`.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.pass {
            out.extend_from_slice(input);
            return;
        }
        self.pending.extend_from_slice(input);
        self.seen += input.len() as u64;
        self.run(out, false);
    }

    /// The end of the input: the rest, the missing future taken as silence.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if !self.pass {
            self.run(out, true);
        }
    }

    fn run(&mut self, out: &mut Vec<f32>, last: bool) {
        // the number of output samples the whole input makes
        let total = (self.seen * self.up + self.down / 2) / self.down;
        loop {
            if last && self.next >= total {
                break;
            }
            let position = self.next * self.down;
            let centre = (position / self.up) as i64;
            let phase = (position % self.up) as usize;
            if !last && centre + self.half >= self.seen as i64 {
                break;
            }
            let taps = &self.taps[phase];
            let mut acc = 0.0f32;
            for (i, t) in taps.iter().enumerate() {
                let k = centre - self.half + 1 + i as i64;
                if k < self.start as i64 || k >= self.seen as i64 {
                    continue;
                }
                acc += self.pending[(k - self.start as i64) as usize] * t;
            }
            out.push(acc);
            self.next += 1;
        }
        // keep only the input the next output still needs
        let needed = ((self.next * self.down / self.up) as i64 - self.half + 1).max(0) as u64;
        if needed > self.start {
            let drop = ((needed - self.start) as usize).min(self.pending.len());
            self.pending.drain(..drop);
            self.start += drop as u64;
        }
    }
}

#[cfg(test)]
pub mod tests_support {
    /// A mono 16-bit WAV file in memory.
    pub fn wav(samples: &[i16], rate: u32) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + data_len).to_le_bytes());
        v.extend_from_slice(b"WAVEfmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        v.extend_from_slice(&(rate * 2).to_le_bytes());
        v.extend_from_slice(&2u16.to_le_bytes());
        v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            v.extend_from_slice(&s.to_le_bytes());
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::wav;
    use super::*;

    #[test]
    fn wav_at_16k_comes_back_as_is() {
        let samples: Vec<i16> = (0..16_000).map(|i| ((i % 100) as i16 - 50) * 100).collect();
        let out = decode(wav(&samples, 16_000), 60, None).unwrap();
        assert_eq!(out.len(), 16_000);
        assert!((out[10] - samples[10] as f32 / 32768.0).abs() < 1e-4);
    }

    #[test]
    fn wav_at_48k_is_resampled_by_length() {
        let samples = vec![1000i16; 48_000];
        let out = decode(wav(&samples, 48_000), 60, None).unwrap();
        assert_eq!(out.len(), 16_000);
        // a constant signal stays constant away from the edges
        assert!((out[8_000] - 1000.0 / 32768.0).abs() < 2e-3);
    }

    #[test]
    fn garbage_is_an_error() {
        assert!(decode(b"not audio at all, just text".to_vec(), 60, None).is_err());
    }

    #[test]
    fn too_long_is_an_error() {
        let e = decode(wav(&vec![0i16; 16_000 * 3], 16_000), 2, None).unwrap_err();
        assert!(e.0.contains("longer than 2 seconds"));
    }

    #[test]
    fn streaming_matches_the_whole_and_44k_keeps_its_length() {
        let tone: Vec<f32> = (0..44_100)
            .map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 44_100.0).sin() * 0.5)
            .collect();
        let whole = resample(&tone, 44_100, 16_000);
        assert_eq!(whole.len(), 16_000);
        let mut r = Resampler::new(44_100, 16_000);
        let mut parts = Vec::new();
        for piece in tone.chunks(1234) {
            r.push(piece, &mut parts);
        }
        r.finish(&mut parts);
        assert_eq!(parts.len(), whole.len());
        assert!(parts.iter().zip(&whole).all(|(a, b)| (a - b).abs() < 1e-6));
    }

    #[test]
    fn rates_and_deadlines() {
        let e = decode(wav(&[0i16; 100], 400_000), 60, None).unwrap_err();
        assert!(e.0.contains("sample rate"));
        let past = std::time::Instant::now() - std::time::Duration::from_secs(1);
        let e = decode(wav(&[100i16; 16_000], 16_000), 60, Some(past)).unwrap_err();
        assert_eq!(e.0, TIMED_OUT);
    }

    #[test]
    fn pcm16_little_endian() {
        assert_eq!(pcm16(&[0x00, 0x40, 0x00, 0xC0, 0x01]), vec![0.5, -0.5]);
    }

    #[test]
    fn resample_keeps_a_low_tone() {
        // 200 Hz at 48 kHz → 16 kHz: the same tone, a third of the samples
        let tone: Vec<f32> = (0..4800)
            .map(|i| (2.0 * std::f32::consts::PI * 200.0 * i as f32 / 48_000.0).sin())
            .collect();
        let out = resample(&tone, 48_000, 16_000);
        assert_eq!(out.len(), 1600);
        let expected = (2.0 * std::f32::consts::PI * 200.0 * 800.0 / 16_000.0).sin();
        assert!((out[800] - expected).abs() < 0.02);
    }
}
