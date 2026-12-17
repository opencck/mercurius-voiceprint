//! Log-mel filter banks of the Kaldi kind — the input of the voiceprint model: 25 ms frames every 10 ms, the Povey
//! window, pre-emphasis 0.97, 80 mel bins from 20 Hz to 7600 Hz, edges mirrored (no frames snipped); then the mean
//! of each bin over the sound is taken away (the model's `feature_normalize_type: global-mean`).
// spec: services/voiceprint/BRIEF.md#как-устроено
// ref: docs/sherpa-onnx-speaker-identification.md (fetched 2026-12-17) — sherpa-onnx feeds these models 80 Kaldi
// fbank bins of samples in [-1, 1]; the same numbers are written here without the C++ library, so one ONNX Runtime
// (that of parakeet-rs) serves both models

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

pub const BINS: usize = 80;
const RATE: f32 = 16_000.0;
const LENGTH: usize = 400;
const SHIFT: usize = 160;
const FFT: usize = 512;
const LOW_HZ: f32 = 20.0;
const HIGH_HZ: f32 = RATE / 2.0 - 400.0;

pub struct Fbank {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    /// for each bin: the first FFT index it weighs and the weights from there
    banks: Vec<(usize, Vec<f32>)>,
}

fn mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

impl Default for Fbank {
    fn default() -> Self {
        Self::new()
    }
}

impl Fbank {
    pub fn new() -> Fbank {
        let window = (0..LENGTH)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * i as f64 / (LENGTH - 1) as f64;
                (0.5 - 0.5 * a.cos()).powf(0.85) as f32
            })
            .collect();
        let (low, high) = (mel(LOW_HZ), mel(HIGH_HZ));
        let delta = (high - low) / (BINS + 1) as f32;
        let width = RATE / FFT as f32;
        let banks = (0..BINS)
            .map(|b| {
                let (left, center, right) = (
                    low + b as f32 * delta,
                    low + (b + 1) as f32 * delta,
                    low + (b + 2) as f32 * delta,
                );
                let weights: Vec<(usize, f32)> = (0..FFT / 2)
                    .filter_map(|i| {
                        let m = mel(width * i as f32);
                        if m > left && m < right {
                            let w = if m <= center {
                                (m - left) / (center - left)
                            } else {
                                (right - m) / (right - center)
                            };
                            Some((i, w))
                        } else {
                            None
                        }
                    })
                    .collect();
                let first = weights.first().map(|w| w.0).unwrap_or(0);
                (first, weights.into_iter().map(|w| w.1).collect())
            })
            .collect();
        Fbank {
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(FFT),
            window,
            banks,
        }
    }

    /// The features of 16 kHz mono samples in [-1, 1]: one row of [`BINS`] numbers per 10 ms, the mean of each bin
    /// taken away. Empty for empty sound.
    pub fn features(&self, samples: &[f32]) -> Vec<[f32; BINS]> {
        let mut rows = self.log_mel(samples);
        for b in 0..BINS {
            let mean = rows.iter().map(|r| r[b]).sum::<f32>() / rows.len() as f32;
            rows.iter_mut().for_each(|r| r[b] -= mean);
        }
        rows
    }

    /// The log-mel energies before the mean is taken away.
    pub fn log_mel(&self, samples: &[f32]) -> Vec<[f32; BINS]> {
        let n = samples.len();
        if n == 0 {
            return Vec::new();
        }
        let frames = (n + SHIFT / 2) / SHIFT;
        let mirror = |i: isize| -> f32 {
            let n = n as isize;
            let mut j = i;
            while j < 0 || j >= n {
                j = if j < 0 { -j - 1 } else { 2 * n - 1 - j };
            }
            samples[j as usize]
        };
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut rows = Vec::with_capacity(frames);
        for f in 0..frames {
            let start = (f * SHIFT + SHIFT / 2) as isize - (LENGTH / 2) as isize;
            let mut frame: Vec<f32> = (0..LENGTH).map(|k| mirror(start + k as isize)).collect();
            let mean = frame.iter().sum::<f32>() / LENGTH as f32;
            frame.iter_mut().for_each(|x| *x -= mean);
            for k in (1..LENGTH).rev() {
                frame[k] -= 0.97 * frame[k - 1];
            }
            frame[0] -= 0.97 * frame[0];
            input.iter_mut().for_each(|x| *x = 0.0);
            for (k, x) in frame.iter().enumerate() {
                input[k] = x * self.window[k];
            }
            if self.fft.process(&mut input, &mut spectrum).is_err() {
                continue;
            }
            let mut row = [0.0f32; BINS];
            for (b, (first, weights)) in self.banks.iter().enumerate() {
                let energy: f32 = weights
                    .iter()
                    .enumerate()
                    .map(|(k, w)| w * spectrum[first + k].norm_sqr())
                    .sum();
                row[b] = energy.max(f32::EPSILON).ln();
            }
            rows.push(row);
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_and_shape() {
        let f = Fbank::new();
        assert!(f.features(&[]).is_empty());
        assert_eq!(f.features(&vec![0.1; 16_000]).len(), 100);
        assert_eq!(f.features(&vec![0.1; 16_080]).len(), 101);
        assert_eq!(f.features(&vec![0.1; 100]).len(), 1);
    }

    #[test]
    fn a_tone_lights_its_own_bin_and_the_mean_is_taken_away() {
        let f = Fbank::new();
        // a 1 kHz tone, louder in the second half
        let tone: Vec<f32> = (0..32_000)
            .map(|i| {
                let gain = if i < 16_000 { 0.1 } else { 0.4 };
                gain * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / RATE).sin()
            })
            .collect();
        let raw = f.log_mel(&tone);
        let mid = &raw[150];
        let loudest = (0..BINS)
            .max_by(|a, b| mid[*a].total_cmp(&mid[*b]))
            .unwrap();
        // 1000 mel sits at the centre of bin 27 or 28 between 20 Hz and 7600 Hz
        assert!((26..=29).contains(&loudest), "{loudest}");
        assert!(raw[150][loudest] > raw[50][loudest] + 2.0);
        let rows = f.features(&tone);
        let mean: f32 = rows.iter().map(|r| r[loudest]).sum::<f32>() / rows.len() as f32;
        assert!(mean.abs() < 1e-3);
    }
}
