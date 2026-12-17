//! Settings from the environment, checked once at start: a bad value stops the service, the message names the
//! variable and never its value.
// spec: services/voiceprint/BRIEF.md#настройки
// ref: services/parakeet/src/config.rs — the same checks and bounds under the VOICEPRINT_ prefix

use std::collections::HashMap;
use std::fmt;

/// A model file: where it comes from, its name on disk, size and SHA-256.
pub struct ModelFile {
    pub url: &'static str,
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// Nemotron-3 Diarization (OpenMDW-1.1), the ONNX export of parakeet-rs at a pinned revision.
// ref: docs/nvidia-hf-nemotron-3-diarization.md (fetched 2026-12-17) — up to 8 voices, any language
pub const DIARIZATION: ModelFile = ModelFile {
    url: "https://huggingface.co/altunenes/parakeet-rs/resolve/6dc29320cd91b7f89552bd27cf2042faebc65f70/nemotron-3-diarization/nemotron3_diar_v3.onnx",
    name: "nemotron3_diar_v3.onnx",
    size: 402_167_515,
    sha256: "c32d6056f1ca52bdd50a74e1e7c66d91e5147bc29f19ffa4c39cbe5452397d15",
};

/// 3D-Speaker CAM++ (Chinese and English training, Apache-2.0), the export of sherpa-onnx: 80 log-mel bins in, a
/// 192-number voiceprint out.
// ref: docs/sherpa-onnx-speaker-identification.md:L403-L437 (fetched 2026-12-17) — the list of models
pub const EMBEDDING: ModelFile = ModelFile {
    url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    name: "campplus_sv_zh_en_16k_advanced.onnx",
    size: 28_281_165,
    sha256: "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
};

/// The size of a voiceprint of the embedding model.
pub const DIMENSION: usize = 192;
/// The most voices the diarization model tells apart.
pub const MAX_VOICES: usize = 8;

#[derive(Debug, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// How soon a stream reports a voice, the presets of the model card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Latency {
    /// 1.04 s
    Low,
    /// 0.64 s
    VeryLow,
    /// 0.32 s
    UltraLow,
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub token: String,
    pub threads: usize,
    /// diarization models loaded at once: each file or stream holds one while it works
    pub instances: usize,
    pub queue: usize,
    pub max_bytes: usize,
    pub timeout: u64,
    pub stream_seconds: u64,
    pub idle: u64,
    pub latency: Latency,
    /// cosine similarity from which a voice is taken for a known one
    pub threshold: f32,
    /// the most known voices one request may carry
    pub max_known: usize,
    /// the least speech of one voice in a sample, seconds
    pub sample_seconds: f32,
    pub port: u16,
    pub models_dir: String,
}

impl Settings {
    pub fn from_env(env: &HashMap<String, String>) -> Result<Settings, ConfigError> {
        let get = |name: &str| {
            env.get(name)
                .map(|v| v.trim().to_string())
                .unwrap_or_default()
        };
        let token = get("VOICEPRINT_TOKEN");
        if token.chars().count() < 16 {
            return Err(ConfigError(
                "VOICEPRINT_TOKEN must be at least 16 characters (openssl rand -hex 24)".into(),
            ));
        }
        let latency = match get("VOICEPRINT_LATENCY").as_str() {
            "" | "low" => Latency::Low,
            "very_low" => Latency::VeryLow,
            "ultra_low" => Latency::UltraLow,
            _ => {
                return Err(ConfigError(
                    "VOICEPRINT_LATENCY must be low, very_low or ultra_low".into(),
                ));
            }
        };
        let threshold = int(env, "VOICEPRINT_THRESHOLD", 50, 20, 95)? as f32 / 100.0;
        Ok(Settings {
            token,
            threads: int(env, "VOICEPRINT_THREADS", 4, 1, 64)? as usize,
            instances: int(env, "VOICEPRINT_INSTANCES", 2, 1, 16)? as usize,
            queue: int(env, "VOICEPRINT_QUEUE", 8, 0, 256)? as usize,
            max_bytes: int(env, "VOICEPRINT_MAX_MB", 100, 1, 1000)? as usize * 1024 * 1024,
            timeout: int(env, "VOICEPRINT_TIMEOUT", 600, 10, 7200)?,
            stream_seconds: int(env, "VOICEPRINT_STREAM_SECONDS", 7200, 10, 14_400)?,
            idle: int(env, "VOICEPRINT_IDLE", 30, 5, 600)?,
            latency,
            threshold,
            max_known: int(env, "VOICEPRINT_MAX_KNOWN", 200, 1, 1000)? as usize,
            sample_seconds: int(env, "VOICEPRINT_SAMPLE_SECONDS", 4, 1, 60)? as f32,
            port: int(env, "VOICEPRINT_PORT", 8000, 1, 65535)? as u16,
            models_dir: Some(get("VOICEPRINT_MODELS_DIR"))
                .filter(|d| !d.is_empty())
                .unwrap_or_else(|| "/models".into()),
        })
    }
}

fn int(
    env: &HashMap<String, String>,
    name: &str,
    default: u64,
    low: u64,
    high: u64,
) -> Result<u64, ConfigError> {
    let raw = env.get(name).map(|v| v.trim()).unwrap_or("");
    if raw.is_empty() {
        return Ok(default);
    }
    match raw.parse::<u64>() {
        Ok(v) if (low..=high).contains(&v) => Ok(v),
        _ => Err(ConfigError(format!(
            "{name} must be a whole number from {low} to {high}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    const TOKEN: (&str, &str) = ("VOICEPRINT_TOKEN", "0123456789abcdef");

    #[test]
    fn defaults() {
        let s = Settings::from_env(&env(&[TOKEN])).unwrap();
        assert_eq!((s.threads, s.instances, s.queue), (4, 2, 8));
        assert_eq!(s.max_bytes, 100 * 1024 * 1024);
        assert_eq!((s.timeout, s.stream_seconds, s.idle), (600, 7200, 30));
        assert_eq!(s.latency, Latency::Low);
        assert_eq!(s.threshold, 0.5);
        assert_eq!((s.max_known, s.sample_seconds, s.port), (200, 4.0, 8000));
        assert_eq!(s.models_dir, "/models");
    }

    #[test]
    fn short_token_is_refused_without_its_value() {
        let e = Settings::from_env(&env(&[("VOICEPRINT_TOKEN", "secret-short")])).unwrap_err();
        assert!(e.0.contains("VOICEPRINT_TOKEN"));
        assert!(!e.0.contains("secret-short"));
    }

    #[test]
    fn bounds_and_choices() {
        let e = Settings::from_env(&env(&[TOKEN, ("VOICEPRINT_THRESHOLD", "99")])).unwrap_err();
        assert_eq!(
            e.0,
            "VOICEPRINT_THRESHOLD must be a whole number from 20 to 95"
        );
        assert!(Settings::from_env(&env(&[TOKEN, ("VOICEPRINT_LATENCY", "fast")])).is_err());
        let s = Settings::from_env(&env(&[TOKEN, ("VOICEPRINT_LATENCY", "ultra_low")])).unwrap();
        assert_eq!(s.latency, Latency::UltraLow);
    }
}
