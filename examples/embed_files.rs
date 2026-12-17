//! The voiceprint of each whole WAV file, one JSON line per file: the check of the features against sherpa-onnx
//! (`tools/ref_embed.py` computes the same prints with sherpa-onnx).
//! Usage: cargo run --release --example embed_files -- <models dir> <wav>...

use mercurius_voiceprint::config::Settings;
use std::collections::HashMap;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let env: HashMap<String, String> = [
        ("VOICEPRINT_TOKEN", "0123456789abcdef"),
        ("VOICEPRINT_INSTANCES", "1"),
        ("VOICEPRINT_MODELS_DIR", args[0].as_str()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let settings = Settings::from_env(&env).expect("settings");
    let models = mercurius_voiceprint::model::load(&settings).expect("models");
    for path in &args[1..] {
        let data = std::fs::read(path).expect("read");
        let samples = mercurius_voiceprint::audio::decode(data, 600, None).expect("decode");
        let v = models.embedder.embed(&samples).expect("embed");
        println!("{}", serde_json::json!({"path": path, "vector": v}));
    }
}
