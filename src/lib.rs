//! mercurius-voiceprint: voices on this host on the CPU — who speaks when in a recording or a live stream, and whose
//! voice it is by the prints the caller knows. Stateless: known voices come with each request.
// spec: brief/internet.md#сервис-voiceprint-без-настройки

pub mod audio;
pub mod config;
pub mod engine;
pub mod fbank;
pub mod http;
#[cfg(feature = "model")]
pub mod model;
pub mod service;
pub mod stream;
pub mod voices;
