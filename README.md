**English** | [Русский](README.ru.md) | [中文](README.cn.md)

# mercurius-voiceprint

Who speaks when, and whose voice it is — on the machine itself, on a CPU. An optional service of
[Mercurius](https://github.com/opencck/mercurius): it splits a recording or a live stream into the parts of each
speaker and matches a voice with the voices the agent was told about. It works next to any speech model —
[mercurius-whisper](https://github.com/opencck/mercurius-whisper), [mercurius-nemotron](https://github.com/opencck/mercurius-nemotron),
[mercurius-parakeet](https://github.com/opencck/mercurius-parakeet) or an external one: the text comes from the speech
model, the speakers from this service.

## API

Every route except `/health` needs `Authorization: Bearer <VOICEPRINT_TOKEN>`.

| Route | Answer |
|---|---|
| `GET /health` | `200` once the models are loaded; `503` with `"status":"loading"` or `"failed"` |
| `GET /v1/models` | the model of kind `voices`: traits `diarize`, `stream`, `embed`, up to 8 voices, the size of a voiceprint |
| `POST /v1/diarize` | multipart form: `file`, optional `speakers` — known voices as JSON `[{"id","vector"}]`; answers `{duration, speakers, segments:[{start, end, speaker, id?, score?}]}` |
| `POST /v1/embed` | multipart form: `file` with one voice; answers `{vector, dimension, speech}` or 422 with `no_speech`, `too_short`, `several_voices` |
| `GET /v1/stream` | a WebSocket: `{"type":"start","speakers":[...]}` (optional) → binary 16 kHz mono 16-bit PCM, up to four seconds in one message → `{"type":"end"}`; the service sends `segment` events, a `speaker` event once a voice is named, and `final` |

The service keeps nothing: known voices come with each request, and neither prints nor names reach its log.

## Run

```bash
docker build -t mercurius-voiceprint .
docker run -d -e VOICEPRINT_TOKEN=$(openssl rand -hex 24) -v ./models:/models -p 8000:8000 mercurius-voiceprint
```

Models — [Nemotron-3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (OpenMDW-1.1) through
[parakeet-rs](https://github.com/altunenes/parakeet-rs) and the CAM++ voiceprint model of 3D-Speaker (Apache-2.0) —
are downloaded once (about 430 MB) and checked by size and SHA-256. Settings — in [BRIEF.md](BRIEF.md).

## Development

`cargo fmt --check`, `cargo clippy --no-default-features --all-targets -- -D warnings`,
`cargo test --no-default-features` — the tests run on stand-in models and download nothing.

## License

MIT, see [LICENSE](LICENSE). Model weights are downloaded separately and keep their own licences.
