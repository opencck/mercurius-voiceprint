[English](README.md) | [Русский](README.ru.md) | **中文**

# mercurius-voiceprint

谁在什么时候说话，以及这是谁的声音——在本机 CPU 上完成。它是 [Mercurius](https://github.com/opencck/mercurius)
的可选服务：把录音或实时语音流按说话人切分，并将声音与智能体已知的声音进行比对。它可以与任何语音模型配合使用——
[mercurius-whisper](https://github.com/opencck/mercurius-whisper)、[mercurius-nemotron](https://github.com/opencck/mercurius-nemotron)、
[mercurius-parakeet](https://github.com/opencck/mercurius-parakeet) 或外部模型：文字来自语音模型，说话人来自本服务。

## API

除 `/health` 外，所有路由都需要 `Authorization: Bearer <VOICEPRINT_TOKEN>`。

| 路由 | 响应 |
|---|---|
| `GET /health` | 模型加载后返回 `200`；否则 `503`，`"status":"loading"` 或 `"failed"` |
| `GET /v1/models` | `voices` 类模型：特征 `diarize`、`stream`、`embed`，最多 8 个声音，声纹的维度 |
| `POST /v1/diarize` | multipart 表单：`file`，可选 `speakers`——已知声音 JSON `[{"id","vector"}]`；返回 `{duration, speakers, segments:[{start, end, speaker, id?, score?}]}` |
| `POST /v1/embed` | multipart 表单：只含一个声音的 `file`；返回 `{vector, dimension, speech}`，或 422 并附 `no_speech`、`too_short`、`several_voices` |
| `GET /v1/stream` | WebSocket：`{"type":"start","speakers":[...]}`（可选）→ 二进制 16 kHz 单声道 16 位 PCM，每条消息最多四秒 → `{"type":"end"}`；服务发送 `segment` 事件、声音被认出时的 `speaker` 事件以及 `final` |

服务不保存任何东西：已知声音随每个请求传入，声纹和名字都不会写入日志。

## 运行

```bash
docker build -t mercurius-voiceprint .
docker run -d -e VOICEPRINT_TOKEN=$(openssl rand -hex 24) -v ./models:/models -p 8000:8000 mercurius-voiceprint
```

模型——通过 [parakeet-rs](https://github.com/altunenes/parakeet-rs) 运行的
[Nemotron-3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)（OpenMDW-1.1）和 3D-Speaker 的 CAM++
声纹模型（Apache-2.0）——只下载一次（约 430 MB），并按大小和 SHA-256 校验。设置见 [BRIEF.md](BRIEF.md)。

## 开发

`cargo fmt --check`、`cargo clippy --no-default-features --all-targets -- -D warnings`、
`cargo test --no-default-features`——测试使用替身模型，不下载任何东西。

## 许可证

MIT，见 [LICENSE](LICENSE)。模型权重单独下载，并保留各自的许可证。
