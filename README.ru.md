[English](README.md) | **Русский** | [中文](README.cn.md)

# mercurius-voiceprint

Кто говорит когда и чей это голос — на своей машине, на процессоре. Необязательный сервис
[Меркуриуса](https://github.com/opencck/mercurius): делит запись или живой поток на части каждого говорящего и сверяет
голос с голосами, о которых агенту сказали. Работает рядом с любой моделью речи —
[mercurius-whisper](https://github.com/opencck/mercurius-whisper), [mercurius-nemotron](https://github.com/opencck/mercurius-nemotron),
[mercurius-parakeet](https://github.com/opencck/mercurius-parakeet) или внешней: текст даёт модель речи, говорящих —
этот сервис.

## API

Все маршруты, кроме `/health`, требуют `Authorization: Bearer <VOICEPRINT_TOKEN>`.

| Маршрут | Ответ |
|---|---|
| `GET /health` | `200`, когда модели загружены; `503` с `"status":"loading"` или `"failed"` |
| `GET /v1/models` | модель вида `voices`: признаки `diarize`, `stream`, `embed`, до 8 голосов, размер отпечатка |
| `POST /v1/diarize` | форма multipart: `file`, необязательно `speakers` — известные голоса JSON `[{"id","vector"}]`; ответ `{duration, speakers, segments:[{start, end, speaker, id?, score?}]}` |
| `POST /v1/embed` | форма multipart: `file` с одним голосом; ответ `{vector, dimension, speech}` или 422 с `no_speech`, `too_short`, `several_voices` |
| `GET /v1/stream` | WebSocket: `{"type":"start","speakers":[...]}` (необязательно) → двоичный PCM 16 кГц моно 16 бит, до четырёх секунд в сообщении → `{"type":"end"}`; сервис шлёт события `segment`, `speaker` — когда голос назван, и `final` |

Сервис ничего не хранит: известные голоса приходят с каждым запросом, ни отпечатки, ни имена в его журнал не попадают.

## Запуск

```bash
docker build -t mercurius-voiceprint .
docker run -d -e VOICEPRINT_TOKEN=$(openssl rand -hex 24) -v ./models:/models -p 8000:8000 mercurius-voiceprint
```

Модели — [Nemotron-3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (OpenMDW-1.1) через
[parakeet-rs](https://github.com/altunenes/parakeet-rs) и модель отпечатка CAM++ из 3D-Speaker (Apache-2.0) —
скачиваются один раз (около 430 МБ) и сверяются по размеру и SHA-256. Настройки — в [BRIEF.md](BRIEF.md).

## Разработка

`cargo fmt --check`, `cargo clippy --no-default-features --all-targets -- -D warnings`,
`cargo test --no-default-features` — тесты идут на подставных моделях и ничего не скачивают.

## Лицензия

MIT, см. [LICENSE](LICENSE). Веса моделей скачиваются отдельно и остаются под своими лицензиями.
