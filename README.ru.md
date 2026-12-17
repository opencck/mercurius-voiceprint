[English](README.md) | **Русский** | [中文](README.cn.md)

# mercurius-voiceprint

Кто говорит когда и чей это голос — на своей машине, на процессоре. Необязательный сервис
[Меркуриуса](https://github.com/opencck/mercurius): делит запись или живой поток на части каждого говорящего и сверяет
голос с голосами, о которых агенту сказали. Работает рядом с любой моделью речи —
[mercurius-whisper](https://github.com/opencck/mercurius-whisper), [mercurius-nemotron](https://github.com/opencck/mercurius-nemotron),
[mercurius-parakeet](https://github.com/opencck/mercurius-parakeet) или внешней: текст даёт модель речи, говорящих —
этот сервис.

**В разработке.** Кода у сервиса пока нет; устройство — в [BRIEF.md](BRIEF.md). Материалы, на которые он опирается, —
в [references/](references/README.md).

## Лицензия

MIT, см. [LICENSE](LICENSE). Веса моделей скачиваются отдельно и остаются под своими лицензиями.
