**English** | [Русский](README.ru.md) | [中文](README.cn.md)

# mercurius-voiceprint

Who speaks when, and whose voice it is — on the machine itself, on a CPU. An optional service of
[Mercurius](https://github.com/opencck/mercurius): it splits a recording or a live stream into the parts of each
speaker and matches a voice with the voices the agent was told about. It works next to any speech model —
[mercurius-whisper](https://github.com/opencck/mercurius-whisper), [mercurius-nemotron](https://github.com/opencck/mercurius-nemotron),
[mercurius-parakeet](https://github.com/opencck/mercurius-parakeet) or an external one: the text comes from the speech
model, the speakers from this service.

**In development.** The service has no code yet; its design is in [BRIEF.md](BRIEF.md). The materials it rests on are
in [references/](references/README.md).

## License

MIT, see [LICENSE](LICENSE). Model weights are downloaded separately and keep their own licences.
