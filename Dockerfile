# Voices on this host: who speaks when (NVIDIA Nemotron-3 Diarization through parakeet-rs) and whose voice it is (a
# CAM++ voiceprint model) on the CPU with ONNX Runtime, behind POST /v1/diarize, POST /v1/embed and a WebSocket stream.
# Audio files are decoded in memory (symphonia, libopus for Opus); the models are downloaded once to /models.
# A module of the Mercurius agent: https://github.com/opencck/mercurius
FROM rust:1.100-slim-trixie AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends libopus-dev libssl-dev pkg-config g++ ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src src
COPY examples examples
RUN cargo build --release --locked && mkdir -p /out && cp target/release/mercurius-voiceprint /out/
# ONNX Runtime is linked statically by default; a shared build of it, if any, goes next to the binary
RUN find target/release -maxdepth 2 -name 'libonnxruntime*.so*' -exec cp {} /out/ \;

FROM debian:trixie-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libopus0 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10091 --home /models voiceprint \
    && mkdir -p /models && chown voiceprint /models
COPY --from=build /out/ /usr/local/bin/
ENV HOME=/tmp LD_LIBRARY_PATH=/usr/local/bin
USER voiceprint
EXPOSE 8000
VOLUME /models
# 503 until the models are loaded (the first start downloads about 430 MB): the start period covers the download
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
    CMD ["curl", "-fsS", "-o", "/dev/null", "http://127.0.0.1:8000/health"]
ENTRYPOINT ["/usr/local/bin/mercurius-voiceprint"]
