"""Reference voiceprints by sherpa-onnx for WAV files, one JSON line per file {path, vector}: the check of the
features of this service (examples/embed_files.rs prints the same for the same files).
Usage: pip install sherpa-onnx numpy; python3 ref_embed.py <model.onnx> <wav>..."""
import json, sys
import numpy as np
import sherpa_onnx

config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=sys.argv[1], num_threads=2)
ex = sherpa_onnx.SpeakerEmbeddingExtractor(config)
for path in sys.argv[2:]:
    data = open(path, 'rb').read()
    fmt = int.from_bytes(data[20:22], 'little')
    rate = int.from_bytes(data[24:28], 'little')
    pcm = data[data.index(b'data') + 8:]
    samples = np.frombuffer(pcm, dtype=np.float32 if fmt == 3 else np.int16).astype(np.float32)
    if fmt != 3:
        samples = samples / 32768.0
    s = ex.create_stream()
    s.accept_waveform(rate, samples)
    s.input_finished()
    v = np.array(ex.compute(s))
    print(json.dumps({'path': path, 'vector': (v / np.linalg.norm(v)).tolist()}))
