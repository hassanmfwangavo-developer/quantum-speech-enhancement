# Linux CPU deployment (pending execution)

Linux was not available for this implementation session. Commands below require verification on the target server; Windows results must not be represented as Linux results. Use a normal user, Python 3.11 and adequate free space. No GPU/CUDA, VM, paid service or administrator operation is required by the application.

```sh
sh scripts/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
.venv/bin/python -m pytest --junitxml=reports/linux-test-results.xml
.venv/bin/python cli.py models
.venv/bin/python cli.py enhance --input samples/development_noisy.wav --output outputs/enhanced.wav --model rnnoise
.venv/bin/python cli.py benchmark --input samples/development_noisy.wav --model rnnoise --report reports/linux_benchmark
sh scripts/run.sh
```

Optional DeepFilterNet: `.venv/bin/python scripts/fetch_deepfilter.py`, which obtains the official x86_64 musl executable. Record and independently verify its hash during server acceptance; only the Windows hash was verified here. Other architectures need an appropriate official asset and their own compatibility verification. RNNoise's wheel has separate Linux x86_64/aarch64 builds; wheel availability alone is not a deployment test.

For offline provisioning, use an internet-connected machine with matching Python, platform and architecture to download pinned dependencies into a wheelhouse. Download pyrnnoise separately with `--no-deps`. Transfer only approved public assets using your own process. Install with `--no-index --find-links=<wheelhouse>`; install the RNNoise wheel with `--no-deps`. Save hashes and license notices. Inference makes no network requests. Do not expect a Windows wheelhouse to install on Linux.

```python
from audio_pipeline import AudioPipeline, PipelineConfig, clean_audio
clean_audio('input.wav', 'enhanced.wav', model='rnnoise', fail_safe=False)
pipeline = AudioPipeline(PipelineConfig(model='rnnoise', fail_safe=True))
with pipeline.create_session() as session:
    # Feed 160-byte / 10 ms little-endian PCM16 mono chunks from your backend.
    cleaned_pcm = session.process(chunk)
    tail = session.flush()  # once at EOS; forward it too
```

Insert the resulting telephone PCM before the existing ASR. Allocate a fresh session per caller. Preserve call ordering and implement backend backpressure. The current package processes audio; it contains no SIP/VoIP integration or deployment authorization. The maximum call duration is bounded by configuration; rotate sessions only at a deliberate call boundary, not every chunk.

Run Wilson's private evaluation locally using `docs/TESTING_GUIDE.md`. Production adoption, WER targets, multilingual preservation, echo handling, concurrency/load behavior and server resource limits remain acceptance work for Quantum Intelligence.
