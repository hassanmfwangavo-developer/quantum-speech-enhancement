# Testing and independent evaluation

On Windows run `scripts/test.ps1`. On Linux run `.venv/bin/python -m pytest --junitxml=reports/linux-test-results.xml`. Tests are deliberately separated by markers:

```powershell
.venv\Scripts\python -m pytest -m 'not neural and not performance'
.venv\Scripts\python -m pytest -m neural
.venv\Scripts\python -m pytest -m mock
.venv\Scripts\python -m pytest -m performance
```

Neural tests use actual local RNNoise and DeepFilterNet assets and fail if unavailable; they do not turn a missing engine into a successful mock test. DeepFilterNet is optional for deployment, so install its asset explicitly before running the complete neural suite. `mock` tests inject delayed/failing engines or a fake ONNX runtime and prove contract behavior only, not model compatibility. Performance tests are short; no sustained stress workload is included.

`python scripts/verify_demo.py` rebuilds public before/after WAVs, verifies native RNNoise correlation delay, benchmarks RNNoise, records DeepFilterNet file throughput and produces waveform/spectrogram JSON. It uses only three English digit recordings and synthetic noise. Do not interpret it as a Swahili or startup ASR evaluation.

Run `python cli.py benchmark --input samples/development_noisy.wav --model rnnoise --report reports/local_benchmark`. Each controlled run is at most 5 s, 1–3 repeats. CPU affinity is set and verified where supported, then restored. Environment thread limits are set by CLI/scripts. JSON includes source-derived model/resampler delay and frame accumulation separately from measured per-call compute; CSV includes the calls. Sampled RSS is not an OS high-water mark and no temperature measurement is performed.

Run `python cli.py evaluate --input samples/development_rnnoise.wav --reference samples/development_clean.wav` only with aligned references. SNR compares absolute waveform error; SI-SDR fits scale and is labeled separately. No amplitude decrease or cleaner spectrogram constitutes proof of intelligibility. Delay alignment can be inspected with excitation correlation; perceptual/ASR preservation still needs real speech.

For hypothesis-only WER, provide a private JSON list of `{reference, raw_hypothesis, enhanced_hypothesis}` and run `python cli.py wer --pairs <private-file>`. WER uses corpus error sums/reference words, Unicode casefold, punctuation-to-space and whitespace tokenization. It preserves Swahili/English words and numbers without translation or digit spelling. Code switching needs human-reviewed references and a fixed ASR/decoding configuration.

Wilson's private evaluation script accepts a private JSON list. Each entry has `reference`, `split` (`noisy_test` or `clean_safety`), and either paired hypotheses or an `audio` path relative to the manifest with a local ASR model. Optional `key_details`, `raw_details`, `enhanced_details` are dictionaries of startup-defined fields. Details are compared exactly after the same normalization; no hallucinated labels or substring matching. Do not place real examples in this repository.

```powershell
.venv\Scripts\python scripts/evaluate_private.py --manifest <PRIVATE_MANIFEST> --output <PRIVATE_AGGREGATES_JSON> --confirm-authorized
# Optional proxy ASR inference, using only existing model assets:
.venv\Scripts\python scripts/evaluate_private.py --manifest <PRIVATE_MANIFEST> --asr-model-dir <LOCAL_CTRANSLATE2_MODEL> --language sw --output <PRIVATE_AGGREGATES_JSON> --confirm-authorized
```

Run these commands on authorized private infrastructure. The script prints no references/hypotheses and writes aggregate metrics only. Faster-Whisper is optional, CPU int8 with one thread, `local_files_only=True`, fixed beam=5, temperature=0, VAD disabled for both raw/enhanced clips. With omitted language, per-clip detection can bias mixed-language comparisons; record this choice. A local Whisper result is a proxy until Quantum's production ASR is used.

Freeze configuration before the independent final set. Report noisy WER relative change, clean WER degradation in percentage points, and key-detail accuracy change in percentage points. For baseline WER=0, relative improvement is undefined/null. Missing clean/detail subsets yield null, never a fabricated zero. Final success targets and adoption remain pending until Wilson supplies authorized aggregate results.
