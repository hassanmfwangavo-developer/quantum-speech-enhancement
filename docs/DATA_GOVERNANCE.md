## Current boundary — December 4, 2026

The five Quantum final clips remain locked and were not accessed. Use supplier sim_v1/dev for future optimization once its local path is available. The approved eight-clip public FLEURS diagnostic is preliminary; recordings and transcripts remain outside Git. See [current evaluation](../reports/WER_EVALUATION_REPORT.md) and [acceptance](../reports/MODEL_ACCEPTANCE_REPORT.md). Earlier collection-size statements below are historical.

# Data governance

The only bundled authentic speech is three English spoken-digit recordings by Jackson from Free Spoken Digit Dataset v1.0.10. License: CC BY-SA 4.0. Source URLs, sizes and SHA256 are recorded in `samples/manifest.json`; the upstream README is preserved. These upstream training-split examples are used here only as development checks, never for training. No claim of representative telephone conversations or Swahili evaluation is made.

`development_clean.wav` is a concatenation with inserted silence; `development_noisy.wav` adds explicitly synthetic shaped noise with seed and SNR recorded by the generation script. Enhanced derivatives retain CC BY-SA. Synthetic traffic/crowd/wind are mathematical approximations, not real environmental recordings or generated human voices. Tests may use tones and random arrays only as signal-processing fixtures.

Claverfred owns training preparation independently. No Common Voice, MUSAN or DNS dataset has been downloaded. No model training/fine-tuning is performed. Future public data requires source, license, consent where needed, intended use, language, sample rate, transcript availability, privacy classification and split in its manifest.

Quantum's 50–200 consented clips are independent evaluation only. Keep them under private infrastructure, outside public source control and this ChatGPT account. Do not use them for training, augmentation, tuning, repeated model selection, external uploads or public demos. If a distinct validation subset is authorized, document that split and preserve an untouched final test set. Freeze model/configuration before final testing.

Real customer recordings remain on Quantum Intelligence's servers. Wilson can run `scripts/evaluate_private.py` there against local ASR assets or startup-supplied paired hypotheses. It exports aggregate scores, not transcripts or recordings. Files it creates during local ASR enhancement are confined to a temporary directory and cleaned on completion. Crash-safe deletion, encrypted disk and access controls remain the private operator's responsibility.

`.gitignore` excludes private dataset directories, audio outside the authorized samples directory, model caches, virtual environment, secrets, temporary outputs and work files. Before each commit review `git diff --cached --name-only`; before sharing inspect `git ls-files`. Do not rely solely on ignore patterns to classify arbitrary user data. API results exist in bounded expiring memory; framework upload spools may temporarily use disk and are closed immediately. Neither uploads nor transcripts should be logged. No private audio, transcripts or credentials have been supplied for this implementation.

## Phase 2 development-data status

No local multilingual recordings were available and no new authentic public clips were acquired. The FLEURS publisher card was reviewed (CC BY 4.0), but individual Swahili/English row/preview requests returned HTTP 500/501; no large archive/shard was downloaded to bypass that blocker. Mixed-language/soft-speech/conversational preservation and WER remain pending.

`data/recording_kit/` contains invented prompts and blank reference/manifest templates only. Actual recordings, reviewed transcripts, consent and local comparisons belong under ignored `data/local_development/` or other approved private storage. `data/consented/` and `data/official_evaluation/` are also ignored. The official Quantum set must never be used for this development workflow, optimization, training or fine-tuning.

Phase 2 audio examples are modified derivatives of the already licensed public digit fixture, with separate `samples/phase2_manifest.json`. Synthetic low-volume processing is not an authentic soft-speaking recording. No private audio/transcripts were received, uploaded or included in Git/source delivery.
