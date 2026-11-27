# Consented local development recording kit

No recordings or authentic transcripts are included in this kit. The prompt sheet contains invented practice text, never observations of an actual speaker. It is not a speech evaluation dataset until people consent, record and human reviewers transcribe what they actually said. Do not copy a prompt into the reference transcript without listening to the resulting recording.

Create the following **ignored**, private local folders. Keep consent documents and any speaker contact information outside this repository. Use anonymous speaker IDs, not telephone numbers or customer names.

```text
data/local_development/
  audio/
    sw/       # complete Swahili sentences, a few 5–12 s WAVs
    en/       # complete English sentences
    mixed/    # natural Swahili-English code switching
  transcripts.csv
  consent_register.json  # speaker ID and permission scope; no public export
  manifest.json
  comparisons/           # raw, RNNoise, DeepFilterNet outputs
```

Record roughly 9–12 short utterances across 2–3 consenting adult speakers if feasible. Cover normal/soft speaking, normal/slow/faster rates, fictional names, fictional numbers/amounts and locations. Ask speakers to use natural local phrasing, including their own code switching; have a fluent Swahili reviewer check the prompts and transcripts. A volume-reduced normal recording is a synthetic low-volume condition, not authentic soft speech. No payment, training or large dataset download is needed.

Use an available recorder that saves uncompressed PCM WAV, preferably mono at 8, 16 or 48 kHz. Avoid lossy conversion chains. Transfer files locally, then use `cli.py enhance --convert` when 16/48 kHz conversion is needed. Record in a quiet setting for an aligned clean reference. Optional environmental recordings require their own consent/license and provenance; do not capture bystanders' private conversations. Synthetic noise remains a separate labeled degradation.

Each speaker must understand the development purpose, intended private listening/processing, storage/deletion arrangements, whether redistribution is allowed, and that they can decline. Do not infer a public license from consent to internal testing. Store the actual permission record privately. Do not upload consented recordings or transcripts to this chat/account, Git, or external ASR services.

Copy `transcripts.example.csv` and `manifest.example.json` into the ignored folder. Record actual language, speaker ID, speaking rate/condition, sample rate, source/license/consent, split and SHA256. Review transcripts word for word, preserving code switching; annotate actual spoken names, numbers and locations separately. Keep development/validation splits fixed before comparing model settings.

Quantum Intelligence's official 50–200 clips belong to a different, locked independent evaluation set on its authorized infrastructure. Never move them into this development kit or use them for training, fine-tuning, augmentation, optimization, model selection or repeated tuning. No such recordings were accessed during Phase 2.

Multilingual preservation, clean-speech WER and startup recognition targets remain pending. Once suitable authorized data and local ASR/hypotheses exist, use the private aggregate evaluator from `docs/TESTING_GUIDE.md`. Signal scores or a tiny prompt set alone cannot establish language safety.
