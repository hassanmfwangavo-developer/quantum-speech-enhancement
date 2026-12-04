## December 4 update

Keep the five QI final clips separate and locked; never use them in this recording kit. Approved public FLEURS diagnostics now exist, but natural mixed speech, real soft speech and representative WER acceptance are still pending. The templates below remain a consented development collection guide, not authentic recordings or transcripts.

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

## Final collection and import procedure

File naming: `<language>_<anonymous-speaker>_<normal|soft>_<slow|normal|fast>_<take>.wav`, for example `sw_s01_soft_slow_001.wav`. No real names, phone numbers or customer IDs in paths. Use the existing invented prompt sheet; add fictional digits/amounts/places where needed, and have a fluent reviewer check natural code switching. Record 5–12 s at a consistent mouth distance without clipping; retain the recorder's original PCM file. Do not auto-normalize quiet speech into loud speech before testing preservation.

Clean/noisy procedure: first record quiet clean speech with consent. To create **sample-aligned** noisy development audio, add separately licensed/consented environmental noise to that same waveform and record noise level/seed/provenance. A second spoken take in a noisy room is an unpaired recording; it cannot be used as an aligned clean reference for SNR/SI-SDR. Capture actual soft speaking and different rates separately. Do not record bystanders or replay private calls. Do not replace the real transcript with the prompt if the speaker deviated.

Keep originals, original recorder metadata, private consent records, actual listened-to transcripts and fixed development splits. Copy `metadata.example.csv` and `import.example.json` into ignored `data/local_development/`; fill every record, set consent/verification true only after real permission and listening. The older descriptive `manifest.example.json` documents collection fields; `import.example.json` is the executable importer schema.

```powershell
.\.venv\Scripts\python.exe scripts/import_recordings.py --manifest data/local_development/import.json --destination data/local_development/imported --confirm-authorized
```

Supported conversion: integer PCM 8/16/24/32 WAV, mono/stereo,8/16/48 kHz, <=60 s and <=8 MB per file. The importer downmixes/resamples and writes mono 8 kHz PCM 16. It preserves a byte-identical original, source/output hashes, actual transcript and validation metadata per accepted ID; it never overwrites an existing record. Reports use row numbers/counts without transcripts/paths. Malformed, escaping, unconsented, unverified or official-split records are rejected. An exit code 2 means rejected records or an invalid manifest; review the private report. Originals are untouched. Files and reports stay ignored and local.

After import, freeze a representative selection and compare original, RNNoise and DeepFilterNet outputs at identical settings. Review normal/soft and Sw/en/mixed speech independently, including actual important details. Use real reference transcripts and the paired evaluator when hypotheses exist. Do not choose settings from the locked official set. Representative multilingual preservation and WER remain pending until this collection actually exists.
