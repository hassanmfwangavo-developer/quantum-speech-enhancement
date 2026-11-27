# Multilingual/development evaluation status

**Multilingual speech preservation, conversational/clean WER and startup recognition acceptance remain pending.** The user confirmed no local development recordings are available and authorized independent work without waiting. No new authentic Swahili, mixed-language or full-sentence English recordings were obtained. The existing dataset is three FSDD English digit clips, not representative conversational speech.

Small public-source investigation: [Google FLEURS publisher card](https://huggingface.co/datasets/google/fleurs) identifies Swahili/English and CC BY 4.0. Bounded individual requests to `datasets-server.huggingface.co/rows` for `sw_ke`/`en_us`, train offset=0 length=2, returned HTTP 500; `first-rows` returned HTTP 501. No full archive/parquet shard, dataset framework or ASR model was downloaded to bypass the failure. Mixed Swahili-English recordings with verified references were not available from inspected material. No transcripts or authentic speech were invented.

The existing public English fixture was processed with both actual neural engines. All outputs are 8 kHz mono PCM16, 21,525 samples, 2.690625 s; clipping rate is zero. Noise is the existing explicitly synthetic 5 dB traffic-like mixture. No real environmental-noise recording was obtained. Paired aligned RNNoise SNR is 8.4262 dB and SI-SDR 7.7733 dB; original paired values differ only at numerical precision. Current DeepFilterNet/noisy results and exact stats are in `audio_quality.json`.

## Additional descriptive clean/low-volume checks

The same actual clean public digits were processed normally and after a known 0.1 gain (-20 dB). The latter is synthetic low volume, **not a real soft-speaking recording**. Reference-active samples are selected using `abs(clean) > 0.01 * gain`; output/input RMS on those aligned positions gives the level-change column. It does not isolate phonemes, define VAD truth, or establish recognition preservation.

| Condition | Engine | Reference-active RMS change dB | Aligned SNR dB | SI-SDR dB | Clipping rate |
|---|---|---:|---:|---:|---:|
| clean | rnnoise | -0.2141 | 13.0545 | 12.8346 | 0.0 |
| clean | deepfilter | -0.8746 | 15.1337 | 16.1504 | 0.0 |
| synthetic_low_volume | rnnoise | -0.1323 | 13.3176 | 13.1204 | 0.0 |
| synthetic_low_volume | deepfilter | -5.4655 | 4.1654 | 3.9716 | 0.0 |

DeepFilterNet's approximately **-5.47 dB** change in the low-volume condition is a genuine level finding requiring representative review; it is not proof of word loss. RNNoise changed that condition by about -0.13 dB, also not a multilingual safety guarantee. No listening panel, actual listening judgment, ASR/WER, real names/phone/amount/location annotation score or startup business metric was produced. A cleaner waveform or better SNR cannot supply those missing results.

Updated public noisy derivatives: `samples/phase2_rnnoise.wav` / `phase2_deepfilter.wav`, with CC BY-SA attribution/transformation manifest. Original examples/evidence remain preserved. No speech was replaced/generated with an LLM.

## Consented development recording kit

`data/recording_kit/README.md`, `prompts.csv`, `transcripts.example.csv`, `manifest.example.json` provide a private folder layout, consent/provenance requirements, invented practice sentences covering Swahili/English/mixed speech and blank transcript fields. These are recording prompts/templates only; references must be human-reviewed from actual recordings. Include soft/normal speech, several rates, fictional names/numbers/amounts/locations and natural code switching; use anonymous speaker IDs and document permission. Actual files/consent/transcripts belong under ignored `data/local_development/`, never public Git/chat.

Quantum's official 50–200 clips remain locked independent evaluation on authorized infrastructure. They were not accessed or used for training, fine-tuning, development, optimization or model selection. Wilson's local aggregate evaluator remains available once real references/hypotheses and authorized ASR inputs exist. No official adoption decision is claimed.
