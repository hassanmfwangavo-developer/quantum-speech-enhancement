"""Generate dated handoff reports from completed, inspectable local evidence."""
import csv,json,hashlib,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
R=ROOT/'reports/model_optimization'
from evaluation.optimization_acceptance import assess
from evaluation.supplier_model import CONFIG_SHA256,CHECKPOINT_SHA256,sha

def load(name):return json.loads((R/name).read_text(encoding='utf-8'))
def write(path,text):
    target=ROOT/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text.strip()+'\n',encoding='utf-8')
def fmt(value):return 'Pending' if value is None else f'{value:.3f}'
def prefix(path,text):
    target=ROOT/path;old=target.read_text(encoding='utf-8');marker='<!-- CURRENT_STATEFUL_UPDATE_END -->'
    if marker in old:old=old.split(marker,1)[1].lstrip()
    write(path,text+'\n\n'+marker+'\n\n'+old)


def main():
    f=load('fleurs_results.json');s=load('streaming_verification.json');n=load('native_streaming_equivalence.json')
    p=load('safe_cpu_probe.json');d=load('experiments.json');e=load('dependency_environment.json')
    interface=load('streaming_interface_verification.json');baseline=load('existing_baselines.json')
    assert f['completed'] and len(f['rows'])==144 and len(d['rows'])==69
    suite=ET.parse(R/'final-tests.xml').getroot()[0];assert all(suite.get(k)=='0' for k in ('failures','errors','skipped'))
    tests=int(suite.get('tests'));b=s['controlled_benchmark'];eager=load('eager_streaming_verification.json')['controlled_benchmark']
    controlled=s['causal_repeats'][:3];paced=s['causal_repeats'][3:]
    cmax=max(x['latency_from_sample_capture']['max_ms'] for x in controlled)
    pmax=max(x['latency_from_sample_capture']['max_ms'] for x in paced)
    native_error=max(x['native_waveform_max_absolute_error'] for x in n['results'])
    held=f['heldout_summary'];raw=held['raw']['combined'];ft=held['ft_v1_la2_atten10']['combined']
    assert sha(ROOT/'models/ft_v1/config.ini')==CONFIG_SHA256
    assert sha(ROOT/'models/ft_v1/checkpoints/model_126.ckpt.best')==CHECKPOINT_SHA256
    timing_rows='| Run | Clock | P50 ms | P95 ms | P99 ms | Max ms |\n|---|---|---:|---:|---:|---:|\n'
    for row in s['causal_repeats']:
        dist=row['latency_from_sample_capture'];timing_rows+=f"| {row['repeat']} | {'Paced' if row in paced else 'Controlled'} | {fmt(dist['p50_ms'])} | {fmt(dist['p95_ms'])} | {fmt(dist['p99_ms'])} | {fmt(dist['max_ms'])} |\n"
    def recognition_table(condition):
        text='| Profile | Swahili WER % | English WER % | Combined WER % | Relative reduction vs raw % | Combined CER % | Word errors / reference words |\n|---|---:|---:|---:|---:|---:|---|\n'
        for name,v in held.items():
            z=v['combined'][condition];rw=raw[condition]['wer_pct'];rel=100*(rw-z['wer_pct'])/rw
            errors=round(z['wer_pct']*z['reference_words']/100)
            text+=f"| {name} | {fmt(v['sw'][condition]['wer_pct'])} | {fmt(v['en'][condition]['wer_pct'])} | {fmt(z['wer_pct'])} | {fmt(rel)} | {fmt(z['cer_pct'])} | {errors} / {z['reference_words']} |\n"
        return text
    performance='| Profile | Heldout noisy file throughput × | Mean SNR dB | Mean SI-SDR dB | Clean WER delta pp | Max clipping fraction |\n|---|---:|---:|---:|---:|---:|\n'
    for name,v in held.items():
        z=v['combined']['noisy'];clean=v['combined']['clean']
        performance+=f"| {name} | {fmt(z['throughput_x'])} | {fmt(z['mean_snr_db'])} | {fmt(z['mean_si_sdr_db'])} | {fmt(clean['wer_pct']-raw['clean']['wer_pct'])} | {z['max_clipping_rate']} |\n"
    attenuation='| Digit profile | SNR dB | SI-SDR dB | Literal WER % | STOI |\n|---|---:|---:|---:|---:|\n'
    for row in d['rows']:
        if row['condition']=='noisy' and row['system'].startswith('ft_v1_la2'):
            attenuation+=f"| {row['system']} | {fmt(row['metrics']['snr_db'])} | {fmt(row['metrics']['si_sdr_db'])} | {fmt(row.get('recognition',{}).get('wer_pct'))} | {fmt(row.get('stoi'))} |\n"
    scope='These are preliminary development diagnostics, not representative multilingual acceptance or Quantum final evaluation. No official QI recording was accessed or used for tuning.'
    blockers='''1. Supplier `sim_v1/dev` local path and manifest are unavailable. Metadata-only Drive searches for `sim_v1` and related `sim` folders returned no accessible matches; no dataset was downloaded or guessed.
2. Wilson must confirm the production ASR, whether the official comparator is raw audio or original DeepFilterNet3, and whether 30 ms applies to the model or complete pipeline. Original acceptance thresholds remain unchanged.
3. Claverfred owns zero-lookahead Run B and ONNX export. No competing GPU training or ONNX job was launched. A trained low-latency checkpoint and supplier sequential vectors remain pending.
4. Representative Swahili/English/code-switching transcripts, actual soft speech, business-detail annotations and fluent listening review are unavailable. New streaming-path WER has not been measured on representative data; file-diagnostic scores are not assigned to it.
5. Exact ft_v1 training-data/model redistribution and commercial-use declarations, plus existing RNNoise weight-rights issues, need owner review. No model binary is distributed.
6. Linux, production server load, live telephone/device transport, authentication and production ASR integration remain unverified. No OS temperature sensor guarantee or hard real-time bound is claimed.'''
    write('reports/WER_EVALUATION_REPORT.md',f'''# WER evaluation — December 4, 2026

{scope}

## Data and reproducibility

The approved public-digit diagnostic completed 69 profile/condition comparisons. Its three concatenated FSDD digits (one speaker, reference `zero one two`, 2.690625 seconds) cannot establish multilingual quality. Raw noisy WER was 0%; a relative reduction is undefined. Literal word normalization treats `0 1 2` differently from spoken-word spelling. The original literal WER is retained; separately labeled post-hoc digit-equivalent scores are diagnostic only and never used for acceptance. All three clips were explored; no untouched digit holdout is claimed.

The separately approved Google FLEURS diagnostic completed 144 comparisons: nine predeclared profiles × eight clips × clean/noisy conditions. Four Swahili and four English clips, 3,790,544 bytes total, were kept outside Git. First two published eligible clips per language formed development tune; the next two formed heldout development. The split was frozen before recognition, is utterance-disjoint, and is not demonstrated speaker-disjoint. The tune split has 65 reference words; heldout has only 39 words across four utterances (21 Swahili, 18 English). This is read speech, with no natural mixed-language or telephone/business coverage.

Publisher: Google FLEURS, Conneau et al. (2022), CC BY 4.0, [dataset card](https://huggingface.co/datasets/google/fleurs), pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Exact clip hashes and attribution are in `model_optimization/fleurs_provenance.json`. Full public references/hypotheses remain in ignored local work; recordings are excluded from Git and delivery. The existing recording guide and transcript templates are in `data/recording_kit` for future consented mixed-language collection.

Every system received identical 8 kHz mono arrays and a fixed per-clip traffic-noise realization at 5 dB. Baseline pipelines retain their native PCM conversion; supplier diagnostics use its float32 file interface. ASR was identical across systems: pinned multilingual faster-whisper small, CPU/int8, one thread/worker, beam 5, no VAD, no previous-text conditioning, supplier default temperature fallback, and the published language per clip. ASR artifacts and hashes are in `model_optimization/asr_artifacts.json`. This ASR is not confirmed as Quantum's production recognizer. Claverfred's approximately 87% clean-Swahili WER is supplier-reported, not reproduced or substituted for our measured population.

WER is uncapped corpus (substitutions + deletions + insertions) / reference words, not an average of per-clip WERs. Combined WER sums counts across languages. Relative improvement is (raw WER − candidate WER) / raw WER. CER and keyword proxies are additional diagnostics, not replacements for WER or annotated business accuracy.

## Heldout noisy speech

{recognition_table('noisy')}

## Heldout clean speech

{recognition_table('clean')}

## Selection and interpretation

The frozen tune contender was `adaptive_quiet_only`, tied with ft_v1 LA2 attenuation 12 at 52.308% tune WER; raw was also 52.308%. A deterministic name tie-break is not evidence of a uniquely stronger model. On heldout speech that contender produced no noisy-WER gain and worsened clean WER by 5.128 pp. It is not selected for deployment.

Modern RNNoise was the best observed heldout diagnostic: 46.154% versus raw 51.282%, a 10% relative reduction. Legacy RNNoise achieved 5%. Neither reaches the unchanged 20% target, and choosing after inspecting this tiny heldout set does not create an independent acceptance result. Current ft_v1 LA2 attenuation 10 achieved 51.282%, giving 0% relative reduction against raw. Original DF3 was also 51.282%; that separate comparator gives the same 0% for ft_v1 on these four utterances, not confirmation of Wilson's intended baseline.

File throughput, signal preservation, complete counts and per-clip outcomes are in `model_optimization/fleurs_results.json` and `multilingual_counts.csv`. Keyword token recall is a proxy; a 15 pp improvement in business-detail accuracy is pending real annotations. No subjective listening claim is made. The new causal streaming path has native numerical equivalence evidence, but its resampling/preprocessing differs from this file diagnostic: streaming WER remains pending suitable development data.
''')
    write('reports/MODEL_COMPARISON_REPORT.md',f'''# Model comparison — December 4, 2026

{scope}

## Preliminary heldout recognition and signal results

{recognition_table('noisy')}

{performance}

Throughput in this table is the measured file-service scope recorded per row: existing baseline pipeline initialization is included; supplied models were preloaded and timed separately. It is not steady live-stream throughput or end-to-end ASR throughput. No raw bypass service rate was measured. Preserve these distinctions when comparing costs.

## Digits attenuation sweep

{attenuation}

LA2 attenuation 12 had the highest diagnostic digit SNR (9.885 dB), closely followed by attenuation 10 (9.832 dB). This is not a WER-based or representative production selection. Unrestricted enhancement is attenuation `None` or 0; raw bypass is separate. Configuration-only LA1 and LA0 copies used identical checkpoint bytes and showed digit SNR 0.118 and 1.488 dB, with 10/20 ms residual lag. They are not properly trained low-lookahead models and were not adopted. The combined adaptive ablation reduced digit noisy SNR to about 3.317 dB; quiet-only remained a preliminary contender and then failed heldout clean-WER safety.

## Current infrastructure decision

Keep modern RNNoise as the default and preserve all existing RNNoise profiles. The new explicit `deepfilter_ft_v1_streaming` profile implements genuine stateful current-model inference for integration development. It is not selected as an accepted quality/latency replacement. Its full one-core sustained rate is {fmt(b['sustained_stream_throughput_x'])}×; the eager reference was {fmt(eager['sustained_stream_throughput_x'])}×. The original supplier preloaded file model measured {fmt(p['variants']['la2']['steady_file_x'])}×, and the cached file worker measured {fmt(interface['file_worker']['warm_throughput_x'])}× warm; these are distinct execution modes.

Use `sim_v1/dev` for the next parameter selection. Preserve original ft_v1, coordinate Claverfred's Run B/ONNX artifacts, freeze a final candidate only after development selection, and evaluate the five locked QI clips once. No final candidate has been frozen for that evaluation.
''')
    write('reports/LATENCY_VERIFICATION_REPORT.md',f'''# Latency verification — December 4, 2026

## Measured streaming result

The current ft_v1 profile is genuinely stateful and CPU-only. It does not meet strictly under 30 ms or the 5× one-core full-stream requirement. Tests use 10 ms telephone caller chunks (80 samples / 160 PCM16 bytes), native 48 kHz/480-sample hops, one verified logical CPU and one PyTorch thread. Current supplier weights retain their two-frame lookahead.

| Quantity | Measured result | Scope |
|---|---:|---|
| Full sustained stream throughput | {fmt(b['sustained_stream_throughput_x'])}× | Three finite repeats; load excluded; session processing and flush included |
| Eager reference sustained stream | {fmt(eager['sustained_stream_throughput_x'])}× | Retained first implementation evidence |
| Full file pipeline throughput | {fmt(b['throughput_x'])}× | Initialization included; ASR excluded |
| Mean native inference adapter | {fmt(b['inference_frame_ms_mean'])} ms | One 10 ms native frame |
| Stream-call P95 / max service | {fmt(b['stream_call']['p95_ms'])} / {fmt(b['stream_call']['max_ms'])} ms | Execution only, not causal latency |
| Three controlled repeats maximum | {fmt(cmax)} ms | Source capture completion to process return |
| Three paced repeats maximum | {fmt(pmax)} ms | Absolute scheduled arrivals, actual wall clock |
| Separate benchmark causal maximum | {fmt(b['causal_latency']['latency_from_sample_capture']['max_ms'])} ms | Outlier retained, not replaced by dedicated repeats |

{timing_rows}

The 30-second synthetic persistent stream processed in {fmt(s['bounded_30_second_stream']['processing_seconds_excluding_load'])} s, excluding load/flush, emitted exactly 240,000 samples after flush, and retained the same state shapes at 100/1,000/3,000 frames. Sampled process RSS was {[x['rss_bytes'] for x in s['bounded_30_second_stream']['sampled_rss']]} bytes. This is sampled RSS, not OS peak, total parent-plus-file-worker memory, an indefinite-duration bound, or speech-quality evidence.

## Honest delay accounting

Supplier-reported algorithmic latency remains **40 ms**: 20 ms analysis window plus 20 ms feature lookahead. The streaming alignment ring removes a **30 ms waveform lag** (10 ms STFT overlap plus 20 ms retained lookahead) only after waiting for frames. These are different quantities; waveform trimming does not remove causal waiting. Adding the existing two FIR legs contributes 2.5 ms. With one 10 ms frame/caller interval, the pipeline structural estimate is **42.5 ms before compute**, so current ft_v1 cannot satisfy the original under-30-ms pipeline threshold.

No acceptance threshold was changed. Wilson's model-only versus full-pipeline clarification is pending. P50/P95/P99, observed maxima, startup and EOS are separate fields. The controlled clock serializes measured service onto capture timestamps; paced tests use absolute deadlines. No network, audio-device, production load, operating-system deadline or hard worst-case guarantee is claimed.

## CPU optimization and reference equivalence

Float32 vectorized grouped convolution/linear operations and a pure explicit-state TorchScript step reduce dispatch overhead. No quantization, training, checkpoint modification or ONNX export was performed. Native output matches official unmodified batch inference; maximum waveform error across current LA2 and config-only LA0 checks was {native_error:.12g}. The LA0 check proves interface/scheduling compatibility, not Run B training or quality acceptance. Native oracle setup preserves the supplier's ERB minimum-band configuration; an initial mismatched test-oracle configuration was corrected, not compensated with a waveform shift.

Cached file service is separate: cold {fmt(interface['file_worker']['cold_seconds'])} s, warm {fmt(interface['file_worker']['warm_seconds'])} s, warm {fmt(interface['file_worker']['warm_throughput_x'])}× for 2.690625 s. Actual reuse, forced-exit recovery and identical output passed. This weight cache is not a streaming implementation.

Fresh legacy RNNoise controlled maxima were 23.244/23.208/23.150 ms, while paced repeats were 56.327/26.550/36.251 ms. The current paced maximum fails under 30 ms; the historical November 28 success is not a present unconditional guarantee. Existing raw evidence remains in `model_optimization/existing_baselines.json`.

Reproduce using `scripts/benchmark_supplier_stream.py`, `scripts/compare_streaming_backends.py` and `scripts/verify_stateful_native.py`. Machine results include every repeat, initialization, percentiles, EOS, alignment and bounded-state snapshots. Actual REST benchmark capture is additionally in `handoff/frontend/stateful_streaming/benchmark.json`.
''')
    candidate={'causal_max_ms':max(cmax,pmax,b['causal_latency']['latency_from_sample_capture']['max_ms']),
        'single_core_throughput_x':b['sustained_stream_throughput_x'],'actual_neural_inference_verified':True,'genuine_streaming':True,
        'one_core_verified':True,'offline_verified':True,'cpu_only_verified':True,'telephone_format_verified':True,'exact_duration_verified':True,
        'representative_heldout_verified':False}
    acceptance={'current_ft_v1_streaming':assess(candidate,{}),'diagnostic_file_profiles':{}}
    for name,v in held.items():
        if name=='raw':continue
        z=v['combined'];candidate_file={'wer_pct':z['noisy']['wer_pct'],'clean_wer_pct':z['clean']['wer_pct'],
            'single_core_throughput_x':z['noisy']['throughput_x'],'actual_neural_inference_verified':True,
            'genuine_streaming':name in ('rnnoise','rnnoise_legacy'),'representative_heldout_verified':False,'languages_verified':['sw','en']}
        acceptance['diagnostic_file_profiles'][name]=assess(candidate_file,{'wer_pct':raw['noisy']['wer_pct'],'clean_wer_pct':raw['clean']['wer_pct']})
    assert not acceptance['current_ft_v1_streaming']['accepted'] and not any(v['accepted'] for v in acceptance['diagnostic_file_profiles'].values())
    write('reports/model_optimization/acceptance.json',json.dumps(acceptance,indent=2,allow_nan=False))
    write('reports/MODEL_ACCEPTANCE_REPORT.md',f'''# Model acceptance — December 4, 2026

**No candidate is fully accepted.** Genuine current-ft_v1 CPU streaming is implemented and verified. Latency and full-stream throughput fail the original targets; representative recognition, business-detail safety, rights and final QI evaluation remain pending. `model_optimization/acceptance.json` records the unchanged strict gates without treating missing evidence as success.

| Requirement | Current evidence | Status |
|---|---|---|
| Actual CPU neural inference | Restricted strict checkpoint load and actual incremental output | Verified |
| Persistent streaming state | STFT/ISTFT, three GRUs, convolutions, normalization, DF history and FIR phase | Verified |
| Isolated sessions / exact flush | Real CPU regression cases, including short/partial/irregular chunks | Verified |
| Strictly under 30 ms | {fmt(cmax)} ms dedicated controlled max; {fmt(pmax)} ms paced; separate benchmark outlier retained | Failed |
| At least 5× one-core full stream | {fmt(b['sustained_stream_throughput_x'])}× | Failed |
| At least 20% relative WER reduction | Best observed tiny heldout diagnostic is modern RNNoise at 10%; current ft_v1 file gives 0% | Not achieved; representative evaluation pending |
| Clean WER increase at most 1 pp | Fixed LA2 attenuation 10 file diagnostic: 0 pp combined; frozen adaptive contender: +5.128 pp | Preliminary only; adaptive rejected |
| At least 15 pp business-detail gain | Token recall proxy only, no annotated business labels | Pending |
| Swahili, English and natural mixed speech | Eight public read-speech clips, no mixed speech | Pending representative acceptance |
| No official tuning / one final evaluation | Five final QI clips not accessed; final configuration not selected | Boundary preserved; final evaluation pending |
| Model/data commercial rights | Fine-tuned provenance declaration and RNNoise weight clarification outstanding | Pending |

{blockers}

The original raw-WER relative-reduction gate, clean-speech guard and other requirements remain in force. Comparisons against original DF3 are explicitly separate; neither the supplier's reported Whisper difficulty nor a tiny public diagnostic changes the acceptance population or threshold. Freeze all identities and evaluation settings before the single final QI evaluation. Do not run final clips now to fill missing development evidence.
''')
    write('reports/MODEL_OPTIMIZATION_REPORT.md',f'''# Model optimization and streaming implementation — December 4, 2026

## Outcome and revised priority

Implemented genuine current-ft_v1 streaming with 10 ms callers on `feature/model-streaming-optimization`. Preserved the original model and all pre-existing work. The branch was created from `7957dad8705b4a6a55128110cd294bca9d1e1a02` with all 23 prior commits and existing uncommitted experiments carried forward. No reset, discard, supplier-branch modification, remote fetch, merge or push was performed for this update. Local delivery commit identities are recorded separately after commit creation to avoid a self-referential report.

The active priority is CPU streaming infrastructure. Claverfred owns zero-lookahead GPU Run B and ONNX export. No competing training/export job ran. Earlier optional WER-aware training/notebook preparations are preserved under `experiments` as inactive coordination material, not completed training; guarded dry-run/static checks do not establish a full Colab run or visual validation.

## Original assets and safe execution

| Asset | SHA256 |
|---|---|
| Original ft_v1 config.ini | `{CONFIG_SHA256}` |
| Original model_126.ckpt.best | `{CHECKPOINT_SHA256}` |

Both original hashes remain unchanged. The checkpoint contains 133 tensors / 2,167,969 values; the instantiated model has 2,135,484 parameters. Loading uses patched CPU PyTorch {e['versions']['torch']}, `weights_only=True`, CPU map location and a complete strict state dictionary. There is no unrestricted pickle retry, GPU package, model upload or official-audio use. Supplier source is extracted byte-for-byte from local revision `979f505426141ac60fca9138f305f91a63159237`, with manifest hashes and attribution.

## Streaming implementation evidence

The adapter retains analysis/synthesis overlap, GRU hidden state, temporal-convolution context, normalization means and five-frame deep-filter context. It honors current feature/DF lookahead rather than forcing it to zero. The existing causal FIR resamplers retain phase/history per session. Reset and EOS flushing are explicit; bounded state replaces growing replay. One-frame TorchScript has explicit temporal tensor inputs/outputs; immutable graphs may be shared while caller states remain isolated. Float32 vectorized grouped operations improve full stream throughput from {fmt(eager['sustained_stream_throughput_x'])}× to {fmt(b['sustained_stream_throughput_x'])}× without changing checkpoint bytes.

Native oracle maximum waveform error: {native_error:.12g}. Actual CLI and localhost HTTP enhancement/benchmark, output format, byte equality and offline inference passed. Full regression: **{tests} passed, 0 failed/errors/skipped**, with two warnings (`audioop` deprecation and torchaudio metadata import). The new source, machine evidence and reproducible commands are linked from `docs/STATEFUL_STREAMING_GUIDE.md`. Current delay/throughput still fail acceptance; see `LATENCY_VERIFICATION_REPORT.md`.

## Completed authorized diagnostics

Completed the 69-row public-digit attenuation/lookahead/adaptive comparison and 144-row bounded FLEURS comparison. The raw digit baseline has zero noisy WER; digit spelling variation is reported separately without replacing literal WER. FLEURS uses real publisher transcripts, deterministic noise and identical ASR settings, with language-specific and combined results. The strongest observed tiny heldout result was modern RNNoise, 10% relative WER reduction, below 20%. No current ft_v1 quality replacement or official final candidate is selected. New streaming WER remains pending representative development data.

Runtime/ASR artifact bodies totaled 780,191,782 bytes within the approved 900 MB plan; small source lookups were additional bounded metadata/source reads. Separately approved FLEURS clips totaled 3,790,544 bytes under 10 MB. No Common Voice archive, `sim_v1` dataset, official QI recording or additional model was downloaded. Downloaded recordings, ASR/model binaries, environments and temporary audio stay outside Git and delivery. Attributed small FSDD-derived previews remain under `samples` with their existing CC BY-SA manifest.

## Dependencies and compatibility

The main environment remains unchanged and both main/isolated `pip check` passed. Isolated Python 3.11.9 uses PyTorch/torchaudio 2.7.1+cpu, DeepFilterNet/DeepFilterLib 0.5.6, NumPy 1.26.4, SciPy 1.14.1, faster-whisper 1.2.1, CTranslate2 4.9.1 and ORT 1.32.0. Exact tested pins are in `requirements-model-optimization.txt`; installed metadata is recorded in `model_optimization/dependency_environment.json`. DeepFilterLib 0.5.6 wheel availability constrains the tested Python/platform combination. The pinned old DF import emits a torchaudio warning but actual inference works. `audioop` prevents assuming Python 3.13 support. Main requirements intentionally do not add heavy PyTorch; an unprepared main runtime reports the streaming profile unavailable.

Current `.pth` reuse is local convenience, not a portable environment. A clean machine needs a fresh isolated environment, platform-compatible CPU wheels, approved original assets and pinned supplier source. No Linux execution, PESQ binary/compiler setup, unrestricted dependency security clearance or production resource guarantee is claimed.

## Remaining blockers and responsibilities

{blockers}

Further speech-dependent optimization uses `sim_v1/dev` after access is established. Preserve the original acceptance requirements. Keep final QI clips locked until development selection and all configuration/ASR identities are frozen. The December 8 handoff prioritizes a working reusable streaming API with honest limits.
''')
    write('reports/DATASET_OPTIONS.md','''# Development dataset options — December 4, 2026

Reuse approved local material first. Supplier `sim_v1/dev` is the designated next optimization source, but no local path is known and connected Drive metadata searches returned no accessible match. No supplier dataset was downloaded. Supply a local manifest/path or accessible folder link before a bounded access/download plan; never guess a path.

The completed eight-clip Google FLEURS diagnostic uses real transcripts and CC BY 4.0 attribution; audio stays outside Git. It has no natural code switching and does not establish representative acceptance. Its role is preliminary diagnostic, not a replacement for `sim_v1/dev`.

Supplier `training/data/download.py`, `build_manifest.py`, simulation YAML and notebook preparation were inspected without running their dataset download cells. Their bulk corpus preparation is unsuitable for an unapproved small download. Transcript drafts or recording prompts must not become ground truth without listening review.

Common Voice publisher cards list [Swahili scripted speech 27.0](https://mozilladatacollective.com/datasets/cmu5sgles002zo1071nphgtby) at approximately 20.89 GB and [English 27.0](https://mozilladatacollective.com/datasets/cmu5jplf300nwmh07iqvk9leo) at 88.43 GB. Both are too large for this task. Prefer a genuinely authorized existing local copy or a publisher-supported small subset with validated `sentence` references; freeze clips/speakers/splits before model selection. The cards state CC0 plus additional access conditions; do not rehost/re-share dataset copies or infer unrestricted redistribution from the license label. No Common Voice archive was downloaded.

The [Swahili Spontaneous 5.0 listing](https://mozilladatacollective.com/datasets/cmu5m0d8l00remh07n4t18drh) (approximately 6.36 MB, one speaker, ten clips) has zero transcribed clips and is unsuitable for WER. The [Southern American English 26.0 listing](https://mozilladatacollective.com/datasets/cmryvrc6i014vo90786kriix5) (approximately 32.34 MB, 1,175 validated clips) has transcripts but narrow accent coverage and is beyond current dataset approval. Neither was downloaded. Request a specific bounded approval before any additional dataset download.

Use the existing `data/recording_kit` prompts, consent guide, transcript CSV and manifest templates for natural Swahili–English code switching and actual soft speech. Store consent/private identities separately, use anonymous speaker IDs, transcribe what was actually spoken, and freeze speaker-disjoint development/validation where feasible. Keep the five official QI final clips in their separate locked evaluation role, never as recording-kit development material.
''')
    # Preserve the pre-implementation review, explicitly superseding its status.
    old=R/'streaming_contract_review.json';historical=R/'pre_streaming_contract_review.json'
    if old.exists() and not historical.exists():historical.write_bytes(old.read_bytes())
    write('reports/model_optimization/streaming_contract_review.json',json.dumps({'date':'2026-12-04','genuine_supplier_streaming_verified':True,
        'profile':'deepfilter_ft_v1_streaming','evidence':['native_streaming_equivalence.json','streaming-tests.xml','streaming_verification.json','streaming_interface_verification.json'],
        'previous_review':'pre_streaming_contract_review.json','onnx_export_status':'Not performed; coordinate with Claverfred',
        'native_waveform_error_max':native_error,'accepted':False},indent=2))
    with (R/'multilingual_counts.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.writer(file);writer.writerow(['split','profile','language','condition','errors','reference_words','wer_pct','cer_pct'])
        for key in ('tune_summary','heldout_summary'):
            for name,v in f[key].items():
                for lang,z in v.items():
                    for condition,values in z.items():
                        writer.writerow([key.replace('_summary',''),name,lang,condition,round(values['wer_pct']*values['reference_words']/100),values['reference_words'],values['wer_pct'],values['cer_pct']])
    prefix('FINAL_IMPLEMENTATION_REPORT.md',f'''# Current implementation report — December 4, 2026

Current working branch: `feature/model-streaming-optimization`, preserving all 23 starting commits and prior experiments. Added genuine current-ft_v1 CPU streaming with 10 ms callers, bounded persistent STFT/GRU/convolution/normalization/deep-filter state, existing stateful resampling, exact-duration flush, isolated sessions and a future-checkpoint bundle interface. Original ft_v1 hashes and existing RNNoise profiles are preserved; no remote Git operation or competing GPU training/ONNX export ran.

**{tests} tests passed.** Actual CLI/HTTP, offline inference, byte-identical output, worker reuse/recovery and current-model/native batch equivalence passed. Full stream throughput improved {fmt(eager['sustained_stream_throughput_x'])}× → {fmt(b['sustained_stream_throughput_x'])}×. Dedicated controlled/paced maxima were {fmt(cmax)}/{fmt(pmax)} ms; a separate benchmark outlier of {fmt(b['causal_latency']['latency_from_sample_capture']['max_ms'])} ms is retained. The current model keeps supplier-reported 40 ms algorithmic latency. Under-30-ms and 5× streaming requirements are **not met**.

Completed authorized public-digit and eight-clip FLEURS diagnostics. Best observed tiny heldout WER reduction was modern RNNoise at 10%, below 20%; representative/code-switching/business and new streaming-path WER remain pending. Five final QI clips were not accessed. `sim_v1/dev` local access, Wilson's ASR/baseline/latency clarification, supplier Run B/ONNX and exact rights declarations remain blockers.

Current authoritative detail: [optimization](reports/MODEL_OPTIMIZATION_REPORT.md), [comparison](reports/MODEL_COMPARISON_REPORT.md), [latency](reports/LATENCY_VERIFICATION_REPORT.md), [WER](reports/WER_EVALUATION_REPORT.md), [acceptance](reports/MODEL_ACCEPTANCE_REPORT.md), [integration](docs/STATEFUL_STREAMING_GUIDE.md), [December 8 presentation](DEVELOPER_PRESENTATION_GUIDE.md). Historical phase statements below apply to their dated runs and are superseded by this update.''')
    for path in ('README.md','docs/KNOWN_LIMITATIONS.md','docs/THIRD_PARTY_LICENSES.md','docs/MODEL_LICENSING_REVIEW.md','docs/API_INTEGRATION_GUIDE.md','handoff/model/README.md','handoff/frontend/README.md','handoff/README.md','models/README.md','reports/FINAL_ACCEPTANCE_REPORT.md','reports/FINAL_BENCHMARK_REPORT.md'):
        link='../docs/STATEFUL_STREAMING_GUIDE.md' if path.startswith(('reports/','models/','handoff/README')) else 'STATEFUL_STREAMING_GUIDE.md' if path.startswith('docs/') else '../../docs/STATEFUL_STREAMING_GUIDE.md' if path.startswith('handoff/') else 'docs/STATEFUL_STREAMING_GUIDE.md'
        prefix(path,f'''## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All {tests} tests passed. Full stream throughput is {fmt(b['sustained_stream_throughput_x'])}×; dedicated controlled/paced maxima are {fmt(cmax)}/{fmt(pmax)} ms, with a separate {fmt(b['causal_latency']['latency_from_sample_capture']['max_ms'])} ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide]({link}) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.''')
    prefix('docs/DEVELOPER_PRESENTATION_GUIDE.md','''# Current presentation — December 8, 2026

Use the updated [developer presentation guide](../DEVELOPER_PRESENTATION_GUIDE.md) for the final presentation. It covers current ft_v1 stateful inference, 145 tests, measured performance failures, preliminary FLEURS diagnostics and pending owner decisions. The earlier presentation text below is preserved as historical material.''')
    print(json.dumps({'reports_generated':True,'tests':tests,'original_assets_unchanged':True,'accepted':False},indent=2))


if __name__=='__main__':main()
