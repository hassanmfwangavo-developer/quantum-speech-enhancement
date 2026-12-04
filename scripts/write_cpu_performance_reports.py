"""Update dated reports from complete paired measurements, without model edits."""
import csv,hashlib,json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/streaming_cpu_pass'
BASE='8a050c12a44ac591623ee0e395109407ef1fa6b4'
def load(name):return json.loads((R/name).read_text(encoding='utf-8'))
def write(path,text):(ROOT/path).write_text(text.strip()+'\n',encoding='utf-8')
def prefix(path,text):
    file=ROOT/path;old=file.read_text(encoding='utf-8');marker='<!-- CPU_PERFORMANCE_PASS_END -->'
    if marker in old:old=old.split(marker,1)[1].lstrip()
    write(path,text+'\n\n'+marker+'\n\n'+old)
def f(value):return 'Undefined' if value is None else f'{value:.3f}'
def trial(stage):return load(stage+'.json' if stage=='kernel_ablation_cleanup_error' else stage+'_paired.json')


def main():
    long=load('longer_confirmation_paired.json');short=load('selected_paired.json')
    profiles={name:load('paired_'+name+'_profile.json') for name in ('before','after')}
    preflight=load('current_checkpoint_preflight.json');wer=load('public_digits_streaming_wer.json');interface=load('interface_verification.json')
    assert profiles['before']['process_id']==profiles['after']['process_id']
    suite=ET.parse(R/'final-tests.xml').getroot()[0]
    assert suite.get('tests')=='155' and all(suite.get(key)=='0' for key in ('failures','errors','skipped'))
    old_tests=ET.parse(ROOT/'reports/model_optimization/final-tests.xml').getroot().iter('testcase')
    new_tests=ET.parse(R/'final-tests.xml').getroot().iter('testcase')
    assert {(x.get('classname'),x.get('name')) for x in old_tests}<={(x.get('classname'),x.get('name')) for x in new_tests}
    assert all(row['speedup']>1 for row in long['full_stream_pairs']) and long['summary']['paired_speedup_geomean']>=1.03
    source_sha=hashlib.sha256((ROOT/'audio_pipeline/denoisers/deepfilter_stream.py').read_bytes()).hexdigest()
    assert source_sha==long['candidate_source_sha256']==short['candidate_source_sha256']==profiles['after']['engine_source_sha256']
    assert all(row['pcm_max_abs_difference']==0 for run in (long,short) for row in run['full_stream_pairs'])
    assert short['stability']['before']['output_sha256']==short['stability']['after']['output_sha256']
    for row in short['causal_pairs']:
        assert row['versions']['before']['session']['latency']==row['versions']['after']['session']['latency']
        assert all(v['alignment']['verified'] and not v['session']['fallback'] for v in row['versions'].values())
    for name,state in short['stability'].items():
        shapes=[x['state']['recurrent_and_conv_states'] for x in state['snapshots']]
        assert all(x==shapes[0] for x in shapes) and state['output_samples']==480000
    before,after=long['summary']['before'],long['summary']['after'];gain=100*(long['summary']['paired_speedup_geomean']-1)
    decision={'date':'2026-12-04','baseline_commit':BASE,'candidate_source_sha256':source_sha,
        'retained':'GroupedFrameConv.forward batched matrix kernel only','rejected':'Preallocated mirrored spectrum ring, cached feature/state inputs and output-copy elision',
        'predeclared_confirmation_rule':'One final 10.7625-second full-stream confirmation; all three paired runs improve and geometric speedup >=3%; stop further tuning',
        'rule_met':True,'geometric_gain_pct':gain,'full_stream_before_x':before['full_stream_throughput_x'],
        'full_stream_after_x':after['full_stream_throughput_x'],'short_fixture_results_mixed':True,
        'five_x_met':False,'under_30_ms_met':False,'lookahead_changed':False,'checkpoint_changed':False,
        'all_145_existing_tests_preserved':True,'final_tests':dict(suite.attrib),'model_accepted':False}
    write('reports/streaming_cpu_pass/selection_decision.json',json.dumps(decision,indent=2))
    throughput='| Fixture / repeat | Order | Before full stream × | After full stream × | Paired speedup × | PCM difference |\n|---|---|---:|---:|---:|---:|\n'
    for label,run in [('2.691 s',short),('10.763 s',long)]:
        for row in run['full_stream_pairs']:
            throughput+=f"| {label} / {row['repeat']} | {' → '.join(row['order'])} | {f(row['versions']['before']['full_stream_throughput_x'])} | {f(row['versions']['after']['full_stream_throughput_x'])} | {f(row['speedup'])} | {row['pcm_max_abs_difference']} |\n"
    latency='| Version | Clock | Repeat | P50 ms | P95 ms | P99 ms | Max ms |\n|---|---|---:|---:|---:|---:|---:|\n'
    for row in short['causal_pairs']:
        for name in ('before','after'):
            v=row['versions'][name]['latency_from_sample_capture']
            latency+=f"| {name} | {'Paced' if row['paced'] else 'Controlled'} | {row['repeat']} | {f(v['p50_ms'])} | {f(v['p95_ms'])} | {f(v['p99_ms'])} | {f(v['max_ms'])} |\n"
    cmax=max(row['versions']['after']['latency_from_sample_capture']['max_ms'] for row in short['causal_pairs'] if not row['paced'])
    pmax=max(row['versions']['after']['latency_from_sample_capture']['max_ms'] for row in short['causal_pairs'] if row['paced'])
    component_table='| Component | Before µs / caller | After µs / caller |\n|---|---:|---:|\n'
    components=['resampling','preprocessing','stft','feature_normalization','grouped_convolution','recurrent','mask','deep_filter_and_mix','synthesis',
        'other_neural_graph','spectral_python_and_tensor_preparation','other_python_pipeline_and_output']
    for name in components:
        component_table+=f"| {name} | {f(profiles['before']['components'][name]['mean_us_per_caller_chunk'])} | {f(profiles['after']['components'][name]['mean_us_per_caller_chunk'])} |\n"
    trials='| Recorded trial | Before × | After × | Geometric change % | Interpretation |\n|---|---:|---:|---:|---|\n'
    stages=[('buffers','Original→buffer trial'),('buffers_bmm','Original→combined trial'),('combined_buffers_bmm','Combined full validation'),
        ('kernel_ablation_cleanup_error','Kernel ablation, cleanup failure'),('kernel_ablation_verified','Kernel isolated with common new buffers'),('buffer_ablation_verified','Buffers isolated with common new kernel'),
        ('selected','Selected kernel, short validation'),('longer_confirmation','Selected kernel, final longer confirmation')]
    for stage,label in stages:
        run=trial(stage);z=run['summary'];note='Retained criterion passed' if stage=='longer_confirmation' else 'Buffer trial rejected' if stage=='buffer_ablation_verified' else 'Harness cleanup failed; successful rerun retained' if stage=='kernel_ablation_cleanup_error' else 'Mixed short result retained in evidence' if stage=='selected' else 'Diagnostic trial; not final acceptance'
        trials+=f"| {label} | {f(z['before']['full_stream_throughput_x'])} | {f(z['after']['full_stream_throughput_x'])} | {f(100*(z['paired_speedup_geomean']-1))} | {note} |\n"
    with (R/'all_throughput_pairs.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.writer(file);writer.writerow(['trial','seconds','repeat','order','before_x','after_x','paired_speedup','pcm_max_difference'])
        for stage,_ in stages:
            run=trial(stage)
            for row in run['full_stream_pairs']:writer.writerow([stage,run['input']['seconds'],row['repeat'],'/'.join(row['order']),row['versions']['before']['full_stream_throughput_x'],row['versions']['after']['full_stream_throughput_x'],row['speedup'],row['pcm_max_abs_difference']])
    with (R/'all_causal_repeats.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.writer(file);writer.writerow(['trial','version','paced','repeat','p50_ms','p95_ms','p99_ms','max_ms','including_eos_max_ms'])
        for stage in ('combined_buffers_bmm','selected'):
            for row in load(stage+'_paired.json')['causal_pairs']:
                for name,value in row['versions'].items():
                    dist=value['latency_from_sample_capture'];writer.writerow([stage,name,row['paced'],row['repeat'],dist['p50_ms'],dist['p95_ms'],dist['p99_ms'],dist['max_ms'],value['latency_including_eos']['max_ms']])
    stability=short['stability']['after'];rss=[row['rss_bytes'] for row in stability['snapshots']]
    api_bench=json.loads((ROOT/'handoff/frontend/cpu_performance/benchmark.json').read_text(encoding='utf-8'))
    api_latency=api_bench['causal_latency']['latency_from_sample_capture']
    report=f'''# Focused streaming CPU performance pass — December 4, 2026

## Outcome and retained change

Retained only the batched-matrix grouped-convolution kernel in `audio_pipeline/denoisers/deepfilter_stream.py`. It expresses the same float32 convolution using unchanged parameters, without a separate broadcast-product/reduction or einsum dispatch. All other model, buffer, recurrent-state, resampling, lookahead, session and latency logic remains byte-equivalent to `8a050c1`. Original ft_v1 checkpoint/configuration are unchanged, all 25 starting commits are preserved, and all 145 original test cases remain present and passing. No dependency, system installation, GPU training, ONNX export, remote push or official-QI access occurred.

The final predeclared longer confirmation measured **{f(before['full_stream_throughput_x'])}× → {f(after['full_stream_throughput_x'])}×**, **{gain:.2f}% geometric paired gain**, with all three pairs improving. It used a continuous 10.7625-second stream (four repetitions of the public fixture), still 80 samples / 160 PCM16 bytes per caller. This is full end-to-end session processing plus flush; model initialization, ASR and post-run statistics are excluded and separately recorded. **5× remains unmet.** The historical 2.603× result is retained as historical evidence, not treated as a same-conditions baseline for today's numbers.

Short-fixture results were mixed and sometimes reversed the apparent gain. The selected kernel's short validation averaged {f(short['summary']['before']['full_stream_throughput_x'])}× before versus {f(short['summary']['after']['full_stream_throughput_x'])}× after. Those unfavorable observations are retained. This is a modest context-dependent optimization, not an unconditional speed or latency guarantee. The focused pass stops here; no favorable subset replaces the full record.

## Paired methodology and every selected-version throughput repeat

Same process, Windows Python 3.11.9, PyTorch 2.7.1+cpu, one verified logical CPU (core 0), one intra/inter-op thread, OMP/OpenBLAS/MKL/Rayon thread environment 1, identical PCM/model/configuration and alternating before/after order. The before implementation is extracted directly from immutable `{BASE}` into ignored storage, without switching branches or resetting the checkout. Warm complete streams are excluded from measurements. Background operating-system load and CPU frequency are not controlled; no power/registry/timer settings were changed. Longer confirmation was chosen and its ≥3%/three-positive-pairs criterion declared before observing that result.

{throughput}

All full-stream output pairs above were byte-identical PCM16. Per-call service distributions, initialization, CPU affinity, exact input hashes and complete metadata are in the paired JSON files. No native-frame or batched whole-file rate is substituted for these full-stream numbers.

## Before/after component profiling

{component_table}

These are **instrumented diagnostic microseconds per 10 ms caller**, baseline then candidate in the same process, with identical input/settings and C++ profiler scopes retained inside the actual one-frame TorchScript graph. Twenty warmup calls and EOS are excluded; 250 caller calls contain 249 native/neural frames due to the partial final chunk. Scope instrumentation, additional operator events and compiler barriers affect cost, so these timings identify work and are not latency/throughput acceptance evidence. Residual Python rows include tensor preparation, validation, copies, mixing, output handling and instrumentation, not pure interpreter instruction time. Parent neural/spectral totals are stored separately and must not be added again to this non-overlapping table.

The dominant remaining costs are recurrent matrix operations, grouped convolution, and other neural operators such as dense convolution/grouped linear/activation execution. STFT, normalization, synthesis and resampling are smaller. Operator counts/self-times are included without truncation in `paired_before_profile.json` and `paired_after_profile.json`. Full-stream uninstrumented comparisons decide retention; changes in unchanged component timings must not be attributed to an invented algorithmic improvement.

## Allocation investigation and rejected changes

The original implementation stacks five complex spectra (19,240 bytes) for each neural call, creates temporary feature tensors and a state tuple, and copies spectra/output for ownership. A prototype tested a mirrored fixed ring, cached tensor views, cached explicit state tuples, `astype(copy=False)`, removal of an unused target copy, and elimination of redundant analysis/synthesis/output copies. Its 38,480-byte mirror traded fixed storage for fewer per-frame allocations and passed correctness tests.

However, the isolated buffer ablation regressed by about 2.4% geometrically under the same new matrix kernel. It was removed. Original copying, chronological deque history and state handling are preserved; output ownership has an additional real-model regression test. No temporal-cache aliasing, manual GRU rewrite, reduced precision, quantization or extra compilation dependency was introduced. Existing TorchScript freezing/constant folding remains. The retained kernel uses the original trained float32 parameters directly.

{trials}

Rejected source is preserved as `rejected_buffer_candidate.py.txt`; it is evidence, never imported by the production pipeline. All diagnostic JSON and complete pair CSV remain available. An early kernel-ablation run finished measurements but failed affinity restoration because a local variable was shadowed; the harness was fixed and the successful verified rerun is reported. Its initial data are retained under `kernel_ablation_cleanup_error.json` rather than silently treated as a clean run.

## Causal latency: every selected-version repeat

{latency}

Candidate observed maxima: **{f(cmax)} ms controlled / {f(pmax)} ms paced**. All alignments verified, no fallback occurred, and before/after latency metadata are identical. Scheduler excursions remain visible. The prior 62.772 ms outlier and original 47.360/52.945 ms dedicated maxima remain historical; they are not substituted for this pass's worse observations. Complete raw events, service percentiles, first-output timestamps and EOS distributions are in `selected_paired.json`. `all_causal_repeats.csv` additionally includes every before/after causal repeat of the earlier combined candidate.

Supplier algorithmic latency stays **40 ms**. The existing 30 ms waveform alignment plus 2.5 ms FIR group delay and up to 10 ms frame collection gives the unchanged **42.5 ms pre-compute pipeline estimate**. No lookahead or timing field was changed. Strict under 30 ms fails regardless of the modest execution gain. Wilson's model-only versus complete-pipeline interpretation remains pending; no acceptance threshold is redefined.

## Numerical equivalence, memory and stability

Current checkpoint preflight measured native spectral maximum error {preflight['native_equivalence']['spectral_max_absolute_error']:.12g} and waveform maximum error **{preflight['native_equivalence']['waveform_max_absolute_error']:.12g}**, below 8e-9. The oracle is the unmodified batch model using the same original weights/configuration, including finite-file padding and EOS. Current LA2 and config-only LA0 passed strict native tests. Config-only LA0 is not trained Run B or quality acceptance.

Each implementation also processed 60 seconds of actual neural streaming. Candidate elapsed time including flush and bounded diagnostics: {f(stability['processing_seconds_excluding_load'])} s, {f(stability['full_stream_throughput_x'])}×. It returned exactly 480,000 samples; output SHA256 matched the baseline. Spectral history stayed at five frames; convolution/GRU shapes were unchanged at 100, 1,000, 3,000 and 6,000 frames; timing history stayed bounded. Candidate sampled RSS was {rss} bytes, flat in these samples. The benchmark process holds both implementations/graphs, so this is not per-model memory, total parent-plus-file-worker memory, OS peak or an indefinite stability guarantee. No thermal sensor claim is made.

## Actual regression, API and development-workflow verification

**155 tests passed, zero failures/errors/skips**, including all 145 original cases, in {float(suite.get('time')):.2f} seconds. Ten new cases cover grouped math including dilation/stride, output ownership, strict native equivalence, language/corpus weighting, clean safety, data hash freezing and official-data rejection. Existing session isolation/reset/partial flush, all RNNoise/ONNX/file profiles and FastAPI tests remain passing. Existing test files/assertions and dependency manifests were not modified. Both main and isolated `pip check` passed.

After tightening rejection of official/non-JSON manifest paths before file access, the three development guard/scoring cases were rerun successfully (seven unrelated cases deselected in that focused run); this is separate from the complete 155-case suite.

Actual localhost HTTP/CLI checks passed: readiness, enhancement, metrics, benchmark and byte-identical 8 kHz mono PCM16 output. Fresh captures are under `handoff/frontend/cpu_performance`. File-worker reuse/recovery remains verified separately; its warm rate is not used as streaming performance. Initial regression launches were interrupted because the sandbox blocked Windows asyncio's localhost socket; a localhost-only testing permission resolved the setup issue. No Internet download/upload or remote Git action was performed.

The separate server-internal controlled benchmark reported P50/P95/P99/max {f(api_latency['p50_ms'])}/{f(api_latency['p95_ms'])}/{f(api_latency['p99_ms'])}/{f(api_latency['max_ms'])} ms. This is an additional unpaired API verification run, excludes HTTP transport latency, and was not used for optimization selection.

The new development workflow was exercised with real existing local CPU ASR and actual 10 ms streaming on the approved public digits while Python network entrypoints were denied. Literal noisy WER was 0% raw and enhanced, so relative gain is undefined. Literal clean WER was 100% on both sides (three reference words each), giving 0 pp delta; no alternate number normalization replaces those scores. This validates execution/scoring plumbing only. Swahili and mixed speech, representative preservation, annotated details and listening remain pending. No new FLEURS optimization or official-QI use occurred.

## Run B readiness, sim_v1/dev and remaining blockers

`docs/RUN_B_ACCEPTANCE_PROCEDURE.md` supplies immutable bundle intake, strict native and PCM preflight, identical-bundle paired commands and the frozen development evaluation procedure. `scripts/accept_streaming_checkpoint.py` executes actual CPU integration checks while keeping model acceptance false. Existing future-manifest tests prove compatible checkpoint substitution through the same API, but the real trained Run B checkpoint and supplier sequential vectors are unavailable. No GPU training or ONNX export was duplicated.

`scripts/evaluate_streaming_development.py` imports the supplier's actual `sim_v1/dev/meta.csv` only after an explicit local path is supplied, freezes references/languages/audio/model/config/ASR hashes, then scores raw and genuinely streamed clean/noisy audio by language and combined corpus counts. It has no official-evaluation mode. It rejects official declarations/paths, changed files, missing real references and non-10-ms/non-neural/fallback settings. Aggregate output omits transcripts, hypotheses, IDs and private paths.

The local sim_v1/dev path, production ASR/baseline/latency-scope clarification, trained Run B/ONNX artifacts, representative Swahili/mixed/soft speech, business annotations/listening and artifact rights remain blockers. Keep the five final QI clips locked. Freeze development selection and all identities first, then evaluate the final selected candidate on QI once. No final candidate has been selected for QI in this pass.

## Reproduction

```powershell
$py = 'work/model-optimization/venv/Scripts/python.exe'
& $py scripts/profile_streaming_cpu.py --paired --label new_profile
& $py scripts/benchmark_cpu_pair.py --label new_short
& $py scripts/benchmark_cpu_pair.py --screen --fixture-repetitions 4 --label new_confirmation
& $py -m pytest tests tests_rescue tests_optimization -q
& $py scripts/accept_streaming_checkpoint.py --model-directory models/experiments/ft_v1_la2 --output work/new-preflight.json
```

Use unique labels; measurement files are not overwritten. To reproduce rejected-buffer ablations, explicitly pass the trusted frozen source via `--candidate-source reports/streaming_cpu_pass/rejected_buffer_candidate.py.txt`, then `--buffers-only-baseline` or `--original-buffers-baseline` with `--screen`. They never change production source. The paired benchmark extracts the immutable baseline locally; no remote fetch or branch reset is needed. Use the Run B procedure for actual future supplier artifacts and private data. Do not rerun historical report generators over this latest dated update.
'''
    write('reports/CPU_PERFORMANCE_OPTIMIZATION_REPORT.md',report)
    headline=f'''## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved {f(before['full_stream_throughput_x'])}× → {f(after['full_stream_throughput_x'])}× ({gain:.2f}% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are {f(cmax)} ms controlled and {f(pmax)} ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.'''
    paths=['README.md','FINAL_IMPLEMENTATION_REPORT.md','DEVELOPER_PRESENTATION_GUIDE.md','reports/MODEL_OPTIMIZATION_REPORT.md',
        'reports/MODEL_COMPARISON_REPORT.md','reports/LATENCY_VERIFICATION_REPORT.md','reports/WER_EVALUATION_REPORT.md',
        'reports/MODEL_ACCEPTANCE_REPORT.md','docs/STATEFUL_STREAMING_GUIDE.md','docs/KNOWN_LIMITATIONS.md','docs/DEVELOPER_PRESENTATION_GUIDE.md']
    for path in paths:
        link='CPU_PERFORMANCE_OPTIMIZATION_REPORT.md' if path.startswith('reports/') else '../reports/CPU_PERFORMANCE_OPTIMIZATION_REPORT.md' if path.startswith('docs/') else 'reports/CPU_PERFORMANCE_OPTIMIZATION_REPORT.md'
        prefix(path,headline+f'\n\n[Full CPU report]({link}).')
    print(json.dumps({'report_generated':True,'tests':155,'gain_pct':gain,'targets_met':False,'retained_source_sha256':source_sha},indent=2))


if __name__=='__main__':main()
