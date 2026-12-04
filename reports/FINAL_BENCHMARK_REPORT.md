## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All 145 tests passed. Full stream throughput is 2.603×; dedicated controlled/paced maxima are 47.360/52.945 ms, with a separate 62.772 ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide](../docs/STATEFUL_STREAMING_GUIDE.md) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# Final CPU, latency and audio benchmark

Measured 2026-11-28. Primary machine-readable evidence: [paired JSON](final/paired_benchmark.json), [every causal event](final/paired_causal_events.csv), [filter/mix experiments](final/experiments.json). Historical reports are preserved. Source snapshots are loaded read-only from Git; the current implementation has the same neural/filter architecture plus direct-input validation. The observed timing differences are not evidence of a new Phase 3 neural speed optimization.

Windows 10.0.26200, Python 3.11.9, AMD 64 Family 25 Model 80 Stepping 0, six physical/twelve logical CPU s, about 16 GB RAM. CPU affinity verified[0]; OMP/OpenBLAS/MKL/Rayon each 1. Affinity restricts one logical CPU, not an exclusively reserved physical core. Same 2.690625 s/21,525 sample FSDD English-digit synthetic-noise fixture, same pinned RNNoise DLL,480 native samples/10 ms,20 ms measured native waveform delay,2.5 ms combined FIR group delay, wet 0.8,0 dB gain,40 Hz high-pass. One warmup per implementation and three alternating-order repeats. File includes initialization; streaming/model-only excludes it.

## Historical measurements — different run dates

| Evidence | File xRT | Stream xRT | Latency scope |
|---|---:|---:|---|
| Phase 1 original | 5.1304 | Not the same sustained method |34.5844 ms structural+P95 estimate, not actual paced acceptance |
| Phase 2 final | 7.4627 | 7.8209 |Controlled 10 ms max 34.1075 ms; paced max 35.5234 ms |
| Phase 3 final | 7.5622 | 7.6496 |Controlled 10 ms max 35.6732 ms; paced max 46.0968 ms |

Do not attribute cross-time hardware, background load, initialization path or scheduling variation solely to code changes. Phase 2 intermediate evidence is retained too. The higher final paced maximum is reported, not discarded or replaced with a favorable rerun.

## Same final-run snapshots

Phase 1 source 0f7ca635688934eb97bcedd70787f1019e6ebfc7; Phase 2 source 1652dadbcd4a0c9ccf9d6a00f7eed2bff3c4341d; Phase 3 current source. Legacy adapters use the explicit native-path compatibility branch because the provider package is absent. This affects initialization comparisons.

| Snapshot | File xRT | File RTF | Sustained stream xRT | Stream RTF | Model-adapter mean ms | Sampled RSS max bytes |
|---|---:|---:|---:|---:|---:|---:|
|phase 1|6.039517|0.165576|6.047597|0.165355|0.867447|100220928|
|phase 2|6.638069|0.150646|6.452812|0.154971|0.847043|100225024|
|phase 3|7.562153|0.132237|7.649621|0.130725|0.959198|100229120|

Model-only means include the adapter conversion/native call/output conversion, not a pure C-kernel timer. Final model-only mean is not improved over the snapshots. RSS is sampled between workloads, not a true high-water mark or proof of all native allocation limits. No hardware temperature measurement was taken.

| Final service distribution | P50 ms | P95 ms | P99 ms | Observed max ms |
|---|---:|---:|---:|---:|
|Native frame in stream|0.929100|1.380050|2.281560|4.252100|
|Model adapter only|0.869300|1.533465|1.958213|2.427600|

## Causal output availability

Capture completes for source sample i at(i+1)/8000 s. Caller chunks become available at their final source sample; output becomes available at the process call return. Controlled replay serializes measured service onto scheduled arrivals. Paced mode uses actual wall-clock returns and retains scheduler lateness. File output trimming restores alignment/duration and never subtracts waiting time from availability. Source-chunk-ready distributions, initialization, EOS and per-call distributions remain in JSON. EOS is reported separately from live maxima.

| Final mode | Caller ms | Structural model+FIR+batching ms | Call P50/P95/P99 ms | Capture P50 ms | P95 ms | P99 ms | Live max ms | Alignment | Strict 30 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
|controlled|2.5|32.5|0.115/1.238/1.523|28.574|33.079|33.494|34.735|verified|Not achieved|
|controlled|5|32.5|1.002/1.760/2.492|28.803|33.310|33.940|36.776|verified|Not achieved|
|controlled|10|32.5|1.202/1.847/2.330|28.733|33.239|33.764|35.673|verified|Not achieved|
|controlled|20|42.5|2.173/2.932/3.200|34.656|43.690|44.526|45.961|verified|Not achieved|
|paced|10|32.5|1.652/2.245/5.684|29.730|34.281|37.206|46.097|verified|Not achieved|

**Strict<30 ms: Not achieved. One-core>=5 x file and streaming: achieved on this finite workload.** No percentile or observed maximum is a hard guarantee. Device/network/acoustic delay is outside the software method.20 ms caller chunks add extra batching. Arbitrary partitions and real server load require their own measurements.

## Audio and bounded candidate tests

Final RNNoise output is byte/sample equivalent to Phase 2 (maximum float difference 0.0). The original Phase 1-vs-Phase 2 one-LSB difference remains historical evidence. All tested neural outputs preserve 21,525 samples/2.690625 s and have 0 clipping rate, with no fallback.

| Engine / wet / input gain | Clean active RMS change dB | Noisy aligned SNR dB | Noisy SI-SDR dB | Noise-only RMS suppression dB |
|---|---:|---:|---:|---:|
|rnnoise /0.8 /1.0|-0.2141|8.4262|7.7733|14.3415|
|rnnoise /0.8 /0.1|-0.1323|8.7327|8.1099|14.4008|
|rnnoise /0.5 /1.0|-0.1686|7.9852|7.3296|6.4753|
|rnnoise /0.5 /0.1|-0.1146|8.0468|7.4582|6.4900|
|deepfilter /0.8 /1.0|-0.8746|9.2791|10.2298|14.4598|
|deepfilter /0.8 /0.1|-5.4655|6.3546|6.8873|14.4722|
|deepfilter /0.5 /1.0|-0.5767|8.7842|8.2137|6.5104|
|deepfilter /0.5 /0.1|-3.3721|7.6023|7.0481|6.5134|

Active mask is |clean|>0.01×gain. Gain 0.1 is synthetic low volume, not actual soft speaking. The noise-only test uses the known synthetic residual; speech/noise are processed separately for that diagnostic. Lower wet preserves more level but reduces measured suppression. Keep default 0.8; use optional 0.5 only as an explicit development condition pending representative validation. No listening-panel, ASR, multilingual or official word-preservation result is claimed.

Shorter 61/37 tap filters reduce least stopband rejection 43.64→16.75/11.48 dB and increase passband loss 0.053→1.37/2.70 dB. Full-length minimum phase retains magnitude rejection but changes phase/group delay and isolated aligned roundtrip SNR 47.54→19.11 dB. All isolated candidates preserve count/partition continuity. The production 121 tap linear-phase design remains. Details, exact model identities/rights and candidate decisions: [final investigation](final/LATENCY_AND_LICENSING.md).

Reproduce on already-provisioned CPU assets: `python scripts/final_benchmark.py`; filter/mix checks: `python scripts/final_experiments.py`. Both are short and one-core. Archive received final evidence before rerunning; do not overwrite historical Phase 1/2 files.
