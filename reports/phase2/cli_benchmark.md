# CPU benchmark: rnnoise

Duration: 2.691 s. File throughput: 7.84x; RTF 0.1276. Sustained stream throughput: 9.11x.

Streaming call P95: 1.290 ms. Fixed signal delay plus maximum frame accumulation: 32.50 ms before compute. Estimate with P95 compute: 33.790 ms; this is not a hard bound.

Observed controlled-arrival live output maximum: 34.58590001286939 ms. Criterion: Maximum observed live output availability minus source sample capture completion <30 ms. Target classification: Not achieved, for this finite run only. Correlation verification: True.

Warmup excluded; one-core affinity verified when supported; 10ms PCM calls. File initialization, sustained streaming and native frame inference reported separately. Controlled sample/chunk arrival timestamps plus measured serialized service time establish causal output availability; empirical maximum is not a hard guarantee. No device/network/load scheduling validation.
