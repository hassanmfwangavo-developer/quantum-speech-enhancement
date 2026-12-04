# CPU benchmark: deepfilter_ft_v1_streaming

Duration: 2.691 s. File throughput: 2.28x; RTF 0.4388. Sustained stream throughput: 2.60x.

Streaming call P95: 5.368 ms. Fixed signal delay plus maximum frame accumulation: 42.50 ms before compute. Estimate with P95 compute: 47.868 ms; this is not a hard bound.

Observed controlled-arrival live output maximum: 62.771999999999935 ms. Criterion: Maximum observed live output availability minus source sample capture completion <30 ms. Target classification: Not achieved, for this finite run only. Correlation verification: True.

Warmup excluded; one-core affinity verified when supported; 10ms PCM calls. File initialization, sustained streaming and native frame inference reported separately. Controlled sample/chunk arrival timestamps plus measured serialized service time establish causal output availability; empirical maximum is not a hard guarantee. No device/network/load scheduling validation.
