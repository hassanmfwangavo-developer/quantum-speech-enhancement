# Reproduce the isolated legacy development DLL

This is a Windows AMD64/Python3.11-only verified recipe. Runtime inference needs no compiler or network. `rnnoise_legacy` is development-only; source BSD3 does not settle exact embedded-weight commercial or redistribution rights. Do not distribute the DLL or weight source without owner clearance. Default remains modernRNNoise.

The session's user approved official portableZig0.15.2 (92,614,574bytes) in ignored work. The recipe never installs/downloads a compiler, changesPATH/registry, runs admin tasks or invokes remoteGit. Other users should approve tool use under their local policy. Obtain the ZIP only from [publisher](https://ziglang.org/download/0.15.2/zig-x86_64-windows-0.15.2.zip), check SHA256`3a0ed1e8799a2f8ce2a6e6290a9ff22e6906f8227865911fb7ddedc3cc14cb0c`, extract under `work/latency-rescue/compiler/`. Do not obtain model/compiler assets from an unverified mirror. The script rechecks archive/executable, exact source hashes and output identity before allowing provisioning.

From project root, with installed project dependencies andpsutil:

```powershell
.\.venv\Scripts\python.exe scripts/build_legacy_rnnoise.py --zig-directory work/latency-rescue/compiler/zig-x86_64-windows-0.15.2 --zig-archive work/latency-rescue/compiler/zig-0.15.2.zip --fetch-source --approved-local-tool-use
.\.venv\Scripts\python.exe scripts/provision_legacy_rnnoise.py --binary work/latency-rescue/reproduced-build/rnnoise_legacy.dll
.\.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output work/legacy-preview.wav --model rnnoise_legacy
```

`--fetch-source` is a separate explicit HTTPS action for22manifest-listed source/header/notice/build files from exactXiph commit2938bcf94a2fe3f850df542f5de3996905059c97, not a remote Git operation. Every size/SHA256/GitblobSHA1 is checked before saving; removing this flag uses existing offline files. Compiled sevenCfiles and all included headers remain unchanged. Source/output paths must be child directories of ignored `work/`. Compiler originalZIP remains available for verification even offline. The directory must be extracted from that exact ZIP; modifications fail the expected output hash.

Recipe uses standaloneClang/LLD entrypoints inside Zig, avoiding this host's failing normal C wrapper. Sequential one-core compile/link typically2.8s here with15s per-child cap; archive/source integrity checks take additional time. `-fno-builtin-sin/cos` preserves standard OS math imports; it does not replace inference. Normal target stack probes are preserved using the MIT-licensed approved compiler runtime routine. C-only `/noentry` DLL importsWindowsMSVCRT. No CPU-specific instructions beyond the baseline target are requested. Expected artifact118,272bytes, SHA256`428e9302016afa74748eb8e5cc8aefdc3a79e3be827d6b6fc6d7f5f1e0ae3ba8`; provisioner refuses arbitrary or altered binaries. Two original builds and the shipped recipe reproduced identical bytes. Hash pinning establishes artifact identity, not a signed Microsoft or Xiph release binary.

Runtime inventory reports exact native/source identity,10ms conservative waveform delay, development_only:true, commercial_approval:false. Historical public ABI has no`rnnoise_get_frame_size`, so pinned source establishes480frame samples. Proper per-session states, initialization/reset and failure behavior are verified. Use10 ms / 80 sample caller chunks for the measured telephone profile. No new default or scheduling guarantee. Full proof/limitations are in `reports/LATENCY_RESCUE_REPORT.md`.

Rollback: select`rnnoise` or`auto`; the baseline binary/configuration remains. Models/native/toolchain/sourceweights/venvs are excluded from Git/source ZIP/bundle; provisioning is deliberately explicit and separately licensed. Linux and a different compiler/build output require a new verified artifact/benchmark, not relaxing this hash check.
