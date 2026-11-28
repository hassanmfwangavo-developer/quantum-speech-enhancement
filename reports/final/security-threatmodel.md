# Threat Model

Offline CPU telephone enhancement library and localhost FastAPI prototype at Phase 2 commit 1652dad. Uploaded PCM WAV flows through bounded ingestion, caller-owned DSP/native state, aligned mixing and bounded in-memory results. Native/model provisioning and local evaluation are operator workflows, not HTTP-controlled model execution.

## Assets

- Availability of the local process and bounded payload/native state
- Integrity and confidentiality of submitted audio and model assets
- Caller isolation and output sample ordering

## Trust Boundaries

- Untrusted HTTP multipart/audio bytes -> pre-body admission/size/deadline guards in api/resources.py -> standard-library integer PCM parser in audio_pipeline/ingestion.py -> worker processing and result storage in api/main.py.
- Trusted operator-selected asset manifests/paths -> pinned digest and waveform/state checks in audio_pipeline/native_assets.py and denoisers/onnx_contract.py -> native CPU execution.
- Private local evaluation inputs remain local; script output is aggregate scores, with no network ASR by default.

## Attacker Capabilities

- A local HTTP caller can submit malformed/bounded audio and parallel requests; no model path is accepted by the HTTP API.
- Operator configuration and native binary installation are trusted. No internet-exposed production service, authenticated tenants or private customer dataset is assumed.

## Security Objectives

- Bound sizes, durations, chunks, concurrent uploads/jobs and retained result payloads before sensitive allocation.
- Never execute user-provided commands or extract arbitrary archive paths; verify native/model integrity.
- Release per-caller state/temp files and retain processing slots until actual cancelled worker termination.

## Assumptions

- Targeted single-reviewer source audit, not an independent or comprehensive certification.
- Production authentication/public deployment/distributed load tests are explicitly excluded.
- No private data/credentials provided; dependency advisories will be reviewed separately after the read-only source audit.

---

## Saved Model Context

- Source: scan
- Scan: 4c8425a9-dee4-4dbc-aa68-c384550a3c2b
- Target: quantum-speech-enhancement
- Revision: 1652dadbcd4a0c9ccf9d6a00f7eed2bff3c4341d
- Result status: completed
- Model origin: generated
- Model scope: not recorded
- Scan scope: .
- Scan scope description: Targeted Phase 2 source audit of uploaded audio, local API admission/result boundaries, native/ONNX provisioning and private evaluation paths.
