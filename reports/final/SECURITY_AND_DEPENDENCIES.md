# Targeted security, reliability and dependencies

The managed [source review](SECURITY_SOURCE_REVIEW.md) is preserved verbatim for immutable Phase 2 commit 1652 dad. It reported zero source findings within its localhost/operator-trusted scope. No independent second reviewer was delegated. It is not a certification and does not cover native dependency internals or subsequent Phase 3 code. Final Phase 3 review additionally traced importer confinement/consent/no-overwrite/temp cleanup, aggregate evaluator bounds/hash binding/no-private-text export, model acceptance declarations and HTTP smoke process cleanup. Tests validate these boundaries; production authentication/public exposure/distributed load remain out of scope.

Reproducible reliability improvements: direct RNNoise frames reject nonfinite/extreme values before the C boundary; malformed recording imports leave no partial accepted directory; official data is rejected by the development importer; duplicate destinations cannot overwrite originals; hypotheses/references are bounded to prevent accidental unbounded quadratic WER workloads; missing/partial scores remain pending. Model acceptance separates preflight, actual runtime and independent speech/license review. Linux DF provisioning fails closed without an expected checksum, rather than calling an unpinned self-hash verified.

## Advisory review and compatibility

Authoritative repository advisories and asset metadata were fetched on 2026-11-28; compact source data/URLs are in `authoritative_research.json`. This is a targeted review, not an exhaustive vulnerability scan of all transitive native code.

| Dependency | Prior → final | Relevant evidence and effect |
|---|---|---|
| FastAPI |0.115.6→0.165.0|Compatible with newStarlette; [upstream parameter-processing advisory](https://github.com/fastapi/fastapi/security/advisories/GHSA-f56c-v883-vx8r) is patched in 0.163.2; final pin avoids affected intermediate releases |
| Starlette |0.41.3→1.10.0|[Multipart rollover blocking](https://github.com/Kludex/starlette/security/advisories/GHSA-2c2j-9gv5-cj73) applies to upload route; 8 MB/body admission reduced exposure but did not remove event-loop rollover. [Form-limit advisory](https://github.com/Kludex/starlette/security/advisories/GHSA-82w8-qh3p-5jfq) fixed 1.3.1; final version includes fixes. Range/StaticFiles/HTTPEndpoint advisory surfaces are not used by this app |
| python-multipart |0.0.20→0.0.34|[Part-header bound](https://github.com/Kludex/python-multipart/security/advisories/GHSA-pp6c-gr5w-3c5g) and [preamble/epilogue processing](https://github.com/Kludex/python-multipart/security/advisories/GHSA-mj87-hwqh-73pj) relevant to uploads; later parameter-smuggling/query parsing issues also avoided. Nondefault file-write configuration is not used |
| Uvicorn |0.34.0→0.54.0|Small compatible server update; inspected upstream repository listed no published advisory. Not a claim of vulnerability absence |
| h11 |0.16.0 retained/pinned|Existing environment already had 0.16.0; no downgrade |
| NumPy/SciPy |1.26.4/1.14.1 retained|Native audio behavior and filter coefficients unchanged; no heavy numerical framework upgrade introduced |

The pip plan/install used six wheels totaling approximately 426 kB: FastAPI, Starlette, Uvicorn, python-multipart, annotated-doc and opentelemetry-api. ExistingPydantic 2.14.4/AnyIO 4.16.0 satisfy compatibility. No OpenTelemetry exporter/SDK or paid service is configured; its API dependency does not send audio. All installation was confined to the existing venv. Full suite retained every original assertion. Two warnings remain: deprecated `audioop` (Python 3.13 removal; this project requires 3.11) and Starlette's deprecated httpx TestClient path (still passes; actual HTTP integration is also verified). OptionalONNXRuntime/Faster-Whisper and actual supplier model are not installed or claimed tested.

`dependency_verification.json`, `requirements-verified.txt` and copied license notices record final packages and clean `pip check`. Native/model identities are separate from Python dependencies and from grants of rights. Source ZIP/bundle exclude environments/model binaries/private data. No credentials, private recordings, remote Git setup or push were used.
