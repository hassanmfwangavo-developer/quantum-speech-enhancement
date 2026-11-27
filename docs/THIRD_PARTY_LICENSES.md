# Third-party resources and licensing

| Resource | License / source | Use |
|---|---|---|
| NumPy | BSD-3-Clause and bundled third-party notices; package metadata | PCM arrays |
| SciPy | BSD-3-Clause and bundled dependency notices | FIR/polyphase processing |
| FastAPI, Pydantic, Uvicorn, Starlette, HTTPX, pytest | MIT/BSD as recorded per installed distribution | API and testing |
| psutil | BSD-3-Clause | controlled affinity and resource measurements |
| pyrnnoise | Apache-2.0; [maintainer repository](https://github.com/pengzhendong/pyrnnoise) | native CPU binary packaging only |
| RNNoise library | BSD-3-Clause; [official repository](https://github.com/xiph/rnnoise) | recurrent neural denoising |
| RNNoise current weights | [upstream clarification issue](https://github.com/xiph/rnnoise/issues/284) | Model-weight license must be resolved separately from library code before commercial redistribution |
| DeepFilterNet code and weights | MIT or Apache-2.0; [official license statement](https://github.com/Rikorose/DeepFilterNet#license) | optional embedded CPU executable |
| Free Spoken Digit Dataset v1.0.10 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); [source](https://github.com/Jakobovski/free-spoken-digit-dataset) | three Jackson English digit clips and modified derivatives |
| Python audioop | Python standard-library license | G.711 simulation on Python 3.11/3.12; removed in newer Python |

Exact installed versions and metadata license fields are in `reports/dependencies.json`. Full installed distribution license files are preserved under `docs/licenses/` where present. Metadata is not a substitute for reviewing bundled native-library notices. Retain notices when provisioning dependencies; no model binaries, cached dependencies or private data are bundled here.

Dataset attribution: Free Spoken Digit Dataset, Jakobovski and contributors; speaker Jackson. Source clips are unmodified; concatenated, noise-mixed and enhanced files are modified derivatives under CC BY-SA 4.0. These share-alike terms apply to those audio derivatives, not automatically to the original application source.

Project source license is a decision for Quantum Intelligence/the project owner; none is selected on their behalf. This local delivery does not grant rights over future customer data or teammate model artifacts.
