# Source Verification Table

Evidence comes from fetches performed in the build session (2026-11-22). "Fetched summary" means the fetch tool
returned a model-generated summary of the page, not raw text; the page text itself is not archived here.

| Claim | Source | Source type | Verification status | Project implication |
|---|---|---|---|---|
| AU-AIR: 32,823 frames, 132,034 instances, 8 categories; downloads 2.2 GB / 3.9 MB | bozcani.github.io/auairdataset | Primary (dataset page), fetched summary | Verified | Expected-count checks in audit; all counts re-measured on real data |
| Authors Bozcan & Kayacan; ICRA 2020 pp. 8504-8510; DOI 10.1109/ICRA40945.2020.9196845 | api.openalex.org DOI record | Bibliographic aggregator | Verified (metadata) | Citation in README |
| 8 videos, 1920x1080, 30 fps, 5 fps extraction, Bebop 2, 10-30 m altitude, 45-90 deg | ar5iv.arxiv.org/html/2001.11737 | Preprint (HTML rendering of arXiv paper) | Verified; paper contains an altitude inconsistency (5-30 vs 10-30 m) | Grouping by video; telemetry semantics |
| Telemetry fields d,t,la,lo,a,phi,theta,psi,Vx,Vy,Vz, altitude in mm | ar5iv.arxiv.org/html/2001.11737 | Preprint | Verified (semantics only) | Telemetry stored raw, units documented, not used as model input |
| Paper gives conflicting splits (30k/2.8k vs 60/10/30) | ar5iv.arxiv.org/html/2001.11737 | Preprint | Verified | Own split; do not reproduce paper's split |
| License is "CC-BY" | Dataset page | Primary | Verified, no version stated | README states "CC-BY, version unresolved" |
| Annotation JSON has `info/licenses/categories/annotations`, bbox `{top,left,height,width,class}`, class = index into `categories`, `image_width:` key quirk, ZIP download, license block NC | github.com/aryank2212/KAAL_v2/pull/9 | Third-party PR description | **Secondary, unverified** | Tolerant parser + audit; class mapping by name; license conflict flagged |
| Official API repo contents | github.com/bozcani/auairdataset | Primary | **Not verified** (access denied/failed) | No dependence on the official API |
| Frame width `image_width:` and class-order divergence vs API README | Same PR | Secondary | Unverified | Same as above |
| MobileNetV3 (Howard, Sandler, Chu, Chen, Chen, Tan, Wang, Zhu, Pang, Vasudevan, Le, Adam), arXiv 1905.02244, 2019; Small/Large variants | arxiv.org/abs/1905.02244 | Preprint | Verified. The fetched page lists **no venue**; I did not verify ICCV from a fetched page | Backbone justification; cite as arXiv |
| Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018, pp. 2704-2713; 8-bit weights/activations ~4x memory reduction | openaccess.thecvf.com | Peer-reviewed proceedings (CVF open access) | Verified. Fetched page did not state the scale/zero-point formula | Cite for INT8 motivation; the affine formula is documented from the ONNX/ORT quantization docs and tested numerically, not attributed to this paper's text |
| Hendrycks & Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations", arXiv 1903.12261 | arxiv.org/abs/1903.12261; iclr.cc listing in search results | Preprint / venue listing | Partially verified: arXiv page lists no venue; ICLR 2019 seen only as a search-result title. Specific corruption types not confirmed from the page | Cited only for the idea of benchmarking robustness to common corruptions; our perturbations are our own simple models |
| ORT: static quantization recommended for CNNs, dynamic for RNN/transformers; QDQ with S8S8 is default/first choice; calibration methods MinMax/Entropy/Percentile; per-channel; reduce_range on AVX2/AVX512 non-VNNI; opset >= 10 | onnxruntime.ai/docs/performance/model-optimizations/quantization.html | Official documentation | Verified | Static QDQ chosen, dynamic measured as a comparison, INT8 speed never assumed |
| `torch.onnx.export` default is `dynamo=True`; `dynamic_shapes` parameter; legacy `dynamic_axes` kept | Local introspection of torch 2.15.0 signature; docs.pytorch.org page text could not be retrieved by the fetch tool | Installed software (direct observation) | Verified for the installed version; docs page **not** confirmed | Exporter uses dynamo path with `dynamic_shapes`; legacy blueprint code not copied |
| K8s liveness vs readiness vs startup probes; httpGet 200-399; don't make liveness depend on dependencies | kubernetes.io/docs/concepts/workloads/pods/probes/ | Official documentation | **Partially verified**: the fetch returned only part of the page; the summary states it also drew on general knowledge | Probe design (`/healthz` liveness independent of model, `/readyz` requires loaded model); to be validated by executing manifests where possible |
| MLflow SQLite backend: `MLFLOW_TRACKING_URI=sqlite:///...`; UI via `mlflow server --backend-store-uri` | mlflow.org local-database tutorial | Official documentation | Verified for tracking. The page said nothing on artifact location or registry requirements | Tracker uses SQLite; registry behaviour tested empirically in `tests/unit/tracking` |
| GitLab: stages sequential, failed job blocks later stages, `artifacts:paths/expire_in/reports/when`, `cache:key`, `default` replaces rather than merges, `allow_failure` | docs.gitlab.com/ci/yaml (first 100k of ~291k chars) | Official documentation | Verified for the listed keywords; `rules`, `needs`, `extends` sections **not read** | CI uses documented keywords only; `rules`/`needs`/`extends` usage is limited and flagged as unvalidated until a real pipeline runs |
| Docker multi-stage: named stages, `COPY --from`, `--target`; final stage only | docs.Docker.com/build/building/multi-stage | Official documentation | Verified | Dockerfile design |
| FastAPI, pytest, Jupyter/nbclient, ONNX spec docs | Not fetched | n/a | **NOT VERIFIED from docs in this session**; behaviour is exercised by running the code | Claims limited to what tests execute |

## Gaps in the literature review (stated, not papered over)

No verified sources were gathered in this session for: aerial/UAV detection literature beyond AU-AIR itself,
edge-inference surveys, or ML-reproducibility/lifecycle papers. These are **not cited**. The reference list contains
only works whose title, authors and year were seen on a fetched page.
