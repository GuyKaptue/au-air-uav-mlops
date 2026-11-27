# System architecture

![system](diagrams/system.png)

The platform turns AU-AIR object crops into a gated, servable ONNX model. The model is an 8-class **crop classifier**
(decision D-01), not a detector: the project is about the platform pipeline (export, parity, quantization, gates,
serving). Localisation quality is out of scope and is listed as roadmap work.

| Layer | Modules | Contract |
|---|---|---|
| Data | `data`, `testing` | raw files -> `data/processed/{split}_images.npy, labels.npy, meta` + manifest with SHA-256 |
| Model | `models`, `training`, `tracking` | float32 NCHW in [0,1]; normalisation inside the model |
| Export | `export` | ONNX with dynamic batch; parity vs PyTorch; INT8 variants |
| Measure | `benchmarking`, `evaluation` | host latency/memory; clear and perturbed accuracy |
| Govern | `evaluation.sim_gate`, `registry` | gates from `configs/gates.yaml`; checksum-verified promotion |
| Serve | `serving` | `/healthz /readyz /predict /info`, model hash verified |
| Orchestrate | `pipeline`, `cli`, `reporting` | stage JSONs under `outputs/metrics`, reports under `outputs/reports` |

Design rules: configuration over constants; fail loudly on missing data or metrics; every artifact carries
`data_provenance`; nothing is reported that was not measured. Engineering decisions: `docs/research/engineering_decisions.md`.
