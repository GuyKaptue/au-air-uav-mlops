# Complete pipeline tutorial

## A. Validate the machinery without AU-AIR (SYNTHETIC)
```bash
pip install -e ".[train,dev]"
make synthetic-pipeline          # outputs under /tmp/uav_synthetic/outputs, labelled SYNTHETIC
```
The run exits 1 on the default gates because the toy classifier is not robust; this is expected. Read
`outputs/reports/model_promotion_report.md`.

## B. Run on real AU-AIR
Place the files (`docs/operations/dataset_placement.md`), then:
```bash
make dataset-audit && make dataset-prepare && make dataset-verify
make pipeline reports
make serve                        # then: curl -F file=@crop.jpg localhost:8000/predict
```
Results are `NOT MEASURED` until this step has been run on real data.
