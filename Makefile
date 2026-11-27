PY ?= python
OUT ?= .
RUN ?= baseline
ANN ?= data/raw/auair2019annotations.zip
IMG ?= data/raw/images
SYN ?= /tmp/uav_synthetic
FAST = --set dataset.crop.size=32 --set dataset.crop.min_box_side_px=6 --set model.input_size=32 \
       --set train.epochs=15 --set train.batch_size=16 --set benchmark.measure_iterations=10 \
       --set benchmark.repeats=1 --set benchmark.memory_runs=2 --set "benchmark.batch_sizes=[1]"
CLI = $(PY) -m uav_mlops.cli

.PHONY: help install install-dev lint format test test-unit test-integration test-deploy \
        dataset-audit dataset-prepare dataset-verify synthetic-pipeline train export quantize benchmark \
        evaluate robustness gates reports pipeline serve docker-build notebooks clean

help:
	@grep -E '^[a-z-]+:' Makefile | cut -d: -f1 | tr '\n' ' '; echo

install:
	$(PY) -m pip install -e .
install-dev:
	$(PY) -m pip install -e ".[train,dev]"
lint:
	ruff check src tests && ruff format --check src tests
format:
	ruff format src tests && ruff check --fix src tests
test-unit:
	$(PY) -m pytest tests/unit -q
test-deploy:
	$(PY) -m pytest tests/deployment -q
test-integration:
	$(PY) -m pytest tests/integration -q
test: test-unit test-deploy test-integration

# --- real AU-AIR data (files must be placed by the user: docs/operations/dataset_placement.md) ---
dataset-audit:
	$(CLI) dataset audit --annotations $(ANN) --images $(IMG)
dataset-prepare:
	$(CLI) dataset prepare --annotations $(ANN) --images $(IMG)
dataset-verify:
	$(CLI) dataset verify
train:
	$(CLI) train --out-root $(OUT) --run-name $(RUN)
export:
	$(CLI) export onnx --out-root $(OUT) --run-name $(RUN)
quantize:
	$(CLI) quantize --out-root $(OUT) --run-name $(RUN)
benchmark:
	$(CLI) benchmark --out-root $(OUT)
evaluate:
	$(CLI) evaluate clear --out-root $(OUT)
robustness:
	$(CLI) evaluate robustness --out-root $(OUT)
gates:
	$(CLI) gates check --register --out-root $(OUT)
reports:
	$(CLI) reports --out-root $(OUT)
pipeline:
	$(CLI) pipeline run --out-root $(OUT) --run-name $(RUN)
serve:
	$(CLI) serve --model $(OUT)/outputs/onnx/model_fp32.onnx

# --- SYNTHETIC pipeline validation (NOT AU-AIR; results are labelled SYNTHETIC) ---
synthetic-pipeline:
	$(CLI) dataset synthetic --out $(SYN)/raw
	$(CLI) dataset prepare --out-root $(SYN) --processed-dir $(SYN)/processed $(FAST) \
	  --annotations $(SYN)/raw/annotations.json --images $(SYN)/raw/images
	-$(CLI) pipeline run --out-root $(SYN) --processed-dir $(SYN)/processed $(FAST)
	$(CLI) reports --out-root $(SYN) --processed-dir $(SYN)/processed $(FAST)

docker-build:
	docker build -f deploy/Dockerfile -t uav-mlops-serve:local .
notebooks:
	$(PY) notebooks/run_notebooks.py
clean:
	rm -rf outputs .pytest_cache .ruff_cache
