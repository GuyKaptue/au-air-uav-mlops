import pytest

from uav_mlops.benchmarking.latency import BenchmarkError, benchmark_model, benchmark_session, cpu_info
from uav_mlops.benchmarking.memory import measure_rss_mb
from uav_mlops.export.parity import make_session


def test_benchmark_statistics_are_consistent(onnx_fp32):
    r = benchmark_session(make_session(onnx_fp32["path"]), 4, 32, warmup=2, iterations=10, repeats=2)
    assert r["measured_iterations"] == 20 and r["warmup_iterations"] == 2
    assert 0 < r["min_ms"] <= r["p50_ms"] <= r["p95_ms"] <= r["p99_ms"]
    assert r["throughput_samples_per_s"] == pytest.approx(4 / (r["mean_ms"] / 1000))
    assert r["repeat_median_spread_ms"] >= 0


def test_benchmark_model_records_host_context(onnx_fp32):
    r = benchmark_model(onnx_fp32["path"], 32, [1, 2], warmup=1, iterations=3, repeats=1)
    ctx = r["context"]
    assert ctx["execution_provider"] == "CPUExecutionProvider" and ctx["intra_op_threads"] == 1
    assert ctx["onnxruntime"] and ctx["os"] and ctx["timer"] == "time.perf_counter_ns"
    assert set(r["results"]) == {"1", "2"}


@pytest.mark.parametrize("kw", [{"batch_size": 0}, {"iterations": 0}, {"repeats": 0}, {"warmup": -1}])
def test_invalid_parameters(onnx_fp32, kw):
    args = {"batch_size": 1, "input_size": 32, "warmup": 0, "iterations": 1, "repeats": 1} | kw
    with pytest.raises(BenchmarkError):
        benchmark_session(make_session(onnx_fp32["path"]), **args)


def test_cpu_info_shape():
    info = cpu_info()
    assert info["logical_cores"] >= 1 and isinstance(info["int8_relevant_flags"], list)


def test_memory_probe_reports_positive_growth(onnx_fp32):
    m = measure_rss_mb(onnx_fp32["path"], 32, batch_size=1, runs=3)
    assert m["session_rss_mb"] > 0 and m["after_load_mb"] >= m["baseline_mb"]
    assert "fresh-subprocess" in m["method"]
