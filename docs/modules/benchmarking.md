# Module: `benchmarking`

Latency (warm-up, p50/p95/p99, fixed threads, repeats) and fresh-subprocess RSS memory measurement.

## Public API

- `benchmark_session`
- `benchmark_model`
- `host_context`
- `cpu_info`
- `measure_rss_mb`

## Behaviour and failure modes

Records batch size, thread count, CPU model/flags and provider next to every number. Invalid settings raise
`BenchmarkError`.

## Tests

`tests/unit/benchmarking` (run `python -m pytest tests/unit/benchmarking -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Host-machine results only. NOT representative of UAV or embedded hardware.
