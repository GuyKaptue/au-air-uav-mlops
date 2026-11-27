# Mathematical foundations

- **Macro-F1**: F1_c = 2 P_c R_c / (P_c + R_c), averaged over the 8 classes with equal weight; used because the
  class distribution is expected to be imbalanced.
- **Cosine schedule**: lr_t = lr_min + 0.5 (lr_0 - lr_min)(1 + cos(pi t / T)).
- **Affine INT8 quantization**: q = clip(round(x / s) + z, q_min, q_max); x_hat = s (q - z). Static quantization fixes
  s, z from calibration data; dynamic computes them per input at run time. Per-channel weights use one s per output channel.
- **Parity**: pass iff |y_onnx - y_torch| <= atol + rtol |y_torch| element-wise (the same rule as numpy `allclose`).
- **Latency percentiles**: p_k is the k-th percentile of per-call wall time after warm-up; the mean hides tail latency.
- **Fog/haze perturbation**: I' = t I + (1 - t) A with transmission t and airlight A (a stress test, not a physical simulator).
