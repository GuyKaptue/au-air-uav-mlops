# Scientific and Technical References

Only items whose title, authors and year were seen on a fetched page in this session are listed. Type column
distinguishes peer-reviewed work from preprints and documentation.

## Dataset

1. I. Bozcan and E. Kayacan, "AU-AIR: A Multi-modal Unmanned Aerial Vehicle Dataset for Low Altitude Traffic
   Surveillance," *2020 IEEE International Conference on Robotics and Automation (ICRA)*, 2020, pp. 8504-8510.
   DOI 10.1109/ICRA40945.2020.9196845. Preprint: arXiv:2001.11737. *(Peer-reviewed conference paper; preprint
   version read for content.)*
2. Dataset page: https://bozcani.github.io/auairdataset. *(Dataset documentation.)*

## Models and optimisation

3. A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le,
   H. Adam, "Searching for MobileNetV3," arXiv:1905.02244, 2019. *(Preprint; venue not verified in this session.)*
   Supports: MobileNetV3-Small is the low-resource variant of the family. Does **not** support any claim about
   AU-AIR crop accuracy.
4. B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko, "Quantization and Training of
   Neural Networks for Efficient Integer-Arithmetic-Only Inference," *CVPR*, 2018, pp. 2704-2713.
   *(Peer-reviewed.)* Supports: 8-bit weights/activations give roughly 4x lower memory footprint than FP32.
   Does not by itself guarantee latency gains on a given CPU.

## Robustness

5. D. Hendrycks and T. Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and
   Perturbations," arXiv:1903.12261, 2019 (ICLR 2019 per venue listing; not confirmed on the arXiv page).
   *(Preprint.)* Supports: evaluating robustness to common, non-adversarial corruptions is an established practice.
   The perturbation implementations in this repository are **our own simple models**, not those of the benchmark.

## Official documentation consulted

6. ONNX Runtime, "Quantize ONNX Models": https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
7. PyTorch ONNX documentation: https://docs.pytorch.org/docs/stable/onnx.html (page body not retrievable by the
   fetch tool; exporter behaviour verified by inspecting the installed torch 2.15.0).
8. Kubernetes, "Liveness, Readiness, and Startup Probes": https://kubernetes.io/docs/concepts/workloads/pods/probes/ (partial fetch).
9. MLflow, "Tracking Experiments with Local Database": https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/
10. GitLab CI/CD YAML syntax reference: https://docs.gitlab.com/ci/yaml (partially read).
11. Docker, "Multi-stage builds": https://docs.docker.com/build/building/multi-stage

## Not cited (could not be verified)

Aerial-detection surveys, edge-inference surveys, ML reproducibility and ML-lifecycle papers. Add only after
bibliographic verification.
