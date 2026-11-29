# Cheatsheet: Part 14, ML engineering and production

## Formulas (all symbols defined)
- **Reproducibility**: floating-point addition is not associative; seed `random`, NumPy and PyTorch; `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False`, `CUBLAS_WORKSPACE_CONFIG`; fingerprint weights with SHA-256; split by hashing a stable entity ID.
- **Roofline**: time ≥ max(F/P, B/W) (F FLOPs, B bytes, P peak compute, W bandwidth); arithmetic intensity I = FLOP/bytes; ridge point P/W (about 200 FLOP/byte for the A100 figures used). Tiling divides traffic by tile size T; fusion by the number of fused stages.
- **Precision**: float16 has 11 bits of precision, max 65504, needs loss scaling; bfloat16 has 8 bits and float32 range; a 16-bit running sum of ones stalls at 2048 (float16) and 256 (bfloat16).
- **Data parallelism**: ∇L = Σₖ (Bₖ/B) gₖ. Ring all-reduce sends 2(P−1)/P · N bytes per worker; time about 2N/W + 2(P−1)α (N bytes of gradient, W link bandwidth, α per-message latency).
- **ZeRO** (Nd ranks, mixed-precision Adam 16 bytes per parameter): stage 1 4 + 12/Nd, stage 2 2 + 14/Nd, stage 3 16/Nd bytes per parameter. **Pipeline bubble** (p stages, m micro-batches): (p−1)/(m+p−1).
- **Serving**: Little's law L = λW; call cost a + b·n for a batch of n; with 100 fan-out calls, 1 − 0.99¹⁰⁰ ≈ 0.63 of pages see a p99 call.
- **Affine quantization**: q = clamp(round(x/s) + z), x̂ = s(q − z); error ≤ s/2, MSE about s²/12, about 6 dB SQNR per bit. CSR beats dense only below density v/(v+4).
- **PSI** = Σ (a − e) ln(a/e) = KL(a‖e) + KL(e‖a); noise floor about (B − 1)(1/n + 1/m); conventions 0.1 and 0.25. Jensen-Shannon is at most ln 2.

## Use X when
- Content-addressed data storage with pointer files in git; model versions are immutable, stages/aliases are movable labels with logged moves.
- Experiment tracking: append metrics line by line, atomic `run.json`, parameters write-once; compare mean and standard deviation over seeds, not the best run.
- GPU: coalesced access, tiling, kernel fusion to move fewer bytes; fp32 accumulation and master weights for 16-bit training.
- Distributed: data parallelism first; ZeRO to shard state; pipeline with many micro-batches (1F1B stores fewer activations than GPipe); tensor parallelism (first MLP matrix by columns, second by rows) on fast links.
- Serving: batch when inputs are known in advance, online otherwise; dynamic batching with `max_batch_size` or `max_wait`; percentiles for latency.
- Edge: PTQ at 8 (and often 4) bits; QAT when PTQ loses too much, typically at 4 bits and below; structured pruning to help every runtime; ONNX/`torch.export`, then re-check accuracy and latency on the device.
- Monitoring: PSI/KS/JS on input features, correcting for many features (Bonferroni) and alerting on effect size (D, PSI), not p; a nonlinear domain classifier for joint changes such as a correlation flip; outcome metrics for concept drift (needs labels); thresholds from no-drift windows.
- Pipelines: DAG with a cache keyed on code, parameters and input digests; shadow, then deterministic canary with automatic rollback.

## Pitfalls
- The best single run of a sweep is biased towards luck.
- Per-batch layers such as BatchNorm break data-parallel equivalence; unequal shards need weighting.
- Waiting time explodes as utilisation λ/μ approaches 1.
- KL is asymmetric and infinite on empty bins; KS is significant for tiny shifts when n is large. Drift is not damage; correct for testing many features.
- Missing inputs in a cache key cause stale hits (a function fingerprint does not cover helpers it calls or globals it reads).
- A hash-chained log needs a stored head hash to detect truncation. Hardware numbers are datasheet values with a date (A100 40 GB is the worked example; newer GPUs have more memory and bandwidth); the roofline is a bound, not a forecast.
- Match the weight of governance to the risk.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [14.1](../book/14-ml-production/01-reproducibility/README.md) | Reproducibility | Core |
| [14.2](../book/14-ml-production/02-data-and-model-versioning/README.md) | Data and model versioning | Core |
| [14.3](../book/14-ml-production/03-experiment-tracking/README.md) | Experiment tracking | Deep |
| [14.4](../book/14-ml-production/04-gpu-programming-basics/README.md) | GPU programming basics: CUDA and Triton concepts | Deep |
| [14.5](../book/14-ml-production/05-distributed-training/README.md) | Distributed training | Deep |
| [14.6](../book/14-ml-production/06-model-serving/README.md) | Model serving | Core |
| [14.7](../book/14-ml-production/07-edge-deployment/README.md) | Edge deployment and ONNX | Deep |
| [14.8](../book/14-ml-production/08-monitoring-and-drift/README.md) | Monitoring and drift | Core |
| [14.9](../book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md) | MLOps pipelines and CI/CD for models | Core |
| [14.10](../book/14-ml-production/10-governance-and-model-lifecycle/README.md) | Governance and the model lifecycle | Deep |

[Part README](../book/14-ml-production/README.md). Core = Fast track; Deep = Full track only.

