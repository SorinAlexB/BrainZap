# Part 14: ML engineering and production

This part is about getting models to run reliably outside a notebook. You make runs reproducible, version data and models, track experiments, learn how GPU code and distributed training work, serve models online and in batch, ship to edge devices, monitor for drift, and automate it all in MLOps pipelines with governance over the model lifecycle. Three chapters cover LLMs in production: serving them at scale, LLMOps for prompts and releases, and ML platforms on the cloud. Two closing chapters cover the data and release loop around a model: getting training data (sampling, programmatic labels, active learning, class imbalance) and keeping models current and tested in production (retraining, canaries, A/B tests, interleaving, bandits). Eight chapters are Core; ten are Deep.

## What you will be able to do

- Make a training run repeatable: seeds, deterministic kernels, environment records and weight fingerprints.
- Version data by content hash, and register models as immutable versions with movable stages.
- Choose batch or online serving, size a service with Little's law and percentiles, and use dynamic batching.
- Detect input and prediction drift, know that concept drift needs labels, and choose what to monitor when labels arrive late.
- Size an LLM fleet from KV-cache memory, and release prompt versions behind a paired evaluation gate.
- Design a CI/CD pipeline with automated evaluation gates, and package a model as a command-line tool with an entry point and a serverless handler.
- (Deep) Read GPU, distributed-training, edge, container-security and governance material, and turn risk scores into governance tiers, RACI matrices and process KPIs.
- (Deep) Sample and label training data cheaply with reservoir sampling, labelling functions, a label model and active learning, and handle rare classes with the right metrics and thresholds.
- (Deep) Choose a retraining policy from measured drift and freshness, and test models in production with canaries, power-sized A/B tests, interleaving and bandits.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 14.1 | [Reproducibility](01-reproducibility/README.md) | Core | ~60 min |
| 14.2 | [Data and model versioning](02-data-and-model-versioning/README.md) | Core | ~80 min |
| 14.3 | [Experiment tracking](03-experiment-tracking/README.md) | Deep | ~80 min |
| 14.4 | [GPU programming basics: CUDA and Triton concepts](04-gpu-programming-basics/README.md) | Deep | ~80 min |
| 14.5 | [Distributed training](05-distributed-training/README.md) | Deep | ~80 min |
| 14.6 | [Model serving](06-model-serving/README.md) | Core | ~110 min |
| 14.7 | [Edge deployment and ONNX](07-edge-deployment/README.md) | Deep | ~80 min |
| 14.8 | [Monitoring and drift](08-monitoring-and-drift/README.md) | Core | ~150 min |
| 14.9 | [MLOps pipelines and CI/CD for models](09-mlops-pipelines-and-ci-cd/README.md) | Core | ~125 min |
| 14.10 | [Governance and the model lifecycle](10-governance-and-model-lifecycle/README.md) | Deep | ~95 min |
| 14.11 | [Command-line tools and packaging for ML](11-command-line-tools-and-packaging/README.md) | Core | ~90 min |
| 14.12 | [Containers, secrets and supply-chain security](12-containers-and-supply-chain-security/README.md) | Deep | ~100 min |
| 14.13 | [ML risk, roles and governance in practice](13-ml-risk-and-governance-process/README.md) | Deep | ~80 min |
| 14.14 | [LLM serving at scale](14-llm-serving-at-scale/README.md) | Core | ~70 min |
| 14.15 | [LLMOps: prompts, evals and releases in production](15-llmops/README.md) | Core | ~65 min |
| 14.16 | [ML platforms and cloud ML](16-ml-platforms-and-cloud-ml/README.md) | Deep | ~60 min |
| 14.17 | [Training data: sampling, programmatic labels, active learning and class imbalance](17-training-data-labels-and-imbalance/README.md) | Deep | ~80 min |
| 14.18 | [Continual learning and testing in production](18-continual-learning-and-testing-in-production/README.md) | Deep | ~85 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (14.3, 14.4, 14.5, 14.7, 14.10, 14.12, 14.13, 14.16, 14.17, 14.18); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 1 (software engineering for ML, floating point) and Part 8 (training recipes). If you already run models in production and version, monitor and deploy them with a pipeline, take [placement.yaml](placement.yaml) (13 questions on Part 14 content, no preparation, answers are 0-based indexes) before reading. Four questions are marked (Deep track) and test Deep chapters.

- **11 or more right:** read 14.1 and 14.6 anyway if you have not wrestled with non-determinism or tail latency, then take the checkpoint. On the Fast track, count only the 9 questions not marked (Deep track) and pass with 8 or more. The `why` of a missed question names the chapter that covers it.
- **Fewer than 11:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (25 questions, one or more per chapter, covering all eighteen chapters; the ten Deep chapters have one question each, marked (Deep track)) from memory. Whole part: 21 or more right of 25. Fast track (you skipped the Deep chapters): 13 or more right of the 15 questions not marked (Deep track). With a pass, go on to [Part 15: System design and architecture](../15-system-design/01-reliability-scalability-maintainability/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 15: System design and architecture](../15-system-design/01-reliability-scalability-maintainability/README.md) generalizes the serving and monitoring ideas to whole systems, and [Part 16](../16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md) covers risks that governance must handle.
