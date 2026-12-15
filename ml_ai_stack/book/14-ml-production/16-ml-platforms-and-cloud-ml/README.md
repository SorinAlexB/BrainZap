# 14.16 ML platforms and cloud ML

> Track: **Deep** · Time: ~60 min · Prerequisites: [14.5 Distributed training](../05-distributed-training/README.md), [14.6 Model serving](../06-model-serving/README.md), [14.9 MLOps pipelines and CI/CD for models](../09-mlops-pipelines-and-ci-cd/README.md)
>
> You will be able to: name the parts of an ML platform and what each one saves a team, compare managed cloud ML services with a self-run stack as a total cost of ownership, share a GPU pool between teams fairly with quotas and borrowing, and decide when interruptible (spot) GPUs are worth it.

**Origin.** Internal ML platforms grew out of companies with many teams training models: Uber's Michelangelo (2017), Facebook's FBLearner Flow, Google's TFX ([Baylor et al. 2017](#references)). The cloud services followed: Amazon SageMaker (2017), Google Vertex AI (2021, after AI Platform), Azure Machine Learning. Max-min fairness comes from network flow control ([Bertsekas and Gallager 1992](#references)) and is how cluster schedulers such as YARN, Kubernetes Kueue and Slurm share capacity between users.

## Why this matters

One team training one model can live with scripts and a GPU box. Ten teams cannot: each rebuilds pipelines, feature code and serving, GPUs sit idle on one team while another queues for days, and nobody can say what a model costs. A platform turns the steps of the earlier chapters (versioning, tracking, pipelines, serving, monitoring) into shared services. The two decisions that shape it are money decisions: build or buy, and how to share the most expensive resource, the GPUs.

## Intuition

**What a platform provides.** A data scientist should be able to go from a notebook to a monitored endpoint without opening a ticket. That takes these parts:

```mermaid
flowchart TB
  subgraph DEV["Self-service for ML teams"]
    NB[Notebooks and dev environments]:::client
    SDK[Platform SDK and templates]:::client
  end
  subgraph CORE["Shared platform services"]
    FS[(Feature store)]:::data
    TRK[(Experiment tracking and model registry)]:::data
    PIPE[Pipeline orchestrator]:::service
    SCHED[GPU scheduler: quotas, fair share, preemption]:::infra
    SERVE[Serving and LLM gateway]:::service
    MON[Monitoring, drift and cost per team]:::service
  end
  subgraph CLOUD["Compute and storage"]
    GPU[GPU pools: reserved, on-demand, spot]:::infra
    OBJ[(Object storage and lakehouse)]:::data
  end
  NB -->|"submit training job"| PIPE
  SDK -->|"same jobs from CI"| PIPE
  PIPE -->|"request GPUs"| SCHED
  SCHED -->|"place on"| GPU
  PIPE -->|"read features"| FS
  PIPE -->|"log runs, register model"| TRK
  TRK -->|"promote version"| SERVE
  SERVE -->|"metrics and traces"| MON
  MON -.->|"drift alert triggers retrain"| PIPE
  SCHED -.->|"quota exceeded: queue or borrow"| GPU
  FS --> OBJ
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Teams work through notebooks and an SDK; shared services run pipelines, schedule GPUs, store features and models, serve and monitor; drift alerts loop back into retraining.*

**Managed or self-run.** Every major cloud sells these parts as one service: **SageMaker** (AWS), **Vertex AI** (Google Cloud), **Azure Machine Learning**; Databricks offers the same on top of a lakehouse. They charge a premium on each GPU hour but need few people. A self-run stack (Kubernetes with Kubeflow or Ray, MLflow, KServe, a scheduler such as Kueue or Volcano) runs on plain VMs or your own hardware: cheaper per hour, but it needs a team. Which wins depends on how many GPU hours you burn, and it changes as you grow.

**Sharing GPUs.** If teams get fixed slices, a team that is idle wastes its slice while another queues. If anyone can take anything, one big sweep starves everyone else. The standard answer has two layers: a **guaranteed quota** per team, and **borrowing** of idle capacity that the owner can take back by preempting the borrower. Within what is shared, **max-min fairness** gives every team an equal (or weighted) share, and gives what a small team does not need to the others.

**Spot capacity.** Clouds sell unused GPUs at 60 to 90% off, but can take them back with a short warning. A training job that checkpoints often loses little when interrupted; a job that checkpoints rarely can lose more than the discount saves.

## The idea, precisely

**TCO.** For an option with setup cost S, P engineers at cost E per month, fixed monthly cost F and price c per GPU hour, at h GPU hours in month m:

```text
monthly(h) = F + P·E + c·h          TCO = S + Σ_m monthly(h_m)
```

Two options cross where F_a + P_a·E + c_a·h = F_b + P_b·E + c_b·h, so the break-even usage is h* = ((F_a + P_a·E) − (F_b + P_b·E)) / (c_b − c_a). Below h*, the option with lower fixed cost wins; above, the one with the lower hourly price.

**Weighted max-min fairness (water-filling).** Give each active team capacity in proportion to its weight. Any team whose remaining demand fits in its share is filled and leaves; the capacity it did not need is shared again among the rest. Repeat until capacity or demand runs out. No team can get more without taking from a team that has less (relative to weight).

**Spot cost.** With interruptions at rate λ per hour, checkpoints every k hours and r hours to restart, each interruption loses on average k/2 + r hours. Wall time W satisfies W = T + λ·W·(k/2 + r), so W = T / (1 − λ(k/2 + r)). Spot pays off when W × spot price < T × on-demand price.

## Build it

The code is in [`src/ml_platform.py`](src/ml_platform.py).

### Step 1: build or buy, as a cost curve

The numbers are illustrative, not quotes: a managed service at $4.10 per GPU hour with one platform engineer, against a self-run stack at $2.60 with three engineers and a $150k build. Engineers cost $15k a month fully loaded.

```python
from ml_platform import Job, Option, admit, breakeven_gpu_hours, fair_share, monthly_cost, spot_expected_cost, tco

managed = Option("managed", setup=20_000, people=1.0, fixed_monthly=2_000, per_gpu_hour=4.10)
selfrun = Option("self-run", setup=150_000, people=3.0, fixed_monthly=4_000, per_gpu_hour=2.60)
eng = 15_000
for h in [1_000, 10_000, 40_000]:
    print(f"{h:>6} GPU h/month: managed {monthly_cost(managed, h, eng):>9,.0f}  self-run {monthly_cost(selfrun, h, eng):>9,.0f}")
print(f"break-even: {breakeven_gpu_hours(selfrun, managed, eng):,.0f} GPU h/month")
growth = [2_000 * 1.08 ** m for m in range(36)]          # usage grows 8% a month for 3 years
print(f"3-year TCO: managed {tco(managed, growth, eng):,.0f}  self-run {tco(selfrun, growth, eng):,.0f}")
```

Expected output:

```text
  1000 GPU h/month: managed    21,100  self-run    51,600
 10000 GPU h/month: managed    58,000  self-run    75,000
 40000 GPU h/month: managed   181,000  self-run   153,000
break-even: 21,333 GPU h/month
3-year TCO: managed 2,166,238  self-run 2,886,931
```

Self-run is cheaper per month only above about 21,000 GPU hours. Usage that grows 8% a month only reaches that after about 31 months, so over three years managed still wins by $700k. The decision is about *when* to move, and the people cost dominates until usage is large. Reserved capacity and committed-use discounts shift both lines; put them in the model as a lower hourly price with a higher fixed cost.

### Step 2: share 64 GPUs between three teams

```python
demand = {"search": 40, "ads": 30, "research": 8}
print(fair_share(64, demand))
print({t: round(g, 1) for t, g in fair_share(64, demand, {"search": 2, "ads": 1, "research": 1}).items()})
```

Expected output:

```text
{'search': 28.0, 'ads': 28.0, 'research': 8}
{'search': 37.3, 'ads': 18.7, 'research': 8}
```

Research asks for less than an equal third, so it gets all 8 and the other 56 GPUs are split evenly. With weight 2 for search (it funds more of the cluster), search gets twice ads' share of what remains.

### Step 3: quotas with borrowing and preemption

Each team has a guaranteed quota: search 32, ads 16, research 16 (64 in all). Ads submits a sweep beyond its quota while the cluster is quiet, then search needs its guaranteed GPUs.

```python
jobs = [Job("ads-train", "ads", 16), Job("ads-sweep", "ads", 24), Job("search-ft", "search", 24),
        Job("search-eval", "search", 8), Job("research-1", "research", 8)]
r = admit(jobs, {"search": 32, "ads": 16, "research": 16}, capacity=64)
for name, kind in r["running"]:
    print(f"{name:<12} {kind}")
print("preempted:", r["preempted"], "| GPUs in use:", r["used"])
```

Expected output:

```text
ads-train    guaranteed
search-ft    guaranteed
search-eval  guaranteed
research-1   guaranteed
preempted: ['ads-sweep'] | GPUs in use: 56
```

The sweep borrowed idle GPUs and was preempted when search claimed its quota. That is only acceptable if borrowed jobs checkpoint and resubmit automatically, which is why platforms make checkpointing part of the job template. Kubernetes Kueue (cohorts and borrowing limits), Volcano, Slurm (fair-share and preemption) and Ray all implement this pattern.

### Step 4: is spot worth it for this job?

A 100-hour training job, $3.00 per GPU hour on demand, 65% off on spot, 12 minutes to restart.

```python
for rate, ckpt in [(0.08, 0.5), (0.30, 0.5), (0.30, 4.0)]:
    s = spot_expected_cost(100, 3.0, 0.65, rate, ckpt, 0.2)
    print(f"{rate:.2f} interruptions/h, checkpoint every {ckpt}h: {s['wall_hours']:.0f} wall h, "
          f"spot ${s['spot_cost']:.0f} vs on-demand ${s['on_demand_cost']:.0f}, saving {s['saving']:+.0%}")
```

Expected output:

```text
0.08 interruptions/h, checkpoint every 0.5h: 104 wall h, spot $109 vs on-demand $300, saving +64%
0.30 interruptions/h, checkpoint every 0.5h: 116 wall h, spot $121 vs on-demand $300, saving +60%
0.30 interruptions/h, checkpoint every 4.0h: 294 wall h, spot $309 vs on-demand $300, saving -3%
```

Frequent checkpoints keep spot cheap even with many interruptions. With checkpoints every 4 hours the job loses so much work that it costs more than on demand and takes three times as long. Serving is a different case: keep a reserved or on-demand base and only put the elastic part of the fleet on spot.

## Use it

Managed services wrap the same pieces. A training job on Vertex AI, for example, is a container, a machine type and an optional spot flag:

```python
# no-run: needs `pip install google-cloud-aiplatform` and a Google Cloud project
from google.cloud import aiplatform

aiplatform.init(project="my-project", location="europe-west4", staging_bucket="gs://my-bucket")
job = aiplatform.CustomContainerTrainingJob(display_name="ranker", container_uri="europe-docker.pkg.dev/my-project/ml/ranker:1.4")
job.run(machine_type="a2-highgpu-1g", accelerator_type="NVIDIA_TESLA_A100", accelerator_count=1, replica_count=1)
```

SageMaker (`sagemaker.estimator.Estimator(..., use_spot_instances=True, checkpoint_s3_uri=...)`) and Azure ML (`command(...)` jobs on a compute cluster with low-priority VMs) look much the same. On Kubernetes, Kubeflow Pipelines or Argo run the pipeline, Kueue enforces quotas, and KServe serves ([14.14](../14-llm-serving-at-scale/README.md)). Check prices and API names in the current documentation; both change often.

## Common mistakes

- **Comparing only the GPU price.** People are usually the largest line until usage is very high. Model them.
- **Deciding once.** The break-even moves as usage grows. Revisit the decision with real usage numbers each year, and keep jobs portable (containers, open formats, MLflow) so moving is possible.
- **Fixed slices per team.** Idle GPUs in one slice, queues in another. Use quotas with borrowing.
- **Borrowing without checkpoints.** Preemption then throws away hours of work.
- **Spot for everything.** Fine for checkpointed training and batch inference; risky for latency-critical serving without an on-demand base.
- **No cost per team.** Without showback or chargeback, nobody has a reason to release GPUs.

## Summary

- An ML platform turns versioning, pipelines, scheduling, serving and monitoring into shared self-service.
- Build vs buy is a TCO comparison: setup + people + fixed + price per GPU hour; the break-even usage tells you when to move.
- Share GPUs with guaranteed quotas, borrowing of idle capacity, preemption, and weighted max-min fairness.
- Spot capacity pays off when checkpoints are frequent: wall time = T / (1 − λ(k/2 + r)).
- Managed services (SageMaker, Vertex AI, Azure ML, Databricks) and open stacks (Kubeflow, Ray, MLflow, Kueue, KServe) implement the same parts.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Baylor, D., et al. (2017). TFX: A TensorFlow-based production-scale machine learning platform. *KDD 2017*. https://doi.org/10.1145/3097983.3098021
- Hermann, J., and Del Balso, M. (2017). Meet Michelangelo: Uber's machine learning platform. Uber Engineering blog. https://www.uber.com/blog/michelangelo-machine-learning-platform/
- Bertsekas, D., and Gallager, R. (1992). *Data Networks* (2nd ed.). Prentice Hall. Section 6.5 (max-min fairness).
- Ghodsi, A., et al. (2011). Dominant resource fairness: fair allocation of multiple resource types. *NSDI 2011*.
- Kubernetes Kueue documentation: cluster queues, cohorts and borrowing. https://kueue.sigs.k8s.io/
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 10 (infrastructure and tooling for MLOps).
