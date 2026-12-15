# 14.14 ML and AI systems: MLOps, MLSecOps and AI architecture

> Track: **Deep** · Time: ~20 min · Prerequisites: [8.4 AI features in backend services](../../08-system-design/04-ai-features-in-backend-services/README.md), [9.5 Continuous delivery and deployment strategies](../../09-delivery/05-continuous-delivery-and-deployment-strategies/README.md)
>
> You will be able to: explain how MLOps extends CI/CD to data and models, design an AI system architecture around models you train or call, apply MLSecOps controls for model, data and prompt-level threats, and find the matching chapters in the ML/AI book for depth.

## Why this matters

Backend, DevOps, architecture and security roles all meet machine learning now: a recommendation model behind an API, a fraud model in the payment flow, an LLM feature with retrieval and tools. These systems fail in new ways: models drift silently as data changes, training data can be poisoned, prompts can be injected, and costs move with tokens rather than requests. This chapter maps cookbook skills onto ML and AI systems and points to the ML/AI book in this repository, where each topic has full chapters.

## The essentials

### MLOps: CI/CD for data and models

A model is code plus data plus training configuration, so everything must be versioned and reproducible:

- **Data and model versioning**, experiment tracking and a **model registry** with stages ([ML book 14.2](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/02-data-and-model-versioning), [14.3](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/03-experiment-tracking)).
- **Training pipelines** in CI: validate data, train, evaluate against a baseline and fairness checks, register, then promote like any artifact ([ML book 14.9](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/09-mlops-pipelines-and-ci-cd)).
- **Serving**: online (API), batch or streaming, with shadow and canary deployment of new models ([ML book 14.6](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/06-model-serving), [14.14](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/14-llm-serving-at-scale)).
- **Monitoring**: data drift, prediction drift, quality against delayed labels, plus normal latency and error SLOs ([ML book 14.8](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/08-monitoring-and-drift)).
- **LLMOps**: prompt and model versioning, evaluation suites as regression tests, token cost and latency budgets ([ML book 14.15](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/15-llmops)).

### AI system architecture

```mermaid
flowchart LR
  User[User]:::client -->|"request"| API[Orders API:<br/>auth, rate limits, tenant]:::service
  API -->|"prompt with guarded context"| GW[AI gateway: model routing,<br/>caching, cost limits, logging]:::infra
  GW -->|"inference"| Model[Hosted LLM or<br/>self-served model]:::infra
  API -->|"retrieve, filtered by tenant"| Vec[(Vector and search index)]:::data
  Model -->|"tool calls, allow-listed,<br/>user's permissions"| Tools[Internal tools and APIs]:::service
  Model -->|"output"| Guard[Output checks:<br/>schema, PII, policy]:::service
  Guard -->|"response"| User
  Docs[Untrusted documents<br/>and web content]:::risk -.->|"indirect prompt injection"| Vec
  Guard -.->|"traces, evals,<br/>feedback"| Obs[(Evaluation and<br/>observability store)]:::data
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*The model is one component behind normal backend controls: tenant-filtered retrieval, an AI gateway for routing and cost, allow-listed tools with the user's own permissions, and output checks, with evaluation data flowing back.*

Architecture decisions that recur: build versus call a hosted model, retrieval-augmented generation versus fine-tuning, synchronous versus streaming responses ([3.7](../../03-backend-services/07-real-time-websockets-and-sse/README.md)), and how to evaluate quality before and after release ([ML book 13.18](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/18-ai-application-architecture-and-observability), [15.16](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/16-ai-agent-design-patterns)).

### MLSecOps: threats and controls

| Threat | Example | Controls |
| --- | --- | --- |
| Prompt injection (direct and indirect) | A retrieved document tells the model to email data out | Treat model output as untrusted, least-privilege tools, human approval for risky actions, separate instructions from data ([ML book 13.12](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/12-guardrails)) |
| Sensitive data disclosure | Another tenant's data in context | Tenant filters at retrieval, PII redaction, no secrets in prompts |
| Data and model poisoning | Malicious training samples or a backdoored model file | Data provenance, model scanning, safe formats such as safetensors, signed models ([ML book 14.12](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/12-containers-and-supply-chain-security)) |
| Model theft and abuse | Scraping outputs, jailbreaks | Authentication, rate limits, monitoring, abuse detection ([6.9](../../06-security/09-rate-limiting-and-abuse/README.md)) |
| Unbounded consumption | Prompt loops running up costs | Token budgets, timeouts, per-tenant quotas |

The OWASP Top 10 for LLM Applications (2025 edition) and MITRE ATLAS catalogue these threats; red teaming of AI features belongs in the threat model ([6.4](../../06-security/04-threat-modelling/README.md), [ML book 13.23](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/23-threat-modelling-and-red-teaming)). For governance, the NIST AI Risk Management Framework and the EU AI Act set expectations ([ML book 16.6](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/16-safety-ethics-law/06-ai-regulation)).

## In practice

An evaluation gate in CI that blocks a prompt or model change when quality regresses:

```yaml
jobs:
  llm-eval:
    runs-on: ubuntu-latest
    permissions: { contents: read, id-token: write }
    steps:
      - uses: actions/checkout@v4      # pin by SHA in real use
      - run: pip install -r evals/requirements.txt
      - name: Run regression evals
        run: python evals/run.py --suite evals/orders_assistant.yaml --baseline main --out results.json
      - name: Gate on quality, safety and cost
        run: |
          python evals/gate.py results.json \
            --min-task-success 0.92 \
            --max-injection-success 0.0 \
            --max-cost-per-task-usd 0.004
```

The suite includes ordinary tasks, known prompt-injection cases and cost limits, so quality, safety and spend are tested like any other regression.

## Production checklist

- [ ] Data, code, configuration and models are versioned, and training is reproducible.
- [ ] Models and prompts are promoted through a registry with evaluation gates, then shadow or canary releases.
- [ ] Drift, quality, latency, errors and cost are monitored per model and tenant.
- [ ] Model output is treated as untrusted; tools are allow-listed and use the caller's permissions.
- [ ] Retrieval enforces tenant and permission filters, and sensitive data is redacted.
- [ ] Model files come from trusted sources in safe formats, and AI features are in the threat model and red-teamed.

## Common mistakes

- **Shipping a model without a baseline.** You cannot tell if the new one is better.
- **Giving an LLM agent admin tools.** Injection then turns into account takeover.
- **Monitoring only latency.** A model can be fast and wrong for weeks.
- **Loading pickled models from the internet.** Pickle files can execute code on load.

## Summary

- MLOps adds data and model versioning, evaluation gates and drift monitoring to CI/CD.
- An AI system keeps the model behind normal backend controls plus an AI gateway, guarded retrieval and tools.
- MLSecOps covers injection, data leakage, poisoning, abuse and runaway cost.
- The ML/AI book holds the depth for every topic here.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Chip Huyen, *AI Engineering* (O'Reilly, 2025) and *Designing Machine Learning Systems* (O'Reilly, 2022).
- OWASP, [Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/).
- NIST, [AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework).

### Watch

- Chip Huyen, [From ML engineering to AI engineering](https://learning.acm.org/techtalks/mlengineering) (ACM TechTalk).

### Reference

- [MITRE ATLAS](https://atlas.mitre.org/), [safetensors](https://huggingface.co/docs/safetensors/index), and the ML/AI book parts on [ML in production](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production) and [LLM and agent engineering](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering).
