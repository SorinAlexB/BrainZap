# 8.4 AI features in backend services

> Track: **Core** · Time: ~20 min · Prerequisites: [3.1 Anatomy of a production service](../../03-backend-services/01-anatomy-of-a-production-service/README.md), [7.8 Resilience patterns](../../07-architecture/08-resilience-patterns/README.md)
>
> You will be able to: add an LLM-powered feature to an existing backend as a well-behaved dependency, with a model gateway, streaming, timeouts and fallbacks, cost and rate budgets, retrieval over your own data, guardrails against prompt injection, and evaluations in CI.

## Why this matters

Summaries, search that understands questions, drafting replies, classifying tickets, extracting fields from documents: most products now ship at least one feature that calls a large language model. To a backend engineer an LLM is an unusual dependency: slow (seconds), expensive per call, non-deterministic, rate-limited, and able to be steered by the very text you send it. The usual production disciplines still apply, plus a few new ones. This chapter covers the backend side; the ML/AI book in this repository covers the models and prompts in depth.

## The essentials

### The shape of an AI feature

```mermaid
flowchart LR
  U[Client]:::client -->|"POST /tickets/42/summary"| API[Feature API]:::service
  API -->|"authz: may this user see ticket 42?"| AZ{Allowed?}:::service
  AZ -->|no| Deny[403]:::risk
  AZ -->|yes| Ctx["Build context:<br/>ticket text + retrieved docs<br/>(only this tenant's data)"]:::service
  Ctx -->|"query"| Vec[(Vector or hybrid index)]:::data
  Ctx --> GW["Model gateway:<br/>keys, routing, budgets,<br/>timeouts, retries, logging"]:::infra
  GW -->|"HTTPS, streamed"| LLM[Model provider or<br/>self-hosted model]:::infra
  GW -.->|"timeout or 429"| FB[Fallback model or<br/>graceful 'try later']:::risk
  LLM -->|"tokens"| Out["Output checks:<br/>schema, policy, PII"]:::service
  Out -->|"SSE stream"| U
  GW -->|"traces, tokens, cost"| Obs[Observability and eval store]:::note
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Authorisation happens before any data reaches the model, every call goes through one gateway, and outputs are checked before they reach the user.*

### Treat the model as an unreliable, expensive dependency

- **A gateway.** One internal module or service owns provider keys (from a secrets manager, never in code or logs), model routing, retries with backoff on 429 and 5xx, timeouts, per-tenant budgets, and logging of tokens and cost. Open-source and managed LLM gateways exist; a small internal module is often enough to start.
- **Timeouts and fallbacks.** Set a time to first token and a total timeout. Fall back to a smaller or different model, a cached answer, or a clear "summary unavailable, try again" state. The core product must keep working when the model provider is down ([7.8](../../07-architecture/08-resilience-patterns/README.md)).
- **Streaming.** Long answers take seconds; stream tokens to the browser with server-sent events so users see progress. Make sure proxies and load balancers do not buffer the stream.
- **Async for heavy work.** Document extraction or batch classification belongs in a queue with a job id the client polls or is notified about ([3.5](../../03-backend-services/05-queues-and-background-jobs/README.md)). Many providers also offer cheaper batch APIs.
- **Caching.** Cache deterministic tasks (classification, extraction of the same document) by a hash of model, prompt version and input. Providers' prompt caching makes a long, stable prompt prefix cheaper.
- **Budgets and rate limits.** Limit per user and per tenant in tokens or money per day, not only in requests ([6.9](../../06-security/09-rate-limiting-and-abuse/README.md)).

### Ground it in your data: retrieval

Retrieval-augmented generation (RAG) adds relevant passages from your own data to the prompt. The backend work is a data pipeline: chunk documents, embed them, store vectors (pgvector inside PostgreSQL is a good start), keep the index in sync with the source through events or CDC, and **filter by tenant and permission at query time**, so the model never sees what the user may not see. Hybrid search (keywords plus vectors) and reranking usually beat vectors alone ([ML/AI book 13.4](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/04-retrieval-augmented-generation), [13.5](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/05-advanced-rag)).

### Structured output and tools

Ask for JSON that matches a schema (most providers support schema-constrained output) and validate it as you would any untrusted input. When the model can call tools (look up an order, issue a refund), each tool is an API endpoint: authorise it as the end user, make it idempotent, and require human confirmation for actions that move money or delete data ([ML/AI book 13.6](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/06-tool-use)).

### Security: the input is code-like

Prompt injection means text inside a document, email or web page can instruct the model. You cannot fully prevent it, so limit what it can do: least-privilege tools, no secrets in prompts, tenant filters outside the model, output encoding before rendering (model output is untrusted HTML), and allow-lists for any URLs the model can fetch. The OWASP Top 10 for LLM Applications lists the main risks ([6.4](../../06-security/04-threat-modelling/README.md), [ML/AI book 13.12](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/12-guardrails)). Check your provider's data retention terms before sending customer data, and redact what you do not need.

### Evaluate like you test

Non-deterministic output still needs tests. Keep a versioned set of real inputs with expected properties (contains the order number, valid JSON, no PII, correct category) and run it in CI whenever the prompt, model or retrieval changes. In production, log inputs and outputs with consent and redaction, collect thumbs up or down, and watch cost, latency and error rates per prompt version ([ML/AI book 13.13](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/13-evaluating-agents), [14.15](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/14-ml-production/15-llmops)).

## In practice

A gateway call with a timeout, one retry, a fallback model and cost logging (Python, provider-neutral):

```python
import time, hashlib, logging
log = logging.getLogger("llm")

class ModelUnavailable(Exception): ...

def complete(client, prompt: str, *, tenant: str, models=("primary-model", "small-fallback-model"),
             timeout_s: float = 20.0, budget) -> str:
    budget.check(tenant)                                  # raises if over today's token budget
    for model in models:
        for attempt in range(2):
            started = time.monotonic()
            try:
                resp = client.generate(model=model, prompt=prompt, timeout=timeout_s)
            except client.RateLimited:
                time.sleep(2 ** attempt)
                continue
            except (client.Timeout, client.ServerError):
                break                                     # try the next model
            budget.record(tenant, resp.input_tokens, resp.output_tokens, model)
            log.info("llm_call", extra={"tenant": tenant, "model": model,
                     "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:12],
                     "in": resp.input_tokens, "out": resp.output_tokens,
                     "ms": int((time.monotonic() - started) * 1000)})
            return resp.text
    raise ModelUnavailable("All models failed; show the fallback UI")
```

Note that it logs a hash of the prompt, not the prompt, and never the API key.

## Production checklist

- [ ] All model calls go through one gateway with keys from a secrets manager.
- [ ] Timeouts, retries on 429 and 5xx, a fallback, and a working product when the model is down.
- [ ] Per-tenant token or cost budgets and alerts on spend.
- [ ] Authorisation and tenant filtering happen before retrieval and outside the model.
- [ ] Outputs are validated (schema) and encoded before rendering; tools are least-privilege and confirm risky actions.
- [ ] An evaluation set runs in CI on every prompt, model or retrieval change.
- [ ] Provider data retention and residency are checked and documented.

## Common mistakes

- **Calling the provider from everywhere.** Keys spread, costs are invisible and switching models becomes a project.
- **No timeout.** A hung model call holds a worker and a user for minutes.
- **Trusting the model with authorisation.** "Only answer about this tenant" in a prompt is not access control.
- **Rendering raw output as HTML.** Injected content becomes cross-site scripting.
- **Shipping prompt changes without evals.** A small wording change quietly breaks a category of answers.
- **Logging full prompts with customer data.** Logs become a privacy incident.

## Summary

- An LLM is a slow, costly, rate-limited, steerable dependency: wrap it in a gateway with timeouts, fallbacks, budgets and logging.
- Stream long answers; queue heavy work; cache deterministic tasks.
- Retrieval is a data pipeline with permission filters applied outside the model.
- Validate structured output, limit tools, and assume prompt injection.
- Evaluate in CI and monitor cost, latency and quality per prompt version.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Chip Huyen, *AI Engineering: Building Applications with Foundation Models* (O'Reilly, 2025).
- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024).
- The ML/AI book in this repository, Part 13: [AI application architecture and observability](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/18-ai-application-architecture-and-observability) and [Full-stack AI apps](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/22-full-stack-ai-apps).

### Watch

- Andrej Karpathy, "Intro to Large Language Models" (2023), on YouTube: a one-hour grounding in what the dependency is.

### Reference

- OWASP, [Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/).
- [pgvector](https://github.com/pgvector/pgvector) for vector search inside PostgreSQL.
