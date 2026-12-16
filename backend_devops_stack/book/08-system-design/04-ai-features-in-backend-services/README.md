# 8.4 AI features in backend services

> Track: **Deep** · Time: ~35 min · Prerequisites: [3.1 Anatomy of a production service](../../03-backend-services/01-anatomy-of-a-production-service/README.md), [7.8 Resilience patterns](../../07-architecture/08-resilience-patterns/README.md)
>
> You will be able to: explain tokens, context windows and per-token pricing well enough to budget a feature; add an LLM-powered feature to an existing backend as a well-behaved dependency, with a model gateway, streaming, timeouts and fallbacks, cost and rate budgets; get validated structured output; build tenant-safe retrieval with pgvector and hybrid search; expose your API to agents through function calling and an MCP server; evaluate in CI; and use AI coding assistants in your own workflow without lowering the bar for review.

## Why this matters

Summaries, search that understands questions, drafting replies, classifying tickets, extracting fields from documents: most products now ship at least one feature that calls a large language model. To a backend engineer an LLM is an unusual dependency: slow (seconds), expensive per call, non-deterministic, rate-limited, and able to be steered by the very text you send it. The usual production disciplines still apply, plus a few new ones. This chapter covers the backend side; the ML/AI book in this repository covers the models and prompts in depth.

## The essentials

### What you are calling: tokens, context windows and price

A large language model (LLM) reads and writes **tokens**, pieces of words from a fixed vocabulary of tens of thousands to a few hundred thousand entries. In English a token averages about four characters, roughly three quarters of a word; code, other languages and unusual strings use more tokens for the same text. Everything about the dependency is counted in tokens:

- **The context window** is the most tokens one call can hold, the prompt and the answer together. Current frontier models offer from about 128,000 to over a million tokens (as of December 2026). A big window is not free memory: you pay for every token in it on every call, latency grows with it, and models use facts in the middle of a long context less reliably than facts at the start or end.
- **Price** is per million input tokens and per million output tokens, and output costs several times more than input. A call costs `input_tokens × input_price + output_tokens × output_price`. Cached prompt prefixes and batch APIs are discounted.
- **Latency** has two parts: time to first token, which grows with the prompt, and time per output token, which is roughly constant. A 600-token answer at 50 tokens a second takes 12 seconds whatever the prompt length, which is why long answers are streamed.
- **Model APIs** are stateless HTTP calls. You send the whole conversation every time, as a list of messages with roles (system instructions, user, assistant, tool results), plus parameters such as the maximum output tokens and the temperature (randomness). Providers differ in the details, so a gateway that hides them pays for itself the first time you switch.

A quick budget makes the decision concrete. A ticket-summary feature with a 3,000-token prompt (instructions, the ticket, five retrieved articles) and a 300-token summary, called 200,000 times a month, uses 600 million input and 60 million output tokens. At an illustrative $3 per million input and $15 per million output that is $1,800 + $900 = $2,700 a month; a small model at a tenth of the price costs $270. Trimming the retrieved context from five articles to two cuts the input side by about a third. Do this arithmetic before you build, and log the real token counts after.

The model knows nothing about your data or anything after its training cutoff, and it produces fluent text whether or not it is right. That is why the rest of this chapter supplies context (retrieval), constrains the output (schemas, tools) and measures it (evaluations).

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

### Prompts and structured output

Treat a prompt as code: keep it in the repository (or a prompt registry), version it, review changes, and log which version served each request. A good backend prompt has a short system message with the role and the rules, the task, the data clearly delimited (for example inside tags, so the model can tell instructions from content), one or two examples of the desired output, and the output format. Ask for reasoning only when the task needs it, because reasoning tokens are output tokens you pay for. Techniques that hold up in practice: be explicit about what to do when the answer is not in the context ("reply UNKNOWN"), split a complex job into several smaller calls you can test separately, and prefer examples over adjectives ([ML/AI book 13.1](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/01-prompting)).

When code consumes the answer, do not parse prose. Most providers accept a **JSON Schema** and constrain decoding so the output always parses and has the required fields ("structured outputs"). It still does not guarantee the values are right: a valid `category` can be the wrong category. Validate the result as untrusted input with the same model class your API uses, reject or retry on failure, and keep enums small and closed so a bad value is easy to detect ([ML/AI book 13.2](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/02-structured-output)).

### Tools, agents and MCP

With **function calling** you describe tools to the model (a name, a description, a JSON Schema for the arguments). Instead of text, the model may answer "call `get_order` with `{"order_id": "A-1042"}`". Your code runs the tool and sends the result back, and the model continues. An **agent** is this loop repeated: the model chooses the next tool until it can answer or a limit stops it. Each tool is an API endpoint like any other: authorise it as the end user (never as a super-user service account), validate its arguments, make it idempotent, and require human confirmation for actions that move money, send messages or delete data. Bound the loop by steps, tokens and time, and log every tool call with the request's trace id ([ML/AI book 13.6](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/06-tool-use), [13.7](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/07-the-agent-loop)).

The **Model Context Protocol** (MCP) standardises how AI applications discover and call tools, read resources and use prompt templates from external servers, over JSON-RPC on standard input/output (local) or streamable HTTP (remote). Publishing an MCP server for your API lets any MCP-capable assistant, IDE or agent use your product without custom integration code. Treat it as a new public API surface: remote servers authenticate users with OAuth 2.1 as the specification requires, scope each tool to the user's permissions, rate-limit it, and expose only the operations you would expose in a public API ([ML/AI book 13.9](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/09-model-context-protocol)).

```mermaid
sequenceDiagram
  autonumber
  participant U as User in an AI assistant
  participant H as Assistant (MCP host)
  participant M as Your MCP server
  participant A as Your orders API
  U->>H: "Where is my order A-1042?"
  H->>M: tools/list (OAuth token of this user)
  M-->>H: get_order, cancel_order (with JSON Schemas)
  H->>H: model chooses get_order {"order_id": "A-1042"}
  H->>M: tools/call get_order
  M->>A: GET /orders/A-1042 as this user
  alt user owns the order
    A-->>M: 200 order JSON
    M-->>H: result
    H-->>U: "Shipped yesterday, arriving Friday"
  else not theirs, or token expired
    A-->>M: 403 or 401
    M-->>H: error result, no data
    H-->>U: "I can't see that order"
  end
  Note over H,M: cancel_order asks the user to confirm before the call
```

*The MCP server is a thin adapter over your existing API, and every call is authorised as the end user, so an injected instruction cannot reach data the user could not.*

### Security: the input is code-like

Prompt injection means text inside a document, email or web page can instruct the model. You cannot fully prevent it, so limit what it can do: least-privilege tools, no secrets in prompts, tenant filters outside the model, output encoding before rendering (model output is untrusted HTML), and allow-lists for any URLs the model can fetch. The OWASP Top 10 for LLM Applications lists the main risks ([6.4](../../06-security/04-threat-modelling/README.md), [ML/AI book 13.12](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/12-guardrails)). Check your provider's data retention terms before sending customer data, and redact what you do not need.

### AI in the development workflow

The same models also change how you build the backend. Coding assistants range from inline completion (GitHub Copilot) through AI-first editors (Cursor, Google's Antigravity) to agents that read the repository, run commands and tests, and open pull requests (Claude Code, Copilot's coding agent, Gemini CLI); as of December 2026 most teams use more than one. They are strongest at well-specified, well-tested work: boilerplate, tests for existing behaviour, migrations between library versions, documentation from code, and explaining unfamiliar code. They are weakest where the spec lives in someone's head.

Four habits keep the quality bar where it was:

- **Give the assistant the context a new colleague would need.** A short instruction file in the repository (such as `CLAUDE.md` or `AGENTS.md`) with the build and test commands, conventions and no-go areas, small tasks with clear acceptance criteria, and a failing test as the definition of done.
- **Review AI-written code as you would a new contributor's pull request**, not less carefully because it looks fluent. Check that the tests test the behaviour rather than the implementation, look for invented APIs and silently swallowed errors, and run the same linters, type checks and security scanners as for human code ([1.5](../../01-foundations/05-git-workflows-and-code-review/README.md)).
- **Protect secrets and data.** Never paste secrets or customer data into a prompt. Use organisation plans whose terms exclude training on your code, and restrict which commands an agent may run.
- **Use AI reviewers as a second pair of eyes, not the approver.** Automated review bots catch real bugs and style issues; a person still owns the merge.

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

**Structured output, validated.** The schema goes to the provider, and the same Pydantic model validates the answer (Pydantic v2):

```python
from enum import Enum
from pydantic import BaseModel, Field, ValidationError

class Category(str, Enum):
    billing = "billing"
    bug = "bug"
    how_to = "how_to"
    other = "other"

class Triage(BaseModel):
    category: Category
    urgent: bool
    summary: str = Field(max_length=280)

schema = Triage.model_json_schema()       # pass to the provider's structured-output option

def parse_triage(raw: str) -> Triage | None:
    try:
        return Triage.model_validate_json(raw)
    except ValidationError:
        return None                       # count it, retry once, then route to a human
```

**Tenant-safe hybrid retrieval in PostgreSQL** with [pgvector](https://github.com/pgvector/pgvector) and full-text search, merged with reciprocal rank fusion (the dimension must match your embedding model):

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
  id         bigserial PRIMARY KEY,
  tenant_id  uuid   NOT NULL,
  doc_id     bigint NOT NULL,
  body       text   NOT NULL,
  embedding  vector(1024) NOT NULL,
  tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED
);
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON chunks USING gin (tsv);
CREATE INDEX ON chunks (tenant_id);

-- $1 tenant id from the session (never from the model), $2 query embedding, $3 query text
WITH semantic AS (
  SELECT id, row_number() OVER (ORDER BY embedding <=> $2) AS r
  FROM chunks WHERE tenant_id = $1
  ORDER BY embedding <=> $2 LIMIT 40
), keyword AS (
  SELECT id, row_number() OVER (ORDER BY ts_rank(tsv, q) DESC) AS r
  FROM chunks, websearch_to_tsquery('english', $3) AS q
  WHERE tenant_id = $1 AND tsv @@ q
  ORDER BY ts_rank(tsv, q) DESC LIMIT 40
)
SELECT c.id, c.doc_id, c.body,
       coalesce(1.0 / (60 + s.r), 0) + coalesce(1.0 / (60 + k.r), 0) AS score
FROM chunks c
LEFT JOIN semantic s ON s.id = c.id
LEFT JOIN keyword  k ON k.id = c.id
WHERE s.id IS NOT NULL OR k.id IS NOT NULL
ORDER BY score DESC
LIMIT 8;
```

The tenant filter sits in SQL, from the authenticated session. With an approximate (HNSW) index a very selective filter can return fewer rows than asked for; for many small tenants, raise `hnsw.ef_search`, enable pgvector's iterative index scans (0.8 and later), or partition by tenant. Keep `chunks` in sync with the source table through an outbox or change data capture ([4.8](../../04-data/08-schema-evolution-and-cdc/README.md)), and re-embed everything when you change the embedding model, because vectors from two models are not comparable.

**Your API as an MCP server**, using the official Python SDK's `FastMCP` helper (the client and token handling are your existing code):

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("orders")

@mcp.tool()
async def get_order(order_id: str) -> dict:
    """Look up one of the signed-in user's orders by its id, for example A-1042."""
    user = current_user()                          # from the verified OAuth access token
    return await orders_api.get(order_id, as_user=user)   # the API enforces ownership

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
```

The docstring and the type hints become the tool's description and schema, which is what the model reads when it decides to call it, so write them for that reader.

**An evaluation that runs in CI** like any other test: properties, not exact strings.

```python
import json, pathlib, pytest

CASES = [json.loads(l) for l in pathlib.Path("evals/triage.jsonl").read_text().splitlines()]

@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_triage(case):
    result = parse_triage(triage_model(case["ticket"]))     # the production code path
    assert result is not None, "output did not match the schema"
    assert result.category.value == case["expected_category"]
    assert case.get("order_id", "") in result.summary

def test_overall_accuracy(results_cache):
    assert results_cache.accuracy >= 0.90                   # agreed bar, raised over time
```

## Production checklist

- [ ] All model calls go through one gateway with keys from a secrets manager.
- [ ] Timeouts, retries on 429 and 5xx, a fallback, and a working product when the model is down.
- [ ] Per-tenant token or cost budgets and alerts on spend.
- [ ] Authorisation and tenant filtering happen before retrieval and outside the model.
- [ ] Outputs are validated (schema) and encoded before rendering; tools are least-privilege and confirm risky actions.
- [ ] An evaluation set runs in CI on every prompt, model or retrieval change.
- [ ] Provider data retention and residency are checked and documented.
- [ ] Prompts are versioned and every response logs the prompt version, model and token counts.
- [ ] Structured outputs are validated with the same types the API uses; failures are counted.
- [ ] Every tool and MCP operation authorises as the end user, is rate-limited, and confirms risky actions.
- [ ] The vector index is kept in sync with its source and is rebuilt when the embedding model changes.
- [ ] AI-written code goes through the same review, tests and scanners as human code.

## Common mistakes

- **Calling the provider from everywhere.** Keys spread, costs are invisible and switching models becomes a project.
- **No timeout.** A hung model call holds a worker and a user for minutes.
- **Trusting the model with authorisation.** "Only answer about this tenant" in a prompt is not access control.
- **Rendering raw output as HTML.** Injected content becomes cross-site scripting.
- **Shipping prompt changes without evals.** A small wording change quietly breaks a category of answers.
- **Logging full prompts with customer data.** Logs become a privacy incident.
- **Stuffing the context window.** Twenty retrieved documents cost more, answer slower and often answer worse than the best four.
- **An MCP server with a service account.** Every user of every assistant then acts with full rights; authorise as the user.
- **Merging an assistant's pull request because the tests pass.** It may have changed the tests.

## Summary

- An LLM is a slow, costly, rate-limited, steerable dependency: wrap it in a gateway with timeouts, fallbacks, budgets and logging.
- Stream long answers; queue heavy work; cache deterministic tasks.
- Retrieval is a data pipeline with permission filters applied outside the model.
- Validate structured output, limit tools, and assume prompt injection.
- Evaluate in CI and monitor cost, latency and quality per prompt version.
- Budget in tokens: price = input × input rate + output × output rate, and latency grows with output length.
- Retrieval in PostgreSQL: pgvector plus full-text search, fused, filtered by tenant in SQL.
- Function calling and MCP make your API available to agents; authorise every call as the end user.
- AI coding assistants speed up well-specified work; their output gets the same review as anyone's.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Chip Huyen, *AI Engineering: Building Applications with Foundation Models* (O'Reilly, 2025).
- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024).
- John Berryman and Albert Ziegler, *Prompt Engineering for LLMs* (O'Reilly, 2024).
- The ML/AI book in this repository, Part 13: [AI application architecture and observability](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/18-ai-application-architecture-and-observability) and [Full-stack AI apps](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/22-full-stack-ai-apps).

### Watch

- Andrej Karpathy, "Intro to Large Language Models" (2023), on YouTube: a one-hour grounding in what the dependency is.

### Reference

- OWASP, [Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/).
- [pgvector](https://github.com/pgvector/pgvector) for vector search inside PostgreSQL.
- [Model Context Protocol specification](https://modelcontextprotocol.io/specification) and the [Python SDK](https://github.com/modelcontextprotocol/python-sdk).
- [JSON Schema](https://json-schema.org/) and [Pydantic](https://docs.pydantic.dev/latest/).
