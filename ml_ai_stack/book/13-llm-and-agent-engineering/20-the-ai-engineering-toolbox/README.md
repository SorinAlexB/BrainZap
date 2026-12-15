# 13.20 The AI engineering toolbox

> Track: **Core** · Time: ~70 min · Prerequisites: [13.1 Prompting](../01-prompting/README.md), [13.3 Embeddings and vector search](../03-embeddings-and-vector-search/README.md), [13.7 The agent loop](../07-the-agent-loop/README.md), [13.18 AI application architecture and observability](../18-ai-application-architecture-and-observability/README.md)
>
> You will be able to: map the tools an AI engineer chooses between (model providers, routers, local runners, SDKs, frameworks, vector databases, observability and coding assistants), convert one conversation into the two common API message formats, route requests across providers by quality and price with fallback, and keep your app portable by depending on small interfaces instead of one vendor.

**Origin.** Hosted LLM APIs became mainstream with OpenAI's Chat Completions API in March 2023; its message format (a list of `role` and `content` pairs) was soon copied by other providers, routers and local servers as an "OpenAI-compatible" API ([OpenAI API reference](#references)). Anthropic's Messages API took a slightly different shape, with the system prompt as a separate field ([Anthropic API reference](#references)). Frameworks such as LangChain and LlamaIndex appeared in late 2022 to glue models to data and tools; the vendors' own agent SDKs followed in 2025.

## Why this matters

The model is one box in an AI application. Around it sit a dozen tool choices, and each comes with marketing that says it is the one you need. A new AI engineer either glues together everything a tutorial uses, or freezes. Both are expensive: the first ties your product to tools you do not understand, the second wastes weeks. What you need is a map of the categories, the one question that decides each choice, and the habit of hiding every vendor behind a small interface you own, so that switching a model or a database is a one-file change.

## Intuition

### What an AI engineer does

An AI engineer builds products on top of foundation models: they pick and evaluate models, write the prompts, retrieval and tools around them, measure quality, and run the result in production at an acceptable cost. They rarely train a model from scratch; that is the ML engineer's and the researcher's job ([Huyen 2025](#references)). Most of the work is software engineering plus evaluation.

### The map

```mermaid
flowchart TB
  U([User or calling app]):::client --> APP[Your application code]:::service
  APP -->|"chat request"| GW[Router or gateway]:::infra
  GW -->|"hosted API"| HP[(Hosted model providers)]:::infra
  GW -->|"local API"| LR[Local runner: Ollama, LM Studio, vLLM]:::infra
  APP -->|"embed and search"| VDB[(Vector database)]:::data
  APP -->|"traces, costs, scores"| OBS[Observability tool]:::note
  GW -.->|"429 or timeout: fall back"| HP
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Your code owns the request; models, vector stores and tracing are replaceable boxes behind it, and the router falls back when a provider fails.*

| Category | Examples (as of December 2026) | The question that decides |
| --- | --- | --- |
| Hosted model providers | OpenAI (GPT and o-series), Anthropic (Claude), Google (Gemini), Mistral, Cohere, DeepSeek, Qwen | Which model passes *your* evals at the lowest cost and latency? ([13.17](../17-evaluation-criteria-and-model-selection/README.md)) |
| Open-weight models | Meta Llama, Mistral, Qwen, Gemma, DeepSeek | Must the data or the model stay on your hardware? |
| Routers and gateways | OpenRouter, self-hosted gateways | Do you need many models behind one key, with fallback and spend limits? |
| Local runners and servers | Ollama, LM Studio (desktop), vLLM, Hugging Face Text Generation Inference (servers) | Laptop prototyping, or a GPU server under load? ([12.18](../../12-llms/18-inference-optimization/README.md)) |
| Model hubs | Hugging Face Hub (models, datasets, tasks, the Inference SDK), Transformers.js for running models in the browser | Where do you find, version and download weights? |
| SDKs | Each provider's official SDK, or plain HTTP | Do you want a thin typed client and nothing else? Usually yes. |
| Frameworks | LangChain and LangGraph, LlamaIndex, Haystack, RAGFlow | Does the framework save more code than it hides? |
| Agent SDKs | OpenAI Agents SDK, Claude Agent SDK, Google Agent Development Kit (ADK), Vertex AI Agent Builder | Do you want the vendor's agent loop, tools and tracing, and accept tighter coupling? |
| Vector databases | pgvector (Postgres), Chroma, Qdrant, Weaviate, Pinecone, LanceDB, FAISS (a library, not a database), MongoDB Atlas Vector Search, Supabase (managed Postgres with pgvector) | Do you already run Postgres or MongoDB? Start there; move only when numbers force you. |
| LLM observability and evals | Langfuse, LangSmith, Helicone, Arize Phoenix, PostHog, OpenTelemetry GenAI conventions; Ragas, DeepEval, Promptfoo for evals | Can you see every prompt, cost and score per request? ([13.18](../18-ai-application-architecture-and-observability/README.md)) |
| AI coding assistants | Claude Code, GitHub Copilot, Cursor, Windsurf, OpenCode, Replit, Devin | They write code; you still own review, tests and design. ([13.11](../11-coding-and-computer-use-agents/README.md)) |

Product names change fast. The categories and the deciding questions do not, which is why this chapter teaches those and keeps the names in one table.

### Using SDKs directly versus a framework

A framework gives you ready-made chains, retrievers and agent loops. It also adds abstractions between you and the prompt the model actually sees, and its own release cycle. A good default: call the provider SDK directly for the model, write your retrieval and agent loop yourself (you did in [13.4](../04-retrieval-augmented-generation/README.md) and [13.7](../07-the-agent-loop/README.md); each is a few dozen lines), and adopt a framework piece by piece when it clearly removes code you would otherwise maintain, such as document loaders for thirty file formats.

## The idea, precisely

**Two message formats.** Both formats carry the same conversation; they differ in where the system prompt lives.

| | Chat Completions style ("OpenAI-compatible") | System-field style (Anthropic Messages) |
| --- | --- | --- |
| System prompt | first item of `messages`, `role: "system"` | top-level `system` field |
| Turns | any order of `user` and `assistant` | must alternate, starting with `user` |
| Who speaks it | OpenAI, OpenRouter, Ollama, vLLM, many others | Anthropic |

OpenAI's newer Responses API and Google's Gemini API use further variations. Your own code should hold one internal format and convert at the edge.

**Cost of a call.** Providers bill per token, with separate prices for input and output, quoted in dollars per million tokens:

```text
cost = (tokens_in × price_in + tokens_out × price_out) / 1,000,000
```

Output tokens usually cost 3 to 5 times more than input tokens, so long answers dominate the bill even when prompts are long.

**Routing.** Given candidate models with an evaluation score q, a price p and a context window w, a simple router keeps the models with q ≥ q_min and w ≥ the prompt length, orders them by price, and tries them in order: the first is the cheapest good-enough model, the rest are fallbacks for rate limits (HTTP 429), timeouts and outages.

**Tracking end users.** Most provider APIs accept an opaque end-user id (a hash, never an email) with each request, which lets the provider's abuse systems act on one user instead of your whole API key; send one ([OpenAI safety best practices](#references)).

## Build it

The code is in [`src/ai_toolbox.py`](src/ai_toolbox.py).

### Step 1: one conversation, two formats

```python
from ai_toolbox import (FakeProvider, InMemoryVectorStore, ProviderError, Router, cost_usd,
                        estimate_tokens, retrieve_then_answer, to_chat_completions_format,
                        to_system_field_format)

conversation = [
    {"role": "system", "content": "You answer questions about invoices."},
    {"role": "user", "content": "What is invoice 42's total?"},
    {"role": "user", "content": "Answer in euros."},
]
print(to_chat_completions_format(conversation)["messages"][0]["role"])
anthropic_style = to_system_field_format(conversation)
print(anthropic_style["system"])
print(len(anthropic_style["messages"]), "turn:", anthropic_style["messages"][0]["content"].replace("\n\n", " | "))
```

Expected output:

```text
system
You answer questions about invoices.
1 turn: What is invoice 42's total? | Answer in euros.
```

The system-field format merged the two user messages into one turn, because that API requires alternating roles.

### Step 2: what a call costs

Take a request with 2,000 input tokens and 300 output tokens on a model priced at $3 per million input tokens and $15 per million output tokens (illustrative prices).

```python
one = cost_usd(2_000, 300, price_in=3.0, price_out=15.0)
print(f"one call: ${one:.4f}")
print(f"a million calls a month: ${one * 1_000_000:,.0f}")
print(f"share of cost from output: {300 * 15 / (2_000 * 3 + 300 * 15):.0%}")
```

Expected output:

```text
one call: $0.0105
a million calls a month: $10,500
share of cost from output: 43%
```

Seven times fewer output tokens than input tokens still make up 43% of the bill.

### Step 3: route by quality and price, with fallback

Three fake providers stand in for real APIs. The quality numbers are the scores each model got on *your* evaluation set. The cheap model is good enough; it fails on its second call (a rate limit), so the router falls back.

```python
small = FakeProvider("small", price_in=0.15, price_out=0.60, quality=0.81, context_window=8_000,
                     latency_ms=300, fails_on={2})
mid = FakeProvider("mid", price_in=1.00, price_out=4.00, quality=0.88, context_window=128_000, latency_ms=600)
big = FakeProvider("big", price_in=5.00, price_out=25.00, quality=0.93, context_window=200_000, latency_ms=1_400)

router = Router([big, mid, small], min_quality=0.80)
print([p.name for p in router.candidates(tokens_in=500)])
for question in ["Total of invoice 42?", "Total of invoice 43?", "Total of invoice 44?"]:
    out = router.complete([{"role": "user", "content": question}])
    print(out["provider"], f"${out['cost_usd']:.7f}")
print(router.trace[1])
```

Expected output:

```text
['small', 'mid', 'big']
small $0.0000067
mid $0.0000410
small $0.0000067
('small', 'failed: small: 429 rate limited')
```

Raising the bar changes the order, and a very long prompt removes the small model because it does not fit its context window:

```python
print([p.name for p in Router([big, mid, small], min_quality=0.90).candidates(500)])
print([p.name for p in router.candidates(tokens_in=50_000)])
```

Expected output:

```text
['big']
['mid', 'big']
```

### Step 4: depend on an interface, not a database

`retrieve_then_answer` knows only two things: a store with `upsert` and `query`, and a function that takes messages. Any vector database client can be wrapped to that shape. Here a toy embedding (letter counts for three letters) keeps the example readable.

```python
def embed(text):
    t = text.lower()
    return [t.count("a"), t.count("e"), t.count("o")]

store = InMemoryVectorStore(dim=3)
store.upsert("refund-policy", embed("refunds are paid within a month"), {"team": "billing"})
store.upsert("vacation-policy", embed("employees get vacation"), {"team": "hr"})
store.upsert("password-reset", embed("reset a password from the login page"), {"team": "support"})

result = retrieve_then_answer(store, embed, router.complete, "how are refunds paid", k=2)
print(result["sources"])
print(retrieve_then_answer(store, embed, router.complete, "how are refunds paid", k=2,
                           where={"team": "billing"})["sources"])
```

Expected output:

```text
['refund-policy', 'password-reset']
['refund-policy']
```

The `where` filter is how you enforce permissions in retrieval: filter by tenant or team *inside* the query, never after the model has seen the text.

## Use it

Real SDKs map onto the same shapes. These snippets are optional and need an API key and network access; they are not run by the book's checks.

```python
# no-run: needs `pip install anthropic openai` and API keys
import anthropic, openai

claude = anthropic.Anthropic()
reply = claude.messages.create(model="claude-sonnet-5-5", max_tokens=300,
                               **to_system_field_format(conversation))

# Any OpenAI-compatible server: OpenAI itself, OpenRouter, or a local Ollama.
local = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
reply = local.chat.completions.create(model="llama3.2", user="user-7f3a",  # hashed end-user id
                                      **to_chat_completions_format(conversation))
```

Model names in the snippet are examples; check each provider's current model list.

## Common mistakes

- **Building on a framework before writing the loop once yourself.** When the answer is wrong you cannot tell whether the prompt, the retriever or the framework's defaults are to blame. Print the final prompt the model receives.
- **Calling a provider SDK from fifty places.** Switching models then touches the whole codebase. Put one wrapper around every model call: it is where retries, fallback, cost logging and tracing live.
- **Choosing a vector database first.** Below a few million vectors, pgvector in the Postgres you already run is usually enough. Measure recall and latency on your data before adding a new system.
- **Comparing models by price per token alone.** A cheaper model that needs two retries, or writes twice as many tokens, costs more per *task*. Compare cost per successful task on your eval set.
- **Trusting a coding assistant's output unreviewed.** It is a fast junior colleague: run the tests, read the diff, and never let it handle secrets.

## Summary

- An AI engineer builds on foundation models: evaluation, prompts, retrieval, tools and operations, rarely training.
- Learn the categories and the one deciding question for each; names change, categories do not.
- Two message formats dominate: system prompt as the first message, or as a separate field with alternating turns. Hold one internal format and convert at the edge.
- Cost = input tokens × input price + output tokens × output price; output is the expensive half.
- Route to the cheapest model that passes your evals, fall back on 429s and timeouts, and keep a trace.
- Depend on small interfaces (a model call, a vector store) so a vendor is a replaceable part.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Anthropic. *Messages API reference*. https://docs.anthropic.com/en/api/messages
- OpenAI. *Chat Completions API reference*. https://platform.openai.com/docs/api-reference/chat
- OpenAI. *Safety best practices* (sending end-user ids). https://platform.openai.com/docs/guides/safety-best-practices
- OpenRouter. *API reference: an OpenAI-compatible endpoint for many models*. https://openrouter.ai/docs
- Ollama. *OpenAI compatibility*. https://github.com/ollama/ollama/blob/main/docs/openai.md
- Hugging Face. *Hub documentation* and *Transformers.js*. https://huggingface.co/docs
- pgvector. *Open-source vector similarity search for Postgres*. https://github.com/pgvector/pgvector
- Huyen, C. (2025). *AI Engineering: Building Applications with Foundation Models*. O'Reilly.
- OpenTelemetry. *Semantic conventions for generative AI*. https://opentelemetry.io/docs/specs/semconv/gen-ai/
