# Part 13: LLM and agent engineering

This part is about building applications on top of language models, and measuring them. You write and score prompts, force structured output, search with embeddings, ground answers with retrieval-augmented generation, give models tools, run the agent loop, manage memory and context, connect to the Model Context Protocol, and defend against prompt injection. Evaluation and cost close the part, and the capstone ties it together in a RAG agent with evals. Four further chapters cover planning an application, choosing models and criteria, architecture and observability, and user feedback; 13.16 to 13.19 can be read before the capstone. The last four turn it into shipped products: the toolbox of providers, gateways and vector stores, multimodal input, full-stack streaming apps with limits and budgets, and threat modelling with red teaming. A last Deep chapter, 13.24, trains a model to use tools: tool-use traces, Toolformer-style filtering and rejection-sampling fine-tuning. Eighteen chapters are Core; six are Deep.

## What you will be able to do

- Score a prompt on a labelled set with an uncertainty estimate and compare two prompts fairly.
- Specify and validate structured output with JSON Schema, with a bounded repair loop.
- Build a retriever with embeddings, evaluate it with recall@k, and diagnose RAG failures as retrieval or generation errors.
- Write a tool-calling executor and an agent loop with budgets, memory and a protocol boundary.
- Treat all text in the context window as untrusted, and design guardrails that limit capabilities.
- Evaluate an LLM application with golden sets, judges and bootstrap intervals, and estimate its cost and latency.
- Ship it: route between providers with fallback, handle images and audio, stream answers with cancellation and budgets, and threat-model and red-team the result.
- Train a model to use a tool from filtered and self-generated traces, with the tool's output masked out of the loss.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 13.1 | [Prompting](01-prompting/README.md) | Core | ~75 min |
| 13.2 | [Structured output](02-structured-output/README.md) | Core | ~75 min |
| 13.3 | [Embeddings and vector search](03-embeddings-and-vector-search/README.md) | Core | ~80 min |
| 13.4 | [Retrieval-augmented generation](04-retrieval-augmented-generation/README.md) | Core | ~90 min |
| 13.5 | [Advanced RAG: reranking, hybrid search, chunking](05-advanced-rag/README.md) | Deep | ~90 min |
| 13.6 | [Tool use and function calling](06-tool-use/README.md) | Core | ~75 min |
| 13.7 | [The agent loop](07-the-agent-loop/README.md) | Core | ~75 min |
| 13.8 | [Memory and context engineering](08-memory-and-context-engineering/README.md) | Core | ~75 min |
| 13.9 | [The Model Context Protocol](09-model-context-protocol/README.md) | Core | ~75 min |
| 13.10 | [Multi-agent systems](10-multi-agent-systems/README.md) | Deep | ~75 min |
| 13.11 | [Coding and computer-use agents](11-coding-and-computer-use-agents/README.md) | Deep | ~80 min |
| 13.12 | [Guardrails and prompt injection](12-guardrails/README.md) | Core | ~75 min |
| 13.13 | [Evaluating LLM apps and agents](13-evaluating-agents/README.md) | Core | ~80 min |
| 13.14 | [Cost and latency](14-cost-and-latency/README.md) | Deep | ~75 min |
| 13.15 | [Capstone: a RAG agent with evals](15-capstone-rag-agent/README.md) | Core | ~75 min |
| 13.16 | [Planning an AI application](16-planning-an-ai-application/README.md) | Core | ~60 min |
| 13.17 | [Evaluation criteria and model selection](17-evaluation-criteria-and-model-selection/README.md) | Core | ~100 min |
| 13.18 | [AI application architecture and observability](18-ai-application-architecture-and-observability/README.md) | Core | ~80 min |
| 13.19 | [User feedback for AI applications](19-user-feedback/README.md) | Deep | ~70 min |
| 13.20 | [The AI engineering toolbox](20-the-ai-engineering-toolbox/README.md) | Core | ~70 min |
| 13.21 | [Multimodal applications](21-multimodal-applications/README.md) | Core | ~70 min |
| 13.22 | [Full-stack AI apps](22-full-stack-ai-apps/README.md) | Core | ~60 min |
| 13.23 | [Threat modelling and red-teaming AI applications](23-threat-modelling-and-red-teaming/README.md) | Core | ~60 min |
| 13.24 | [Training models to use tools](24-training-models-to-use-tools/README.md) | Deep | ~80 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (13.5, 13.10, 13.11, 13.14, 13.19, 13.24); no Core chapter in this part depends on them, and the one Core chapter elsewhere that mentions 13.10 (15.16) only points to it as further reading.

## Placement check

This part assumes Part 12 (how LLMs work, decoding and fine-tuning) and Part 5 (data work). If you have shipped an LLM application with retrieval or tools and evaluated it on a labelled set, take [placement.yaml](placement.yaml) (10 questions, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read 13.12 and 13.13 anyway if you have not designed defenses against prompt injection or computed confidence intervals for evals, then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) from memory. It has 26 questions: 20 on the Core chapters and 6 marked "(Deep track)" on 13.5, 13.10, 13.11, 13.14, 13.19 and 13.24. On the Fast track (Deep chapters skipped), answer the 20 non-Deep questions and go on with 17 or more right. If you read every chapter, answer all 26 and go on with 22 or more right. Otherwise, reread the chapters named in the `why` of the questions you missed, then go on to [Part 14: ML engineering and production](../14-ml-production/01-reproducibility/README.md).

## After this part

[Part 14: ML engineering and production](../14-ml-production/01-reproducibility/README.md) covers serving and monitoring, [Part 15](../15-system-design/01-reliability-scalability-maintainability/README.md) designs larger systems around these components, and 15.16 revisits agent design patterns.
