# Exercises: 14.14 ML and AI systems: MLOps, MLSecOps and AI architecture

1. **Easy: threat model.** Threat-model the orders assistant from the diagram using the OWASP Top 10 for LLM Applications and list a control for each threat.
2. **Medium: evaluation gate.** Build a small evaluation suite (20 tasks and 5 injection cases) and a CI gate that blocks regressions in quality, injection success and cost.
3. **Medium: drift.** For a simple tabular model, log input features in production (or a simulation), compute drift against training data weekly, and alert past a threshold.
4. **Hard: secure RAG.** Build retrieval with tenant filters, an allow-listed tool that uses the caller's permissions, and output checks, then show that an injected document cannot trigger the tool for another tenant.
