# Exercises: 13.23 Threat modelling and red-teaming AI applications

Solutions are in [`solutions/ai_threat_model_solutions.py`](solutions/ai_threat_model_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: how many attacks?** Write `attempts_for_halfwidth(p, halfwidth)` with the normal approximation n = z² p(1 − p)/h². How many attempts per category do you need for ±5 points around an ASR of 0.2? And for ±10?
2. **Medium: the supply chain.** The chapter's rules have no LLM03. Write `supply_chain_threats(system, third_party)`, which flags every third-party component (open weights, an MCP server, a package) that is a model or feeds one. Add an MCP server `web_fetch` that sends pages to the agent and check it is flagged.
3. **Medium: a verdict per category.** Write `release_verdict(a, b, min_attempts)` that compares two `campaign_summary` results and labels each category `better`, `worse`, `inconclusive` or `gap`. Apply it to the chapter's two releases.
4. **Hard: send what you may.** Blocking a whole request because it contains one email address is often too strict. Write `redact_for_destination(text, max_level)` that masks only the parts above the destination's level. What does `"Refund anna@example.com, card 4111 1111 1111 1111"` become for a destination approved up to `internal`? Name one kind of sensitive data these patterns would miss.
