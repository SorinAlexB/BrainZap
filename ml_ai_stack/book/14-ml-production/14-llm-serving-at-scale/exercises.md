# Exercises: 14.14 LLM serving at scale

Solutions are in [`solutions/llm_fleet_solutions.py`](solutions/llm_fleet_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: size the fleet.** Write `gpus_for_concurrency(concurrent, avg_tokens, kv_per_token, gpu_gb, weights_gb)`. How many 80 GB GPUs, each holding a copy of the chapter's 8B model, does it take to keep 300 conversations of 2,000 tokens in flight? How many with an 8-bit KV cache?
2. **Medium: warm before the peak.** You know the spike in Step 3 starts at minute 10. Write `autoscale_with_floor(...)`, which adds a per-minute minimum replica count requested `cold_start_min` minutes ahead. With an 8-minute cold start and a floor of 8 replicas from minute 10 to 29, what are the worst queue and the replica-minutes, compared with the chapter's 2,400 and 662?
3. **Medium: cap the answers.** Write `cap_lengths(requests, cap)` and rerun continuous batching with a 256-token `max_tokens`. What happens to p99 latency, and what is the product cost of that cap?
4. **Hard: prefill takes slots too.** The chapter ignored the prompt. Write `continuous_with_prefill(requests, slots, prefill_steps)`, where a new request first spends `prefill_steps` steps in its slot before generating. Compare p50 latency for 0, 10 and 40 prefill steps. Why do servers split long prompts into chunks interleaved with decode steps (chunked prefill)?
