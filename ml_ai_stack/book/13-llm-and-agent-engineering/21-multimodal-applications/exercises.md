# Exercises: 13.21 Multimodal applications

Solutions are in [`solutions/multimodal_app_solutions.py`](solutions/multimodal_app_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: the screenshot bill.** Write `batch_image_cost(sizes, price_in_per_mtok)` with the area scheme. What do 10,000 full-HD screenshots cost at $3 per million input tokens, and what if you first halve both sides?
2. **Medium: score hearing, not formatting.** Write `normalize_transcript(text)` (lower-case, strip punctuation, turn "two hundred" and "twenty five" into digits) and `normalized_wer(reference, hypothesis)`. Show that "Please transfer two hundred euros." and "please transfer 200 euros" score 0.
3. **Medium: sampling under a budget.** Write `frames_within_budget(duration_s, tokens_per_frame, budget)`, which returns the densest interval among 0.5, 1, 2, 5, 10 and 30 seconds whose frames fit the token budget. For a 3-minute clip at 300 tokens a frame and a 20,000-token budget, which interval do you get?
4. **Hard: chunks for speech.** Text-to-speech sounds best on whole sentences, but waiting for the whole answer is slow. Write `speakable_chunks(tokens, min_chars)` that cuts the streamed LLM text after a sentence end, or after a comma or semicolon once the chunk has at least `min_chars` characters. Run it on `["Sure", ",", " your", " order", " 42", " ships", " today", ".", " It", " arrives", " on", " Friday", ",", " before", " noon", "."]` and explain the trade-off `min_chars` controls.
