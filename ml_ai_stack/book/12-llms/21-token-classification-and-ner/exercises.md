# Exercises: 12.21 Token classification and named-entity recognition

Solutions are in [`solutions/ner_solutions.py`](solutions/ner_solutions.py) and are checked by the tests. Try each one before you look. The chapter code is importable as `ner_toolkit`.

1. **Easy: lenient or strict.** `bio_to_spans` treats an `I-X` after `O` as the start of an entity. Write `lenient_vs_strict_spans(tags)` returning those spans and a strict reading that drops any span not starting with `B-`. For `["O", "I-PER", "I-PER", "O"]` what does each give, and which would you pick for scoring?
2. **Easy: F1 per type.** Write `per_type_f1(gold, pred, types)` returning the exact-match F1 of each entity type separately. When would the per-type scores reveal something the micro-averaged F1 hides?
3. **Medium: how much does the loss skip.** Write `tokens_ignored(labels)` returning the fraction of positions labelled -100 in a batch from `encode_ner`, with `label_all_pieces=True` and with `False`. Explain the difference.
4. **Medium: repair without a model.** Write `greedy_repair(tags)` that turns every `I-X` not following `B-X` or `I-X` into `B-X`. Check the output has no invalid transition. Then explain how this differs from the Viterbi decode of the chapter (which uses the model's probabilities).
5. **Hard: how big is the grammar.** Count by brute force the number of valid IOB2 sequences of length 1 to 4 with our 9 tags (`n_valid_sequences`). Find a recurrence a(n) in terms of a(n-1) and a(n-2) that fits the four counts, and check it; the share of valid sequences among all 9^n shows how much the grammar constrains the output.
