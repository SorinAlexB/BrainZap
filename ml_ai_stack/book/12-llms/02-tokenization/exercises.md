# Exercises: 12.2 Tokenization and byte-pair encoding

Solutions are in [`solutions/bpe_tokenizer_solutions.py`](solutions/bpe_tokenizer_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: two merges by hand.** A corpus has the chunks "cat" 4 times, "cats" 3 times and "hat" 5 times. Count the adjacent pairs, perform the first BPE merge, recount, and perform the second. How is each chunk segmented after two merges? Then write `train_merges_strings(word_counts, n_merges)` and check your answer.
2. **Easy: bytes are the worst case.** How many UTF-8 bytes are "hello", "naïve", "日本" and "🦊"? Explain why a byte-level BPE tokenizer can never produce more tokens than a string has bytes, whatever it was trained on.
3. **Medium: two encoders, one answer.** Write `naive_encode(tok, chunk)` that applies every learned merge to the chunk's bytes in training order, one after another. Test that it gives exactly the same ids as `tok.encode` on many chunks. Why is merging by rank (lowest merge id first) equivalent?
4. **Medium: training pairs.** A language model trains on (input, target) pairs where the target is the input shifted by one token. Write `sliding_windows(ids, context, stride)` returning two tensors of shape (number of windows, context). What happens to overlap and to the number of windows when stride = context versus stride = 1?
5. **Hard: streaming decode.** A chat interface shows tokens as they are generated. Decoding each token on its own prints U+FFFD for multi-byte characters split across tokens. Write a `StreamingDecoder` with `push(token_id) -> str` that only ever returns complete characters, buffering incomplete bytes, and `flush()`. Test it on "naïve café 🦊 日本".
