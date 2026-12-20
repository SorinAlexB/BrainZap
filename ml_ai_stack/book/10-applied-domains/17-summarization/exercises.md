# Exercises: 10.17 Summarisation

Solutions are in [`solutions/summarization_solutions.py`](solutions/summarization_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: Luhn's 1958 summariser.** Write `luhn(sents, k)`: find the ten most frequent words longer than three letters and score sentences by the share of their words that are among them. How does it compare with centroid and lead on the test articles?
2. **Medium: tune MMR.** Write `best_lambda(articles, grid)` that picks λ by ROUGE-1 + ROUGE-2 on validation articles. Does the chosen λ still pick the weather sentence of step 3?
3. **Medium: query-focused summaries.** Write `query_focused(sents, query, k)`, MMR with relevance measured against a query instead of the whole document. Ask for "shares rose percent trading" and check what it returns.
4. **Easy: how abstractive is a summary?** Write `compression_ratio(summary, source)` and `novel_ngram_rate(summary, source, n=2)`. Compute both for the references and for the extractive summaries. What does a high novel-bigram rate tell you about the risk of hallucination?
