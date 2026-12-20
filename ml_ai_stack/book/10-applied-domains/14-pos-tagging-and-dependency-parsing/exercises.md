# Exercises: 10.14 Part-of-speech tagging and dependency parsing

Solutions are in [`solutions/syntax_parsing_solutions.py`](solutions/syntax_parsing_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: a suffix fallback.** Write `SuffixTagger`, a most-frequent tagger that, for an unknown word, uses the most frequent tag of its longest suffix (up to four letters) seen in training. Train on 100 sentences and compare its accuracy on unseen words with the plain baseline.
2. **Easy: where the parser goes wrong.** Write `accuracy_by_label(pred_heads, gold_heads, gold_labels)` that returns head accuracy per gold label. Which relations are hardest for the parsers of step 4, and why?
3. **Medium: replaying transitions.** Write `tree_from_transitions(actions, n)` that applies a list of (action, label) pairs to a sentence of n words and returns (heads, labels). Check that it inverts the oracle on the whole treebank.
4. **Hard: Eisner's algorithm.** Write `eisner(scores)` that returns the highest-scoring *projective* tree in O(n³) with complete and incomplete spans. Verify it against brute force on random 4-word score matrices, and compare its score with Chu-Liu-Edmonds: when can the two differ?
5. **Medium: dependency paths.** Write `dependency_path(heads, i, j)` that returns the words on the tree path between i and j through their lowest common ancestor. Relation extraction uses this path ("bob → founded → company") as its main feature; see [10.18](../18-information-extraction-and-knowledge-graphs/README.md).
