# Exercises: 10.18 Information extraction and knowledge graphs

Solutions are in [`solutions/info_extraction_solutions.py`](solutions/info_extraction_solutions.py) and are checked by the tests. Try each one before you look.

1. **Medium: bootstrap patterns.** Write `bootstrap_patterns(sentences, seed_pairs)`: from 20 known born_in pairs, collect the words between the mentions in every sentence that mentions a known pair, keep phrases seen at least three times, use them to find new pairs, and repeat. Which phrases does it learn, and does any wrong phrase sneak in from the "none" sentences about related entities?
2. **Easy: per-relation F1.** Write `per_relation_f1(pred, gold)`. Which relation does the supervised classifier of step 3 handle worst on unseen phrasings, and why?
3. **Medium: at least one.** Write `at_least_one(world, sentences, predict)` that predicts a relation for an entity pair if any of its sentences is classified with it. Compare the pair-level precision of the distantly supervised classifier with and without this aggregation.
4. **Easy: a rule as a link predictor.** Write `rule_link_predictor(store, person)` that predicts the companies headquartered in the person's birth city. On the 60 hidden works_for facts of step 7, how often is the true employer among its predictions, and how does that compare with TransE's Hits@10?
5. **Hard: DistMult.** Write `distmult_score(model, h, r, t)` = Σ h·r·t, train it with the same loop, and compare with TransE. Show that it gives (a, r, b) and (b, r, a) the same score, and explain why that is a problem for works_for but not for a symmetric relation such as married_to.
