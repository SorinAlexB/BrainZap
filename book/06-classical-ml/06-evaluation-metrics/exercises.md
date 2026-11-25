# Exercises: 6.6 Evaluation metrics

Solutions are in [`solutions/metrics_solutions.py`](solutions/metrics_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: precision depends on prevalence.** Write `precision_from_rates(recall, fpr, prevalence)` from Bayes' rule. A screening test has 90% recall and a 5% false-positive rate. What is its precision when 1%, 10%, and 50% of people have the condition?
2. **Easy: what AUC ignores.** Explain why AUC is unchanged when you replace the scores s by exp(s), and why AUC(−s) = 1 − AUC(s). Confirm both with `auc_symmetries(y, s)` on the chapter's data. What would you conclude from a model with AUC 0.3?
3. **Medium: a recall target.** Regulators require that at least 80% of fraud cases are flagged. Write `threshold_for_recall(y, score, target)` returning the highest threshold that meets the target, with the recall and precision there. Why is the highest such threshold the right one?
4. **Medium: costs by search.** Write `best_threshold_by_cost(y, p, c_fp, c_fn)` that tries every distinct score as a threshold and returns the cheapest, with its total cost. On the chapter's test set with c_FP = 1 and c_FN = 10, how close is it to 1/11? Why should you not simply use the threshold found this way on the test set?
5. **Hard: error bars for AUC.** Write `bootstrap_auc_ci(y, score, n_boot, level, seed, score_b=None)` giving a percentile bootstrap interval for the AUC, and, when a second model's scores are passed, for the paired difference AUC(a) − AUC(b). Is logistic regression's AUC advantage over naive Bayes in the chapter larger than the noise? Why is the paired interval narrower than what you would get by comparing two separate intervals?
