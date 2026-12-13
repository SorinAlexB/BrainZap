# Exercises: 4.8 Expert systems and fuzzy logic

Solutions are in [`solutions/expert_fuzzy_solutions.py`](solutions/expert_fuzzy_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: certainty factors by hand.** Compute `combine_cf(0.5, 0.4)` and `combine_cf(0.5, -0.2)` on paper. Then compute what a rule with CF 0.8 contributes when its premises have CFs 0.9 and 0.6. Check with the code.
2. **Easy: fuzzify by hand.** For the fan controller of this chapter, with temperature 17 °C and humidity 40%, write the degree of every temperature and humidity term and the firing strength of each of the four rules. Confirm with `MamdaniSystem.firing_strengths`.
3. **Medium: what must I ask?** Write `needed_evidence(rules, hypothesis)` that returns the set of conditions that can influence a hypothesis but are not concluded by any rule: the questions a backward-chaining system would put to the user. Test it on the car-diagnosis rules.
4. **Medium: Sugeno instead of Mamdani.** Build a zero-order Sugeno controller from the same four rules with output constants 17, 50, 83, 83 and find the largest difference from the Mamdani output over a temperature sweep at humidity 60%. Why are the two so close here, and where would they differ more?
5. **Hard: algebra of evidence.** Show that for x, y in [0, 1], 1 − combine(x, y) = (1 − x)(1 − y), and use it to prove that combining positive CFs is associative, never exceeds 1, and equals the "at least one cause" probability for independent causes. Then check numerically that the mixed-sign rule is also order independent, and say what `combine_cf(1, -1)` must return.
