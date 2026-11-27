# Exercises: 17.1 A history of AI

Written answers and code are in [`solutions/aihistory_solutions.py`](solutions/aihistory_solutions.py); the code is checked by the tests. Try each one first.

1. **Easy: prove it.** Show that no weights w₁, w₂, b make a threshold unit compute XOR.
2. **Easy: audit the timeline.** Write `citation_keys_unique_and_sorted()` that checks that the chapter's `TIMELINE` is in chronological order and that every event carries a source key. Then look up two of the sources yourself and confirm the year.
3. **Medium: count what a perceptron can learn.** For two binary inputs there are 16 Boolean functions. Write `count_separable_boolean_functions(2)` that trains a perceptron on each and counts those it learns. Which two does it fail on? What is the count for three inputs, and why does it not reach 256?
4. **Medium: the mistake bound.** Write `mistake_bound(points, direction)` returning (R² + 1)/γ² for separable data and use it to check the perceptron's mistake count on three random data sets.
5. **Hard (written): ideas or compute?** For AlexNet (2012) and the Transformer (2017), say whether ideas, data and compute, or expectations did most of the new work, and give a reason.
6. **Hard: ELIZA.** Implement `eliza_reply(text)`: a few regular-expression rules that capture part of the user's sentence, swap first and second person pronouns ("my" to "your") and fill a template. Test three sentences. What does the program understand?
