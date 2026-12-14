# Exercises: 0.1 How to use this book

Solutions are in [`solutions/how_to_use_solutions.py`](solutions/how_to_use_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: schedule by hand.** A new card is in box 0. You review it on 2026-03-01 and get it wrong, then review it each time it falls due and get it right three times in a row. Using `INTERVALS = (1, 2, 4, 8, 16, 32)`, write down every review date and the box after each review. Then check your answer with `review` from `src/spaced_repetition.py`.
2. **Easy: no off-by-one.** Write `answer_text(question)` that returns the text of the correct choice of a question dict from `quiz.yaml`. Use it to print the correct answer of every question in this chapter's quiz.
3. **Medium: predict your workload.** You add `new_per_day` new cards every day for `days` days, and you always answer correctly. Write `reviews_per_day(new_per_day, days)` that returns a list with the number of reviews due on each day (day 0 to day `days - 1`). A new card is first reviewed on the day you add it, and after that follows the rule of `review`: up one box, then wait that box's interval. For `new_per_day=10, days=8` the answer is `[10, 10, 20, 20, 20, 20, 30, 30]`. Explain why the daily load grows much more slowly than the deck.
4. **Hard: SM-2.** The SuperMemo-2 algorithm (Woźniak; see the references in [0.1](README.md#references)) replaces boxes with an *easiness factor* EF per card. Write `sm2(quality, repetitions, interval, ef)` that takes your answer quality (an integer 0 to 5) and the card's state and returns the new `(repetitions, interval, ef)`, with this rule:
   - If `quality >= 3` (remembered): the new interval is 1 if `repetitions == 0`, 6 if `repetitions == 1`, otherwise `ceil(interval * ef)`; add 1 to `repetitions`; then update `ef = ef + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))` and never let it fall below 1.3.
   - If `quality < 3` (forgotten): `repetitions = 0`, `interval = 1`, and `ef` is unchanged.
   Starting from `(0, 0, 2.5)`, what intervals do five answers of quality 4 give? Why does quality 4 leave EF unchanged?
5. **Medium, written: plan your week.** Choose a track and a weekly pace. Write down which days you will read, how long each session is, and when you will do your Anki reviews. Use `weeks_needed` to estimate when you will finish Part 2.
