# 0.1 How to use this book

> Track: **Core** · Time: ~45 min · Prerequisites: none
>
> You will be able to: choose a track and a weekly pace, find your way around any chapter, take quizzes and placement checks, review with the Anki deck, and run a small spaced-repetition scheduler in Python.

**Origin.** The two study habits this book is built around are old. Hermann Ebbinghaus measured forgetting and the benefit of spreading out practice in *Über das Gedächtnis* (1885). Sebastian Leitner turned spacing into a simple card-box system in *So lernt man lernen* (1972). Modern reviews of the evidence are cited [below](#references).

## Why this matters

This book goes from "what is a variable" to Transformers, agents and ML system design: more than 200 chapters. Reading all of that once, start to finish, is the slowest way to learn it. Most of what you read once is gone within weeks. Two choices decide whether the hours you put in stay with you: *which* chapters you read (the track), and *how* you review them (retrieval and spacing). This chapter sets up both.

## Intuition

Think of the book as a map with two routes and a set of checkpoints.

- **Two routes.** Every chapter is marked **Core** or **Deep**. The Core chapters alone form a complete path to the end. Deep chapters are side trails: proofs, theory, less common methods.
- **Checkpoints.** Each part starts with a **placement check** ("do I already know this?") and ends with a **checkpoint** ("did I learn it?").
- **A loop inside every chapter.** Read a little, run the code, test yourself, practise, and come back later to review.

```mermaid
flowchart LR
    P[Placement check] -->|low score| R[Read the chapter]
    P -->|high score| C[Part checkpoint]
    R --> RUN[Run the code or notebook]
    RUN --> Q[Quiz from memory]
    Q --> E[Exercises]
    E --> F[Flashcards into Anki]
    F --> N[Next chapter]
    N --> C
    F -.->|days later| REV[Spaced review]
```

## The idea, precisely

### Tracks

| Track | What you read | Who it is for |
| --- | --- | --- |
| **Fast track** | Core chapters only | You want working skill as fast as possible: build, train, evaluate, ship. |
| **Full track** | Core and Deep chapters | You want to read research papers, do interviews at research labs, or simply like theory. |

The rule that makes the Fast track safe: **a Core chapter never requires a Deep chapter.** When a Core chapter needs one idea from a Deep chapter, it explains that idea briefly in place and links to the Deep chapter for more. You can switch tracks at any time; a Deep chapter is always a good thing to read *after* its Core neighbours.

Every chapter states its track in the first line, the **track badge**:

```text
> Track: **Core** · Time: ~60 min · Prerequisites: 0.4 Python basics, ...
```

The time is for a first careful read with the code. Exercises usually take about as long again. Prerequisites link to the exact chapters you need; if a link points to a chapter you have not read, read that one first or at least its Summary.

The full table of contents, with every chapter's track, is [tools/roadmap.yaml](../../../tools/roadmap.yaml).

### Placement checks and checkpoints

Every part folder has two question files, in the same format as chapter quizzes:

- `placement.yaml`: take it **before** the part, with no preparation. If you score about **80% or more**, you probably know the part. Skim the chapters behind the questions you missed, then go to the checkpoint. If you score lower, read the part.
- `checkpoint.yaml`: take it **after** the part. Below 80%, the `why` of each missed question tells you which chapter to revisit.

Placement questions are different from checkpoint questions on purpose: retaking the same questions mostly measures whether you remember those questions.

### The anatomy of a chapter

Every chapter folder looks the same:

| File | What it is |
| --- | --- |
| `README.md` | The lesson. Everything else is generated from it or supports it. |
| `notebook.ipynb` | The same lesson as a Jupyter notebook with runnable cells. Generated from the README; edit the README, never the notebook. |
| `src/` | The chapter's from-scratch code, as Python modules you can import. |
| `tests/` | Tests that prove the code in `src/` and `solutions/` is correct. |
| `exercises.md` | Three to six exercises, from easy to hard. |
| `solutions/` | Reference solutions, checked by the tests. Written answers are in the module docstrings. |
| `quiz.yaml` | Multiple-choice questions and flashcards. |

Inside a README the sections always come in the same order: **Why this matters** (a situation where not knowing this hurts), **Intuition** (a small example, no heavy notation), **The idea, precisely** (definitions, formulas, derivations), **Build it** (code from scratch, step by step), **Use it** (the same thing with a standard library, compared with your version), **Common mistakes**, **Summary**, and **References**. The Summary is the part to reread when you review.

### Quizzes

A quiz file has two lists. `quiz:` holds questions:

```yaml
- q: "The question"
  choices: ["first", "second", "third", "fourth"]
  answer: 1          # 0-based index: 1 means "second"
  why: "Why second is right, and why the tempting wrong choice is wrong."
```

`answer` is a **0-based index**, the way Python counts: 0 is the first choice. `cards:` holds flashcards with a `front` and a `back`. Every wrong choice in a question is a real misconception, so read the `why` even when you got it right.

### Flashcards and Anki

[tools/build_flashcards.py](../../../tools/build_flashcards.py) collects the `cards:` of every chapter into one tab-separated file, `flashcards/brainzap.tsv`, with three columns: front, back, and a tag such as `brainzap::00-start-here::01-how-to-use-this-book`. To use it:

0. If `flashcards/brainzap.tsv` does not exist in your copy, create it with `python tools/build_flashcards.py`.
1. Install [Anki](https://apps.ankiweb.net/), a free flashcard program for Windows, macOS and Linux (AnkiMobile for iOS is paid; AnkiDroid for Android is free).
2. In Anki, choose **File > Import** and pick `flashcards/brainzap.tsv`. The first lines of the file tell Anki that the separator is a tab, that the text is not HTML, and that column 3 holds tags.
3. Choose the **Basic** note type and a deck, for example "BrainZap". Check that field 1 maps to Front, field 2 to Back, and column 3 to Tags. Import.
4. To study only what you have read, use the browser's tag search, for example `tag:brainzap::00-start-here*`, and make a filtered deck, or suspend cards from chapters you have not reached.

When the book adds cards, rebuild the file with `python tools/build_flashcards.py` and import it again. Anki recognises a note it already has by its first field (the front). On the import screen, choose to update or keep existing notes rather than duplicate them, so the cards you have studied keep their review history.

Review a little every day. Ten to twenty minutes daily keeps each card on the schedule the algorithm chose; one long session a week lets many cards go overdue and then crams them together.

### Why retrieval and spacing

Three findings shape the book:

- **Retrieval practice.** Roediger and Karpicke (2006) had students read short prose passages. Some reread them; others took recall tests instead. Five minutes later the rereaders did better. After two days and after one week the tested group remembered clearly more. Rereading *feels* effective because the text becomes familiar; recalling is what builds memory. This is why every chapter ends with a quiz you should take with the book closed.
- **Spacing.** In a large review of ten study techniques (see also the meta-analysis by [Cepeda et al., 2006](#references)), Dunlosky and colleagues (2013) rated only two as high utility: **practice testing** and **distributed practice** (spreading study out over time). Highlighting and rereading were rated low utility.
- **Worked examples, then fading.** Sweller and Cooper (1985) found that algebra students who studied worked examples solved similar problems faster and with fewer errors than students who had solved the same problems themselves. So each chapter shows one fully worked example, then a partly worked one, then leaves the rest to the exercises.

A **spaced-repetition** scheduler combines the first two: it quizzes you on each card around the time you would otherwise start to forget it, and waits longer each time you remember. You will build one now.

## Build it

The code is in [`src/spaced_repetition.py`](src/spaced_repetition.py). Import it rather than retyping it; reading it is part of the exercise.

### Step 1: read a quiz

```python
from spaced_repetition import load_quiz, grade

questions = load_quiz("quiz.yaml")
q = questions[1]
print(q["q"])
for i, choice in enumerate(q["choices"]):
    print(f"  {i}: {choice}")
```

Expected output:

```text
A quiz.yaml question has choices ["A", "B", "C", "D"] and `answer: 2`. Which choice is correct?
  0: A
  1: B
  2: C
  3: D
```

`enumerate` numbers the choices from 0, which is exactly the index `answer` uses.

### Step 2: grade yourself

Suppose you answered every question with choice 1:

```python
score, missed = grade(questions, [1] * len(questions))
print(f"{score}/{len(questions)} correct, missed questions {missed}")
```

Expected output:

```text
2/6 correct, missed questions [0, 1, 2, 3]
```

Take the real quiz later, from memory, and pass your own list.

### Step 3: schedule one card

A Leitner scheduler keeps each card in a numbered box. Box `b` waits `INTERVALS[b]` days before the next review. A correct answer moves the card up one box; a wrong answer sends it back to box 0.

```text
box:        0  1  2  3   4   5
wait days:  1  2  4  8  16  32
```

Follow one card through five reviews: right, right, wrong, right, right.

```python
from datetime import date
from spaced_repetition import Card, review, INTERVALS

card = Card("Big-O of `x in list`", "O(n)", due=date(2026, 1, 1))
today = card.due
for correct in [True, True, False, True, True]:
    card = review(card, correct, today)
    print(f"{today}  {'right' if correct else 'wrong'}  -> box {card.box}, next review {card.due}")
    today = card.due  # come back exactly when it is due
```

Expected output:

```text
2026-01-01  right  -> box 1, next review 2026-01-03
2026-01-03  right  -> box 2, next review 2026-01-07
2026-01-07  wrong  -> box 0, next review 2026-01-08
2026-01-08  right  -> box 1, next review 2026-01-10
2026-01-10  right  -> box 2, next review 2026-01-14
```

Each correct answer doubles the gap. The miss on 7 January resets it. A card you know well soon costs one review a month; a card you keep missing comes back daily until it sticks. That is the whole trick: your review time goes where your memory is weakest.

### Step 4: what is due today

```python
from spaced_repetition import due_cards

deck = [
    Card("venv", "an isolated Python environment", box=2, due=date(2026, 1, 5)),
    Card("ndarray", "NumPy's n-dimensional array", box=0, due=date(2026, 1, 3)),
    Card("broadcasting", "stretching size-1 axes to match shapes", box=4, due=date(2026, 2, 1)),
]
for c in due_cards(deck, today=date(2026, 1, 6)):
    print(c.front, "was due", c.due)
```

Expected output:

```text
ndarray was due 2026-01-03
venv was due 2026-01-05
```

Anki does the same job with a more refined algorithm, so you will not run this scheduler daily. Building it shows you what Anki is doing and why missing a card is not a failure: it is the scheduler doing its job.

### Step 5: plan your pace

Count the chapters in each track from the roadmap and turn hours per week into weeks.

```python
from pathlib import Path
import yaml
from spaced_repetition import weeks_needed

roadmap = yaml.safe_load(Path("../../../tools/roadmap.yaml").read_text(encoding="utf-8"))
chapters = [ch for part in roadmap["parts"] for ch in part["chapters"]]
core = sum(1 for ch in chapters if ch[2] == "C")
deep = sum(1 for ch in chapters if ch[2] == "D")
print(f"Core: {core}, Deep: {deep}")

HOURS_PER_CHAPTER = 2.0  # rough: one careful read plus exercises
for per_week in [4, 8, 12]:  # reading hours per week (sessions only, not review)
    fast = weeks_needed(core, HOURS_PER_CHAPTER, per_week)
    full = weeks_needed(core + deep, HOURS_PER_CHAPTER, per_week)
    print(f"{per_week:>2} reading h/week: Fast track ~{fast} weeks, Full track ~{full} weeks")
```

Expected output (the counts change if the roadmap changes):

```text
Core: 138, Deep: 82
 4 reading h/week: Fast track ~69 weeks, Full track ~110 weeks
 8 reading h/week: Fast track ~35 weeks, Full track ~55 weeks
12 reading h/week: Fast track ~23 weeks, Full track ~37 weeks
```

The loop uses reading hours, the time in chapter sessions; the daily review comes on top (see the schedule table below). Two hours per chapter is an average. Part 0 chapters go faster for many readers; some math and deep learning chapters take longer. Treat these as planning numbers, not deadlines.

## Use it

### Suggested weekly schedules

Pick the row that matches your week. "Review" means Anki plus retaking a quiz or two from earlier chapters.

| Pace | Weekly plan | Fast track |
| --- | --- | --- |
| 5 h/week | 2 sessions of 2 h (one chapter each), plus 10 min of review on 6 days | about 16 months |
| 10 h/week | 4 sessions of 2 h, plus 15 min of review daily | about 8 months |
| 15 h/week (intensive) | 6 sessions of 2 h, plus 20 min of review daily, one day off | about 5 months |

Within a session:

1. **5 min:** take yesterday's quiz again from memory, or clear your Anki reviews.
2. **60 min:** read the chapter and run every code block (in the notebook or your editor). Predict each output before you run it.
3. **10 min:** close the chapter and take its quiz. Read every `why`.
4. **45 min:** do the exercises. Look at a solution only after a real attempt, and then close it and write the code again yourself.

### AI tutor mode

If you use a coding agent (for example Claude Code or another assistant that can read this repository), you can ask it to act as a tutor. [tutor/TUTOR.md](../../../tutor/TUTOR.md) contains the instructions: it quizzes you from `quiz.yaml` one question at a time, waits for your answer before revealing anything, gives hints before answers, runs the chapter's tests on your exercise code, and points you to the section of the chapter that explains what you missed. Start a session with a prompt such as:

```text
Read tutor/TUTOR.md and tutor me on book/00-start-here/01-how-to-use-this-book.
```

A tutor that hands you answers on request feels helpful and teaches little, for the same reason rereading does. The instructions tell it to make you try first.

## Common mistakes

- **Rereading instead of recalling.** If a chapter feels familiar, take the quiz with the book closed before deciding you know it.
- **Cramming reviews.** Skipping Anki for a week and then doing 400 cards in one sitting reviews many cards late and all together, which is the opposite of spacing. Keep sessions short and daily.
- **Off-by-one in quiz answers.** `answer: 1` is the *second* choice.
- **Skipping prerequisites on the Fast track.** The Fast track skips Deep chapters, not Core ones. Jumping from Part 0 to LLMs leaves holes that later chapters assume are filled.
- **Copying solutions.** Reading a solution after a failed attempt is useful. Typing it in while reading teaches almost nothing; close it and rewrite it from memory.

## Summary

- **Core** chapters are the Fast track and never need a **Deep** chapter; the Full track reads both.
- Each part has a **placement check** (about 80% or more: skim the gaps and go to the checkpoint) and a **checkpoint** at the end.
- Every chapter has the same anatomy: README, generated notebook, `src/`, `tests/`, exercises, `solutions/`, `quiz.yaml` (answers are 0-based indexes).
- `tools/build_flashcards.py` builds `flashcards/brainzap.tsv` for import into Anki; review a few minutes every day.
- Retrieval practice and spacing are the two study techniques with the strongest evidence; a Leitner scheduler moves a card up a box when you are right and back to box 0 when you are wrong.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Woźniak, P. A. (1990). *Optimization of learning* (master's thesis, University of Technology in Poznań); the SM-2 algorithm is described at https://super-memory.com/english/ol/sm2.htm
- Ebbinghaus, H. (1885). *Über das Gedächtnis*. Duncker & Humblot. English translation: *Memory: A Contribution to Experimental Psychology* (1913), Teachers College, Columbia University.
- Leitner, S. (1972). *So lernt man lernen*. Herder.
- Roediger, H. L., Karpicke, J. D. (2006). Test-enhanced learning: Taking memory tests improves long-term retention. *Psychological Science*, 17(3), 249–255. https://doi.org/10.1111/j.1467-9280.2006.01693.x
- Dunlosky, J., Rawson, K. A., Marsh, E. J., Nathan, M. J., Willingham, D. T. (2013). Improving students' learning with effective learning techniques: Promising directions from cognitive and educational psychology. *Psychological Science in the Public Interest*, 14(1), 4–58. https://doi.org/10.1177/1529100612453266
- Cepeda, N. J., Pashler, H., Vul, E., Wixted, J. T., Rohrer, D. (2006). Distributed practice in verbal recall tasks: A review and quantitative synthesis. *Psychological Bulletin*, 132(3), 354–380. https://doi.org/10.1037/0033-2909.132.3.354
- Sweller, J., Cooper, G. A. (1985). The use of worked examples as a substitute for problem solving in learning algebra. *Cognition and Instruction*, 2(1), 59–89. https://doi.org/10.1207/s1532690xci0201_3
- Anki manual, "Importing" and "Text files". https://docs.ankiweb.net/importing/text-files.html
