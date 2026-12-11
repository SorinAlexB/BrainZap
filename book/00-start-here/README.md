# Part 0: Start here

This part gets you from nothing to running real machine-learning code. You will learn how the book works and how to study with it, set up Python, Jupyter and git, train a first model end to end, and learn enough Python and NumPy to read every later chapter. No programming experience is assumed. All six chapters are Core.

## What you will be able to do

- Choose a track (Fast or Full) and a weekly pace, and study with quizzes, placement checks and an Anki deck.
- Install Python 3.13 and the book's pinned packages in a virtual environment, open chapters as notebooks, and use git on your own branch.
- Load a dataset, split it, train a classifier, compare it with a baseline and inspect its mistakes.
- Write Python programs with variables, strings, lists, dictionaries, loops, functions, classes and modules.
- Think in NumPy arrays: shapes, dtypes, indexing, broadcasting, vectorization, random generators and basic linear algebra.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 0.1 | [How to use this book](01-how-to-use-this-book/README.md) | Core | ~45 min |
| 0.2 | [Set up your machine: Python, Jupyter, git](02-setup/README.md) | Core | ~60 min |
| 0.3 | [Your first model in an hour](03-your-first-model/README.md) | Core | ~60 min |
| 0.4 | [Python basics](04-python-basics/README.md) | Core | ~90 min |
| 0.5 | [Functions, classes, and modules](05-python-functions-classes-modules/README.md) | Core | ~90 min |
| 0.6 | [NumPy essentials](06-numpy-essentials/README.md) | Core | ~90 min |

Times are for a first careful read with the code; exercises take about as long again.

## Placement check

Everyone should read [0.1](01-how-to-use-this-book/README.md) and do the setup in [0.2](02-setup/README.md): later chapters assume both. If you already program in Python, take [placement.yaml](placement.yaml) (10 questions, no preparation, answers are 0-based indexes) to decide whether you can skip 0.4 to 0.6 (questions 9 and 10 check 0.1 and 0.3, which you will read or run anyway, so a miss there tells you less about Python):

- **8 or more right:** skim the Summary of each chapter behind a question you missed, run [0.3](03-your-first-model/README.md) as a warm-up, then take the checkpoint.
- **Fewer than 8:** read the part. The `why` of each question you missed names the topic to focus on.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (10 questions covering all six chapters) from memory. With 8 or more right, go on to [Part 1: CS foundations](../01-cs-foundations/README.md) and start with its placement check. Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

Part 1 (CS foundations) and Part 2 (Math foundations) build directly on the Python and NumPy from here. If you prefer, tutor mode ([tutor/TUTOR.md](../../tutor/TUTOR.md)) lets a coding agent quiz you on any chapter.
