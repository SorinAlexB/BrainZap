# Writing for BrainZap

This is the standard every chapter must meet. It applies to people and to AI writers alike. The model chapter is [1.1 Complexity and Big-O](book/01-cs-foundations/01-complexity-and-big-o/README.md): when in doubt, copy its shape.

## The promise to the reader

A reader with high-school math and no programming background can start at Part 0 and, chapter by chapter, reach the level of a strong ML engineer who can read current papers. Two promises follow:

1. **Correct.** Every formula, number, date, and claim is right, and every piece of code runs and is tested.
2. **No slop.** Every sentence teaches something. No filler, no hype, no "In today's fast-paced world", no "Let's dive in", no "It's important to note".

## Folder layout

```text
book/NN-part-name/
  README.md          part overview: what you learn, chapter table with tracks, how to use the placement check
  placement.yaml     >= 8 questions; a high score means the reader may skip to the checkpoint
  checkpoint.yaml    >= 8 questions covering the whole part
  NN-chapter-name/
    README.md        the lesson (the source of truth)
    notebook.ipynb   GENERATED from README.md by tools/build_notebooks.py. Never edit by hand.
    src/             the chapter's from-scratch code as importable modules (if the chapter has code)
    tests/           pytest tests, test_*.py, at least 5 test functions if src/ or solutions/ exists
    exercises.md     3 to 6 exercises: easy, medium, hard
    solutions/       solutions to code exercises, tested by tests/; written answers go in docstrings
    quiz.yaml        >= 5 multiple-choice questions and >= 5 flashcards
    data/            optional, small (< 1 MB total) data files the chapter needs
```

Folder names and numbers come from [tools/roadmap.yaml](tools/roadmap.yaml). Do not invent or renumber chapters.

## Chapter README template

```markdown
# P.C Title

> Track: **Core** · Time: ~60 min · Prerequisites: [P.C Title](../../NN-part/NN-chapter/README.md), ...
>
> You will be able to: one sentence of concrete, testable outcomes.

**Origin.** Who introduced the idea, when, and where, with a citation. One to three sentences.

## Why this matters
A concrete situation in ML where not knowing this hurts. Short.

## Intuition
The idea with a small concrete example and no heavy notation. A picture in words, a table, or a Mermaid diagram.

## The idea, precisely
Definitions and formulas. Every symbol defined at first use. Derive what can be derived in a few lines; cite what cannot.

## Build it
Implement it from scratch in small runnable steps (### Step 1, ### Step 2, ...). Show expected output.

## Use it
The same thing with the standard library (NumPy, scikit-learn, PyTorch, ...). Compare results with your version.

## Common mistakes
Three to five real mistakes and how to spot them.

## Summary
Five or so bullets: the one-page card a reader reviews later.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References
Numbered or bulleted, full citations, with DOI or URL when available.
```

Sections `## Why this matters`, `## Summary`, `## References` and the `Track:` line are checked by CI. Chapters without code (for example "How to read a paper") may replace Build it / Use it with sections that fit, but still need a hands-on activity.

## Tracks

- **Core** chapters form the fast track. A Core chapter must never require a Deep chapter. If it needs one idea from a Deep chapter, explain that idea briefly inline and link to the Deep chapter for more.
- **Deep** chapters add theory, proofs, and less common methods.

## Fast learning, built in

- **Concrete before abstract.** A small worked example comes before the general formula.
- **Worked example, then fade.** Show one fully worked case, then one partly worked, then leave the rest to the exercises.
- **Just-in-time math.** List the exact prerequisite sections. Briefly restate the one fact you use from them.
- **Short chapters.** 45 to 90 minutes. Split if longer.
- **Retrieval practice.** The quiz tests understanding, not recall of wording. Every wrong choice should be a real misconception. Every `why` explains the right answer and, when useful, why a tempting choice is wrong.
- **Flashcards** are atomic: one fact or definition per card.

## Code rules

- Python 3.13, the libraries in [requirements.txt](requirements.txt) only. No new dependency without updating that file and saying why.
- **Runs offline.** No downloads of datasets or model weights in runnable code. Use scikit-learn's bundled toy datasets (`load_iris`, `load_digits`, `load_breast_cancer`, `load_diabetes`, `load_wine`), synthetic data, or a small file in `data/`. Show optional download code in a block whose first line is `# no-run`, and say clearly that it is optional.
- **No paid APIs.** LLM-application chapters use a small local model trained in the book, or a deterministic fake LLM defined in the chapter's `src/`, with optional `# no-run` snippets showing a real API.
- **Fast.** Every README must run in under 2 minutes on a laptop CPU, and each chapter's tests in under 30 seconds. Shrink datasets and epochs; say what you'd change at full scale.
- **Deterministic.** Seed every random source (`random`, `numpy.random.default_rng(seed)`, `torch.manual_seed`). Never print a number in the README that a rerun would change, unless you say it will vary.
- **Every ```python block runs**, in order, in one namespace, with the chapter folder as working directory and `src/` importable. `tools/run_markdown.py` enforces this. Use ```text for output and ```bash for shell commands.
- **Expected output** shown in the README must match what the code prints (except values explicitly marked as varying, such as timings). `tools/run_markdown.py` checks this: put the output in a ```text block right after a line starting "Expected output". End a line with a parenthesis that mentions "varies" (for example `(varies)` or `(time varies)`) to skip comparing its numbers; write "Expected output for the first line" (or "first 3 lines") to compare only those lines. Produce pasted outputs on an Intel CPU with AVX-512: numbers are compared exactly only there, because PyTorch, NumPy and BLAS take different routines on other CPUs. On other CPUs (such as the AMD EPYC machines among the CI runners) the tool still runs every block and checks that it prints as many lines as the pasted output.
- **Module names are unique across the whole book** (CI checks). Name modules after the chapter topic: `bigo.py`, `kmeans_scratch.py`. Never `utils.py`, `helpers.py`, `main.py`, `model.py`, `data.py`, `common.py`.
- Readable over clever. Type hints on public functions. Docstrings say what, not how.

## Tests

Tests prove the from-scratch code is right, not merely that it runs:

- Compare against a trusted reference: NumPy, SciPy, scikit-learn, PyTorch, or a closed-form answer, to a stated tolerance.
- Check gradients against finite differences or `torch.autograd`.
- Check known properties: shapes, invariants (probabilities sum to 1, loss decreases), edge cases (empty input, one element).
- Test every exercise solution.

## Facts and sources

- Every non-obvious factual claim (a date, who invented what, a benchmark number, a law) has a reference you are confident is correct. Prefer the original paper or an authoritative textbook. If you are not sure of a detail, leave it out rather than guess.
- Fast-moving facts (model names, leaderboards, regulations) carry an "as of" date.
- Paraphrase. Never copy text, figures, or exercises from a book. The PDFs a contributor reads for background are not committed.
- Numbers like "about 1 GB" or "a few seconds" are fine when labelled approximate.

## Style

- Plain words, short sentences, active voice. Explain jargon at first use.
- Math in plain Unicode or code-style text (x², Σ, θ, `w @ x + b`) so it renders everywhere on GitHub. Use display blocks ```text for multi-line formulas. GitHub `$...$` math is allowed, but keep it simple.
- Diagrams in Mermaid (```mermaid), never ASCII art.
- No emoji. No exclamation marks in prose.
- Link prerequisites and related chapters with relative links. CI checks every link.

## Before you finish

```bash
python tools/build_notebooks.py          # regenerate notebooks from READMEs
python tools/build_flashcards.py         # regenerate the Anki deck
python tools/check_all.py book/NN-part   # structure, notebooks, code blocks, tests for one part
python tools/check_all.py                # everything (what CI runs)
```
