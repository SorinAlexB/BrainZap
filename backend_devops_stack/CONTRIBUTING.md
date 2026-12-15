# Writing for the Full-Stack Production Cookbook

This is the standard every chapter must meet. It applies to people and to AI writers alike.

## The promise to the reader

A reader who can program in one language (any of Python, Go, Java, TypeScript, C#) can read the Core chapters in order and come out able to build, ship and operate a backend service in production, and know exactly where to go for depth. Three promises follow:

1. **Correct.** Every claim, number, date and command is right. Fast-moving facts (versions, project status, standards) carry an "as of" date.
2. **Fast.** A Core chapter takes 10 to 20 minutes to read (about 1,000 to 1,600 words); a Deep chapter up to 30. It teaches the ideas that matter in practice and leaves the rest to the references. No filler, no hype, no "In today's fast-paced world", no "Let's dive in".
3. **Reliable references.** Every book, talk, course and site in *Go deeper* exists, is named correctly (authors, edition, year), and was chosen because it is the best place to go next, not because it is popular. If you cannot verify a reference, leave it out.

## Folder layout

```text
book/NN-part-name/
  README.md          part overview: what you learn, chapter table with tracks and times
  NN-chapter-name/
    README.md        the lesson
    quiz.yaml        >= 5 multiple-choice questions and >= 5 flashcards
    exercises.md     3 to 6 exercises, easy to hard, mostly hands-on
```

Folder names, numbers and tracks come from [tools/roadmap.yaml](tools/roadmap.yaml). Part READMEs are generated: edit the intro and outcomes in [tools/parts.yaml](tools/parts.yaml), then run `python tools/build_part_readmes.py`.

One cookbook serves four roadmaps (Backend, DevOps, Software Architect, DevSecOps). A topic two roadmaps share is one chapter. When you add a chapter, point the matching topics in `../roadmaps/*.yaml` at it with its `cP.C` code.

## Chapter README template

```markdown
# P.C Title

> Track: **Core** · Time: ~35 min · Prerequisites: [P.C Title](../../NN-part/NN-chapter/README.md)
>
> You will be able to: one sentence of concrete, testable outcomes.

## Why this matters
A concrete production situation where not knowing this hurts. Short.

## The essentials
The ideas, each with a small concrete example. Tables and Mermaid diagrams over long prose.

## In practice
Real configuration, commands or code a reader can copy and adapt (optional but expected when it fits).

## Production checklist
Checkbox items a reviewer could tick on a real service.

## Common mistakes
Three to five real mistakes and how to spot them.

## Summary
Five or so bullets.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper
### Read      books and long-form articles, with authors, edition and year
### Watch     talks, lectures and courses
### Reference official docs, specs and RFCs
```

`tools/check_book.py` checks the title line against the roadmap, the `Track:` line, the six required sections, quizzes, exercises and every relative link.

## Tracks

- **Core** chapters form the fast track. A Core chapter must never require a Deep chapter.
- **Deep** chapters cover what most services need later or only sometimes.

## Quizzes

`answer` is the 0-based index into `choices`. Questions test judgement ("which would you do, and why"), not recall of wording. Every wrong choice is a real misconception, and every `why` explains the right answer. Flashcards are atomic: one fact or definition per card.

## Code and commands

- Shell in ```bash, configuration in its language (```yaml, ```hcl, ```dockerfile), output in ```text.
- Examples are short and runnable or obviously adaptable. Prefer open standards and open-source tools; name the managed-cloud equivalent once when it helps.
- Never put a real secret, token or internal hostname in an example.

## Style

- Plain words, short sentences, active voice. Explain jargon at first use.
- Diagrams in Mermaid, never ASCII art. No emoji. No exclamation marks in prose.
- Paraphrase. Never copy text or figures from a book.
- Cross-links to the ML/AI stack use absolute GitHub URLs, because the reader shows one stack at a time.

## Before you finish

```bash
python tools/check_book.py
```
