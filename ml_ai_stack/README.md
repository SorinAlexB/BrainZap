# BrainZap

BrainZap uses AI to help people actually learn new things and enjoy it again, without melting their brains with vibe code or AI slop. The content is written with the help of LLMs, but every chapter is tested, sourced, and reviewed, so the output is not slop.

This repository is the **BrainZap ML/AI book**: a free, follow-along course that takes you from high-school math to building and understanding today's machine learning systems, LLMs and AI agents.

- **For:** anyone with high-school math and no programming or ML background.
- **You finish able to:** read current ML papers, train and fine-tune models, build production LLM and agent systems, and design the data systems around them.
- **How:** about 237 short chapters in 18 parts. Each chapter has an explanation, the math worked by hand, code you build from scratch, a comparison with the standard library, tests, exercises with checked solutions, a quiz, and flashcards.

## Two tracks

| Track | What it covers | Time |
| --- | --- | --- |
| **Fast track** | Every chapter marked `Track: Core` | about 330 hours (7 months at 10 h/week) |
| **Full track** | Core plus every chapter marked `Track: Deep` | about 790 hours |

Core chapters never depend on Deep ones, so you can take the Fast track and dip into Deep chapters whenever you want more. Every part starts with a **placement check**: score high and skip to the part's **checkpoint**.

## Start

1. Read [0.1 How to use this book](book/00-start-here/01-how-to-use-this-book/README.md).
2. Set up your machine with [0.2 Setup](book/00-start-here/02-setup/README.md).
3. Train [your first model](book/00-start-here/03-your-first-model/README.md) in your first hour.

## Contents

| Part | Topic |
| --- | --- |
| [0](book/00-start-here/README.md) | Start here: setup, Python, NumPy, your first model |
| [1](book/01-cs-foundations/README.md) | CS foundations: algorithms, data structures, how computers work, SQL |
| [2](book/02-math-foundations/README.md) | Math foundations: linear algebra, calculus, optimization |
| [3](book/03-probability-and-statistics/README.md) | Probability and statistics, information theory, causal inference |
| [4](book/04-roots-of-ai/README.md) | Roots of AI: search, games, logic, planning, expert systems |
| [5](book/05-data-science/README.md) | Data science and data engineering |
| [6](book/06-classical-ml/README.md) | Classical machine learning |
| [7](book/07-statistical-learning-theory/README.md) | Statistical learning theory and probabilistic models |
| [8](book/08-deep-learning-core/README.md) | Deep learning core |
| [9](book/09-architectures/README.md) | Architectures and generative models: CNNs to Transformers, diffusion |
| [10](book/10-applied-domains/README.md) | Applied domains: vision, language, speech |
| [11](book/11-reinforcement-learning/README.md) | Reinforcement learning |
| [12](book/12-llms/README.md) | Large language models: from tokens to reasoning models |
| [13](book/13-llm-and-agent-engineering/README.md) | LLM and agent engineering: RAG, tools, agents, MCP, evals |
| [14](book/14-ml-production/README.md) | ML engineering and production (MLOps) |
| [15](book/15-system-design/README.md) | System design and architecture: *Designing Data-Intensive Applications*, ML and agent design patterns |
| [16](book/16-safety-ethics-law/README.md) | Safety, ethics, and law |
| [17](book/17-history-research-careers/README.md) | History, research, and careers |
| [18](book/18-robotics/TODO.md) | Robotics (planned) |

The full chapter list with tracks is in [ROADMAP.md](ROADMAP.md).

## Study tools

- **Notebooks:** every chapter has a `notebook.ipynb` generated from its lesson, so you can run and change every example.
- **Flashcards:** [flashcards/brainzap.tsv](flashcards/brainzap.tsv) is an Anki deck with every chapter's cards. Import it once, review a few minutes a day.
- **Cheatsheets:** one page per part in [cheatsheets/](cheatsheets/).
- **AI tutor mode:** open this repo in a coding agent and ask it to tutor you; it follows [tutor/TUTOR.md](tutor/TUTOR.md).

## How correctness is checked

Every change runs `python tools/check_all.py` in CI:

1. Every Python block in every lesson runs, in order, and its shown output matches.
2. Every notebook runs top to bottom.
3. Every from-scratch implementation is tested against a trusted library or a closed-form answer.
4. Every exercise solution is tested.
5. Structure, quizzes, flashcards and links are validated.

Facts and formulas carry references to original papers or standard textbooks, and every part was reviewed by strict reviewers before it was merged. If you find a mistake, please open an issue.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). It is the standard every chapter meets.
