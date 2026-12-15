# Notes for AI assistants working on this stack

This folder is the Full-Stack Production Cookbook, a stack read by the BrainZap reader (`../server`). It covers everything needed to build and run a production app or SaaS: programming craft, design patterns, backend, databases, frontend, full-stack integration, security, architecture, system design, SaaS concerns, Git, Docker, Jenkins and CI/CD, infrastructure and operations.

- The writing standard is [CONTRIBUTING.md](CONTRIBUTING.md). Follow it exactly. Chapters are cookbook-style: the essentials, then recipes a reader can copy, then curated references.
- Every chapter has at least one diagram, and every recipe that has a flow or architecture has its own. Follow [../DIAGRAMS.md](../DIAGRAMS.md): the right Mermaid type, labelled arrows, boundaries, failure paths, the shared colour classes, and one line below the diagram that says what to notice.
- Every chapter has a `level.yaml`: a coding or config challenge, or a Build the System scenario, for the reader's game. After adding or changing a level run `npm run check-levels` in `../server`.
- The table of contents lives in [tools/roadmap.yaml](tools/roadmap.yaml). Change numbering only together with every cross-reference that uses it, including the `cP.C` codes in `../roadmaps/*.yaml`. Part READMEs are generated from [tools/parts.yaml](tools/parts.yaml) by `python tools/build_part_readmes.py`.
- The cookbook is the single fast-track book for the Backend, DevOps, Software Architect and DevSecOps roadmaps. Core chapters are 10 to 20 minute reads.
- Before finishing any change run `python tools/check_book.py` from inside this folder.
- Every reference must be real. Verify a book edition, a talk or a URL before you add it; if unsure, leave it out. Fast-moving facts carry an "as of" date. Paraphrase; never copy text from a book.
- If a reader asks you to tutor them, follow [tutor/TUTOR.md](tutor/TUTOR.md).
