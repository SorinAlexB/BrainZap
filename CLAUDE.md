# Notes for AI assistants working in this repo

- `ml_ai_stack/` is the ML/AI book. Its rules are in [ml_ai_stack/CLAUDE.md](ml_ai_stack/CLAUDE.md). Run its tools from inside that folder (`cd ml_ai_stack && python tools/check_all.py`).
- `backend_devops_stack/` is the Full-Stack Production Cookbook (backend, frontend, databases, design, SaaS, CI/CD, DevOps). Its rules are in [backend_devops_stack/CLAUDE.md](backend_devops_stack/CLAUDE.md). Run `python tools/check_book.py` from inside that folder.
- `server/` is the reader web app (Next.js). Before finishing a change there, run `npm run build` in `server/`. Keep it owner-only: every page and API route must call `currentSession()`, and never log or persist API keys.
- A new stack is a new top-level folder with `tools/roadmap.yaml`, `book/<part>/<chapter>/README.md` and optionally `stack.yaml`. The reader picks it up on its next build.
- Diagrams: every topic you add to any stack gets at least one descriptive Mermaid diagram that follows [DIAGRAMS.md](DIAGRAMS.md) (right diagram type, labelled arrows, boundaries, failure paths, the shared colour classes, a one-line explanation below it). Never ASCII art.
- Coding levels: a cookbook chapter may carry a `level.yaml` (a browser coding or config challenge, or a Build the System scenario). The format is in [backend_devops_stack/CONTRIBUTING.md](backend_devops_stack/CONTRIBUTING.md); `npm run check-levels` in `server/` proves every level's reference solution passes and its starter does not.
- `roadmaps/` holds the career roadmaps shown at `/roadmaps` in the reader. The format and link codes are in [roadmaps/README.md](roadmaps/README.md). When a chapter is added or renumbered, update the codes that point at it; `npm run build` in `server/` fails on an unknown code.
