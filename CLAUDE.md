# Notes for AI assistants working in this repo

- `ml_ai_stack/` is the ML/AI book. Its rules are in [ml_ai_stack/CLAUDE.md](ml_ai_stack/CLAUDE.md). Run its tools from inside that folder (`cd ml_ai_stack && python tools/check_all.py`).
- `backend_devops_stack/` is the Backend & DevOps Fast Track. Its rules are in [backend_devops_stack/CLAUDE.md](backend_devops_stack/CLAUDE.md). Run `python tools/check_book.py` from inside that folder.
- `server/` is the reader web app (Next.js). Before finishing a change there, run `npm run build` in `server/`. Keep it owner-only: every page and API route must call `currentSession()`, and never log or persist API keys.
- A new stack is a new top-level folder with `tools/roadmap.yaml`, `book/<part>/<chapter>/README.md` and optionally `stack.yaml`. The reader picks it up on its next build.
