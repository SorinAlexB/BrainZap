# BrainZap

BrainZap uses AI to help people actually learn new things and enjoy it again. This repository has two parts:

| Folder | What it is |
| --- | --- |
| [`ml_ai_stack/`](ml_ai_stack/README.md) | The **ML/AI stack**: a free, follow-along book from high-school math to today's ML systems, LLMs and AI agents. Every chapter is tested, sourced and reviewed. |
| [`server/`](server/README.md) | The **BrainZap reader**: a private web app that opens each stack like a book, with a study companion beside every page. It runs on your computer or on Vercel, and only you can sign in. |

Quick start for the reader:

```bash
cd server && npm install && npm run setup && npm run build && npm start
```

To work on the book itself, see [`ml_ai_stack/CONTRIBUTING.md`](ml_ai_stack/CONTRIBUTING.md). Its checks run from inside `ml_ai_stack/`: `python tools/check_all.py`.
