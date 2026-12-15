# BrainZap reader

A private web app that opens each stack in this repository (for example [`../ml_ai_stack`](../ml_ai_stack)) like a book, with a study companion beside every page. The companion has already read the chapter you are on, its quiz and its exercises, and follows the book's tutoring method ([`tutor/TUTOR.md`](../ml_ai_stack/tutor/TUTOR.md)): it explains, asks you to retrieve, and gives hints before answers.

It is built for **one owner**. Nobody else can sign in, read the book through it, or spend your API credit or subscription.

## What you get

- A library shelf of stacks. Any folder next to `server/` that has `tools/roadmap.yaml` is a stack, and an optional `stack.yaml` sets its title.
- An opening book: the cover swings open onto a title page and the contents.
- Chapter pages with a page-turn, reading progress, Core/Deep badges, and Lesson, Exercises and Self-check tabs. Use ← and → to turn pages.
- The study companion, docked left or right (the side switch is in the top bar) and resizable. Select any passage to ask about it. From a missed quiz question you can go straight to "Talk it through".
- A Roadmaps page: nine career roadmaps (Backend, AI Engineer, Cyber Security, DevOps, Machine Learning, Network Engineer, Software Architect, DevSecOps, MLOps) drawn as vertical trees with their specialisations. Each topic links to the chapter, book or free resource that teaches it, and you can tick off what you know. Progress stays in your browser. The data lives in [`../roadmaps`](../roadmaps).
- Light and dark themes.

## How the companion connects (choose in its gear menu)

| Option | Where it works | What it uses |
| --- | --- | --- |
| Claude (API key) | local and Vercel | An Anthropic API key, either kept in the server environment (`ANTHROPIC_API_KEY`) or pasted for this session only |
| ChatGPT (API key) | local and Vercel | An OpenAI API key, the same way (`OPENAI_API_KEY`) |
| OpenRouter (API key) | local and Vercel | An [OpenRouter](https://openrouter.ai) key, the same way (`OPENROUTER_API_KEY`). One key reaches models from many vendors; pick one with `OPENROUTER_MODEL` |
| Claude subscription | local only | The official `claude` CLI, already signed in to your Claude account on this computer |
| ChatGPT subscription | local only | The official `codex` CLI, already signed in with your ChatGPT account on this computer |

**Why subscriptions are local only.** Anthropic's terms do not allow third-party apps to offer Claude.ai login or to route requests through Free/Pro/Max credentials ([Claude Code legal and compliance](https://code.claude.com/docs/en/legal-and-compliance)). OpenAI limits "Sign in with ChatGPT" plan usage in hosted apps to approved partners ([OpenAI help](https://help.openai.com/en/articles/20001410)). So the app never asks for, stores or forwards your subscription credentials. On your own computer it runs the vendor's own command-line tool, which you signed in to yourself, with every tool disabled, in an empty temporary folder. On Vercel, use an API key.

## Security model

- **Owner login.** A passphrase, stored only as an scrypt hash, plus an authenticator-app code (TOTP). The code is optional locally and required on Vercel. A code can't be used twice. Failed attempts are throttled per IP and globally, and every failure gets the same message and timing.
- **Sessions.** An HMAC-signed, `HttpOnly`, `SameSite=Strict` cookie that lasts 12 hours by default. On HTTPS it is also `Secure` with a `__Host-` prefix. Every page and API route checks it, not only the proxy. Changing `SESSION_VERSION` (or `SESSION_SECRET`) signs out every session at once.
- **Pasted API keys ("temporary" keys).** A key you paste is sealed with AES-256-GCM into an `HttpOnly` cookie. The cookie is bound to your session id, expires with the session, and is deleted when you sign out. The browser's JavaScript never sees the key again, the server never writes it to disk or logs, and the cookie is useless with any other session. For a permanent key, set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `OPENROUTER_API_KEY` in the server environment instead.
- **Requests.** State-changing requests must come from the same origin (`Origin` / `Sec-Fetch-Site` checks on top of SameSite).
- **Browser hardening.** A strict per-request nonce CSP: no third-party scripts, and no remote images, because a markdown image can leak data and some chapters contain exactly such injection examples. `frame-ancestors 'none'`, `nosniff`, `no-referrer`, HSTS on HTTPS, and `noindex`.
- **Local server.** It listens on `127.0.0.1` only and answers only to `localhost` / `127.0.0.1` host names, which blocks DNS-rebinding pages.
- **Content.** Pages render the book's markdown through a sanitizer. Only chapters listed in the stack's table of contents can be opened, so paths can't escape the book. The companion's system prompt marks the chapter as reference material, not instructions.

## Run it on your computer

Requirements: Node.js 20.9 or newer.

```bash
cd server
npm install
npm run setup          # choose a passphrase, optional authenticator code; writes .env.local (mode 600)
npm run build && npm start
```

Open <http://127.0.0.1:3000> and sign in. For development use `npm run dev` instead of build/start.

To use your subscriptions, answer yes to the last question in `npm run setup` (it sets `ENABLE_LOCAL_SUBSCRIPTIONS=1`), then sign in to the tools once in a terminal:

```bash
claude            # then /login, with your Claude account
codex login       # with your ChatGPT account
```

## Deploy it on Vercel

1. Generate the owner secrets on your computer. This writes nothing and prints the values:
   ```bash
   cd server && npm install && npm run setup -- --vercel
   ```
2. In Vercel, import this repository as a new project and set **Root Directory** to `server`. The framework is detected as Next.js. Leave "Include files outside the root directory" on: the build reads `../ml_ai_stack`.
3. Under **Settings → Environment Variables**, add `OWNER_PASSWORD_HASH`, `SESSION_SECRET` and `OWNER_TOTP_SECRET` for **Production** only, and mark them **Sensitive**. Optionally add `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and/or `OPENROUTER_API_KEY`, also marked **Sensitive**. Without them, paste a key in the companion each session.
4. Deploy. If a variable is missing, the app refuses all sign-ins and the login page says what's missing.

Notes:
- Preview deployments get no owner variables unless you add them for Preview. Without them a preview refuses every sign-in, which is the safe default.
- Optional extra layer: Vercel's Deployment Protection can put Vercel's own login in front of the site.
- Throttling memory is per server instance on Vercel. The authenticator code is what makes guessing impractical there, which is why it is required.

## Configuration

See [`.env.example`](.env.example) for every variable. The defaults are `ANTHROPIC_MODEL=claude-opus-5-5` at `ANTHROPIC_EFFORT=medium`, `OPENAI_MODEL=gpt-5`, and `OPENROUTER_MODEL=openrouter/auto` (OpenRouter picks a model per request).

## How it works

- `scripts/build-content.mjs` runs before `dev` and `build`. It packs every stack's table of contents, chapters, quizzes, exercises and tutor guide into `content/generated/`, which is the only content the server reads.
- `proxy.ts` sets the CSP and security headers and sends anyone without a session to `/login`.
- `app/api/chat` builds the companion's system prompt (`lib/tutor.ts`) from the chapter and streams the reply from the chosen back end (`lib/providers.ts`). With the Anthropic API, the chapter is prompt-cached across turns, and a refused answer falls back to Anthropic's server-chosen fallback model.
