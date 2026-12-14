import { getChapter, getStack, getTutorGuide } from "@/lib/content";
import { sessionKeys } from "@/lib/keys";
import {
  ProviderError, streamAnthropic, streamChatGPTSubscription, streamClaudeSubscription, streamOpenAI, streamOpenRouter,
  type ChatTurn, type ProviderId,
} from "@/lib/providers";
import { currentSession, sameOrigin } from "@/lib/request";
import { tutorSystemPrompt } from "@/lib/tutor";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

const MAX_TURNS = 60;
const MAX_CHARS = 100_000;
const err = (error: string, status: number) => Response.json({ error }, { status });

export async function POST(req: Request) {
  if (!(await sameOrigin())) return err("Cross-site request refused.", 403);
  const s = await currentSession();
  if (!s) return err("Sign in first.", 401);

  let body: any;
  try { body = await req.json(); } catch { return err("Bad request.", 400); }
  const { stack: stackId, part, chapter: slug, provider, messages, selection } = body ?? {};
  if (![stackId, part, slug, provider].every((v) => typeof v === "string")) return err("Bad request.", 400);
  if (!Array.isArray(messages) || messages.length === 0 || messages.length > MAX_TURNS) return err("Bad request.", 400);
  const turns: ChatTurn[] = [];
  let total = 0;
  for (const m of messages) {
    if ((m?.role !== "user" && m?.role !== "assistant") || typeof m.content !== "string" || !m.content.trim()) return err("Bad request.", 400);
    total += m.content.length;
    turns.push({ role: m.role, content: m.content });
  }
  if (total > MAX_CHARS || turns[0].role !== "user" || turns[turns.length - 1].role !== "user") return err("Conversation too long or malformed. Start a new one.", 400);
  if (typeof selection === "string" && selection.trim()) {
    const last = turns[turns.length - 1];
    last.content = `About this passage from the chapter:\n\n> ${selection.slice(0, 4000).replace(/\n/g, "\n> ")}\n\n${last.content}`;
  }

  const stack = await getStack(stackId);
  const chapter = stack && (await getChapter(stack, part, slug));
  if (!stack || !chapter) return err("Chapter not found.", 404);
  const system = tutorSystemPrompt({ stack, partId: part, slug, chapter, guide: await getTutorGuide(stack) });

  const keys = await sessionKeys(s);
  let gen: AsyncGenerator<string>;
  const signal = req.signal;
  switch (provider as ProviderId) {
    case "anthropic": {
      const key = process.env.ANTHROPIC_API_KEY || keys.anthropic;
      if (!key) return err("No Anthropic API key. Add one in the assistant settings.", 400);
      gen = streamAnthropic(key, system, turns, signal);
      break;
    }
    case "openai": {
      const key = process.env.OPENAI_API_KEY || keys.openai;
      if (!key) return err("No OpenAI API key. Add one in the assistant settings.", 400);
      gen = streamOpenAI(key, system, turns, signal);
      break;
    }
    case "openrouter": {
      const key = process.env.OPENROUTER_API_KEY || keys.openrouter;
      if (!key) return err("No OpenRouter API key. Add one in the assistant settings.", 400);
      gen = streamOpenRouter(key, system, turns, signal);
      break;
    }
    case "claude-subscription": gen = streamClaudeSubscription(system, turns, signal); break;
    case "chatgpt-subscription": gen = streamChatGPTSubscription(system, turns, signal); break;
    default: return err("Unknown provider.", 400);
  }

  // Pull the first chunk before answering, so set-up errors come back as proper JSON errors.
  let first: IteratorResult<string>;
  try { first = await gen.next(); } catch (e) {
    if (e instanceof ProviderError) return err(e.message, e.status);
    console.error("chat error", (e as Error)?.name);
    return err("The assistant failed to start.", 502);
  }
  const enc = new TextEncoder();
  const body2 = new ReadableStream<Uint8Array>({
    async start(controller) {
      try {
        if (!first.done) controller.enqueue(enc.encode(first.value));
        for await (const chunk of gen) controller.enqueue(enc.encode(chunk));
      } catch (e) {
        if (!signal.aborted) controller.enqueue(enc.encode(`\n\n**Error:** ${e instanceof ProviderError ? e.message : "the reply was interrupted."}`));
      } finally {
        controller.close();
      }
    },
    cancel() { void gen.return(undefined); },
  });
  return new Response(body2, { headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff" } });
}
