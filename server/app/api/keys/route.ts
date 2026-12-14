import { NextResponse } from "next/server";
import { looksLikeKey, setSessionKey, type ApiProvider } from "@/lib/keys";
import { currentSession, sameOrigin } from "@/lib/request";

export const dynamic = "force-dynamic";

/** Store (or forget, with key: null) a temporary API key for this session only. */
export async function POST(req: Request) {
  if (!(await sameOrigin())) return NextResponse.json({ error: "Cross-site request refused." }, { status: 403 });
  const s = await currentSession();
  if (!s) return NextResponse.json({ error: "Sign in first." }, { status: 401 });
  let body: { provider?: unknown; key?: unknown };
  try { body = await req.json(); } catch { return NextResponse.json({ error: "Bad request." }, { status: 400 }); }
  const provider = body.provider;
  if (provider !== "anthropic" && provider !== "openai" && provider !== "openrouter") return NextResponse.json({ error: "Unknown provider." }, { status: 400 });
  const key = typeof body.key === "string" ? body.key.trim() : null;
  if (key !== null && !looksLikeKey(provider as ApiProvider, key)) {
    return NextResponse.json({ error: provider === "anthropic" ? "That doesn't look like an Anthropic key (sk-ant-...)." : provider === "openrouter" ? "That doesn't look like an OpenRouter key (sk-or-...)." : "That doesn't look like an OpenAI key (sk-...)." }, { status: 400 });
  }
  await setSessionKey(s, provider as ApiProvider, key);
  return NextResponse.json({ ok: true, stored: key !== null });
}
