import type { Session } from "./auth";
import { config, isVercel } from "./config";
import { sessionKeys } from "./keys";
import type { ProviderId } from "./providers";

export type ProviderInfo = { id: ProviderId; label: string; kind: "api" | "subscription"; ready: boolean; source?: "server" | "session"; note: string };

export async function providerInfo(s: Session): Promise<ProviderInfo[]> {
  const keys = await sessionKeys(s);
  const src = (env: string | undefined, sess: string | undefined) => (env ? "server" : sess ? "session" : undefined);
  const a = src(process.env.ANTHROPIC_API_KEY, keys.anthropic);
  const o = src(process.env.OPENAI_API_KEY, keys.openai);
  const r = src(process.env.OPENROUTER_API_KEY, keys.openrouter);
  const local = config.localSubscriptions;
  const off = isVercel ? "Not available on Vercel: subscription sign-in only works on your own computer." : "Off. Set ENABLE_LOCAL_SUBSCRIPTIONS=1 in .env.local to use it.";
  return [
    { id: "anthropic", label: "Claude (API key)", kind: "api", ready: Boolean(a), source: a, note: a === "server" ? `Key from the server environment · ${config.anthropicModel}` : a ? `Temporary key for this session · ${config.anthropicModel}` : "Paste an Anthropic API key, kept only for this session." },
    { id: "openai", label: "ChatGPT (API key)", kind: "api", ready: Boolean(o), source: o, note: o === "server" ? `Key from the server environment · ${config.openaiModel}` : o ? `Temporary key for this session · ${config.openaiModel}` : "Paste an OpenAI API key, kept only for this session." },
    { id: "openrouter", label: "OpenRouter (API key)", kind: "api", ready: Boolean(r), source: r, note: r === "server" ? `Key from the server environment · ${config.openrouterModel}` : r ? `Temporary key for this session · ${config.openrouterModel}` : "Paste an OpenRouter API key, kept only for this session." },
    { id: "claude-subscription", label: "Claude subscription", kind: "subscription", ready: local, note: local ? "Uses the `claude` CLI signed in on this computer." : off },
    { id: "chatgpt-subscription", label: "ChatGPT subscription", kind: "subscription", ready: local, note: local ? "Uses the `codex` CLI signed in on this computer." : off },
  ];
}
