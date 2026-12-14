// Server configuration, read once from the environment. Everything security-relevant
// fails closed: if the owner login is not configured, nobody can use the app.

export const isVercel = Boolean(process.env.VERCEL);
export const isProd = process.env.NODE_ENV === "production";
/** Served over HTTPS (always on Vercel; set HTTPS_ONLY=1 behind your own TLS proxy). Turns on Secure
 *  cookies, the __Host- cookie prefix, HSTS and upgrade-insecure-requests. Plain local http stays usable. */
export const httpsOnly = isVercel || process.env.HTTPS_ONLY === "1";

export type SetupProblem = string;

export function setupProblems(): SetupProblem[] {
  const p: SetupProblem[] = [];
  const secret = process.env.SESSION_SECRET ?? "";
  if (secret.length < 43) p.push("SESSION_SECRET is missing or shorter than 32 bytes (run `npm run setup`).");
  if (!/^scrypt:\d+:\d+:\d+:[\w-]{16,}:[\w-]{40,}$/.test(process.env.OWNER_PASSWORD_HASH ?? "")) p.push("OWNER_PASSWORD_HASH is missing (run `npm run setup`).");
  if (isVercel && !process.env.OWNER_TOTP_SECRET) p.push("OWNER_TOTP_SECRET is required on Vercel: a public URL needs a second factor (run `npm run setup`).");
  if (process.env.ENABLE_LOCAL_SUBSCRIPTIONS === "1" && isVercel) p.push("ENABLE_LOCAL_SUBSCRIPTIONS only works on your own computer; remove it from the Vercel environment.");
  return p;
}

export const config = {
  sessionHours: clampInt(process.env.SESSION_HOURS, 12, 1, 72),
  anthropicModel: process.env.ANTHROPIC_MODEL || "claude-opus-5-5",
  anthropicEffort: (process.env.ANTHROPIC_EFFORT || "medium") as "low" | "medium" | "high" | "xhigh" | "max",
  openaiModel: process.env.OPENAI_MODEL || "gpt-5",
  /** Any model id from openrouter.ai/models; the default lets OpenRouter pick per request. */
  openrouterModel: process.env.OPENROUTER_MODEL || "openrouter/auto",
  /** Subscription sign-in runs the official `claude` / `codex` CLIs on this machine. Local only. */
  localSubscriptions: process.env.ENABLE_LOCAL_SUBSCRIPTIONS === "1" && !isVercel,
};

function clampInt(v: string | undefined, d: number, lo: number, hi: number) {
  const n = Number.parseInt(v ?? "", 10);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d;
}
