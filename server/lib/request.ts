import { cookies, headers } from "next/headers";
import { readSessionToken, SESSION_COOKIE, type Session } from "./auth";
import { setupProblems } from "./config";

/** The signed-in owner's session, or null. Every page and route calls this itself:
 *  proxy.ts is a first gate, not the only one. */
export async function currentSession(): Promise<Session | null> {
  if (setupProblems().length) return null;
  return readSessionToken((await cookies()).get(SESSION_COOKIE)?.value);
}

/** Rejects cross-site state-changing requests (defence in depth on top of SameSite=Strict). */
export async function sameOrigin(): Promise<boolean> {
  const h = await headers();
  const site = h.get("sec-fetch-site");
  if (site && site !== "same-origin") return false;
  const origin = h.get("origin");
  if (!origin) return site === "same-origin";
  const host = h.get("x-forwarded-host") ?? h.get("host");
  try { return new URL(origin).host === host; } catch { return false; }
}

export async function clientIp(): Promise<string> {
  const h = await headers();
  // On Vercel, x-forwarded-for's first entry is set by the platform. Locally the server only listens on 127.0.0.1.
  return (h.get("x-forwarded-for") ?? "").split(",")[0].trim() || h.get("x-real-ip") || "local";
}
