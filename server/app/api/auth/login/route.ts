import { NextResponse } from "next/server";
import {
  cookieOptions, createSessionToken, loginBlockedFor, recordLoginFailure, recordLoginSuccess,
  SESSION_COOKIE, verifyPassword, verifyTotp,
} from "@/lib/auth";
import { config, setupProblems } from "@/lib/config";
import { clientIp, sameOrigin } from "@/lib/request";

export const dynamic = "force-dynamic";

const fail = (msg: string, status = 401) => NextResponse.json({ error: msg }, { status });

export async function POST(req: Request) {
  if (!(await sameOrigin())) return fail("Cross-site request refused.", 403);
  if (setupProblems().length) return fail("The server is not configured yet. See the setup steps on this page.", 503);
  const ip = await clientIp();
  const wait = loginBlockedFor(ip);
  if (wait > 0) return fail(`Too many attempts. Try again in ${Math.ceil(wait / 1000)} s.`, 429);

  let body: { password?: unknown; totp?: unknown };
  try { body = await req.json(); } catch { return fail("Bad request.", 400); }
  const password = typeof body.password === "string" ? body.password.slice(0, 1024) : "";
  const totp = typeof body.totp === "string" ? body.totp.replace(/\s/g, "") : "";

  const started = Date.now();
  const passOk = password.length > 0 && (await verifyPassword(password, process.env.OWNER_PASSWORD_HASH!));
  const totpSecret = process.env.OWNER_TOTP_SECRET;
  const totpOk = !totpSecret || (passOk && verifyTotp(totp, totpSecret));
  // Same answer and similar timing for every kind of failure.
  if (!passOk || !totpOk) {
    recordLoginFailure(ip);
    await new Promise((r) => setTimeout(r, Math.max(0, 800 - (Date.now() - started))));
    return fail("Wrong passphrase or code.");
  }
  recordLoginSuccess(ip);
  const { token } = createSessionToken();
  const res = NextResponse.json({ ok: true });
  res.cookies.set(SESSION_COOKIE, token, cookieOptions(config.sessionHours * 3600));
  return res;
}
