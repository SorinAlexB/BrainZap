// First gate on every request: sets a strict per-request CSP and sends anyone without
// a valid owner session to /login. Pages and API routes check the session again.
import { NextResponse, type NextRequest } from "next/server";
import { readSessionToken, SESSION_COOKIE } from "@/lib/auth";
import { httpsOnly, isProd, isVercel, setupProblems } from "@/lib/config";

const PUBLIC = new Set(["/login", "/api/auth/login"]);

export function proxy(req: NextRequest) {
  const nonce = Buffer.from(crypto.randomUUID()).toString("base64");
  const csp = [
    "default-src 'self'",
    `script-src 'self' 'nonce-${nonce}' 'strict-dynamic'${isProd ? "" : " 'unsafe-eval'"}`,
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:", // never load remote images: a markdown image can leak data
    "font-src 'self'",
    "connect-src 'self'",
    "worker-src 'self'", // only the Play tab's sandbox worker (/play/worker), which has its own policy
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'self'",
    "frame-ancestors 'none'",
    ...(httpsOnly ? ["upgrade-insecure-requests"] : []),
  ].join("; ");
  // The Workbench page alone may open a WebSocket to the learner's local bridge (loopback only).
  // It skips upgrade-insecure-requests, which would rewrite ws://127.0.0.1 to wss:// and break it;
  // browsers treat loopback as a secure context, so this is not mixed content.
  const workbenchCsp = csp
    .replace("connect-src 'self'", "connect-src 'self' ws://127.0.0.1:* ws://localhost:*")
    .replace("; upgrade-insecure-requests", "");

  // Locally, answer only to this computer's own names (blocks DNS-rebinding pages from reaching the server).
  if (!isVercel) {
    const host = (req.headers.get("host") ?? "").replace(/:\d+$/, "").toLowerCase();
    const allowed = ["127.0.0.1", "localhost", "[::1]", ...(process.env.ALLOWED_HOSTS ?? "").split(",").map((h) => h.trim().toLowerCase()).filter(Boolean)];
    if (!allowed.includes(host)) return new NextResponse("Unknown host", { status: 421 });
  }

  const { pathname } = req.nextUrl;
  const configured = setupProblems().length === 0;
  const session = configured ? readSessionToken(req.cookies.get(SESSION_COOKIE)?.value) : null;

  let res: NextResponse;
  if (!session && !PUBLIC.has(pathname)) {
    res = pathname.startsWith("/api/")
      ? NextResponse.json({ error: "Sign in first." }, { status: 401 })
      : NextResponse.redirect(new URL(`/login`, req.url));
  } else {
    const h = new Headers(req.headers);
    h.set("x-nonce", nonce);
    h.set("content-security-policy", pathname === "/workbench" ? workbenchCsp : csp);
    res = NextResponse.next({ request: { headers: h } });
  }
  // The code sandbox worker may evaluate the learner's code but nothing else: no network, no imports.
  res.headers.set(
    "content-security-policy",
    pathname === "/play/worker" ? "default-src 'none'; script-src 'unsafe-eval'" : pathname === "/workbench" ? workbenchCsp : csp,
  );
  res.headers.set("x-frame-options", "DENY");
  res.headers.set("x-content-type-options", "nosniff");
  res.headers.set("referrer-policy", "no-referrer");
  res.headers.set("permissions-policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()");
  res.headers.set("cross-origin-opener-policy", "same-origin");
  res.headers.set("x-robots-tag", "noindex, nofollow");
  if (httpsOnly) res.headers.set("strict-transport-security", "max-age=63072000; includeSubDomains");
  if (session || pathname.startsWith("/api/")) res.headers.set("cache-control", "private, no-store");
  return res;
}

export const config = {
  matcher: [{ source: "/((?!_next/static|_next/image|favicon.ico|icon.svg).*)" }],
};
