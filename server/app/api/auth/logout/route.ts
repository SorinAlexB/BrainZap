import { NextResponse } from "next/server";
import { cookieOptions, SESSION_COOKIE } from "@/lib/auth";
import { KEYS_COOKIE } from "@/lib/keys";
import { sameOrigin } from "@/lib/request";

export async function POST() {
  if (!(await sameOrigin())) return NextResponse.json({ error: "Cross-site request refused." }, { status: 403 });
  const res = NextResponse.json({ ok: true });
  res.cookies.set(SESSION_COOKIE, "", cookieOptions(0));
  res.cookies.set(KEYS_COOKIE, "", cookieOptions(0)); // forget any pasted API key too
  return res;
}
