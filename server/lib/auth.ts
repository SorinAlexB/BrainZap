// Owner-only authentication: one passphrase (scrypt), an optional TOTP second factor
// (required on Vercel), and a stateless HMAC-signed session cookie.
import { createHmac, randomBytes, scrypt as scryptCb, timingSafeEqual, hkdfSync } from "node:crypto";
import { promisify } from "node:util";
import { config, httpsOnly } from "./config";

const scrypt = promisify(scryptCb) as (pw: string, salt: Buffer, len: number, opts: object) => Promise<Buffer>;

export const SESSION_COOKIE = httpsOnly ? "__Host-bz_session" : "bz_session";

export function deriveKey(purpose: string): Buffer {
  const secret = process.env.SESSION_SECRET ?? "";
  if (secret.length < 43) throw new Error("SESSION_SECRET not configured");
  return Buffer.from(hkdfSync("sha256", Buffer.from(secret, "base64url"), Buffer.alloc(0), `brainzap:${purpose}`, 32));
}

// ---------- passphrase ----------
// Format: scrypt:N:r:p:salt:hash (salt and hash in base64url; ":" because .env files expand "$")
export async function hashPassword(pw: string, N = 1 << 15, r = 8, p = 1): Promise<string> {
  const salt = randomBytes(16);
  const hash = await scrypt(pw.normalize("NFKC"), salt, 32, { N, r, p, maxmem: 256 * N * r });
  return ["scrypt", N, r, p, salt.toString("base64url"), hash.toString("base64url")].join(":");
}

export async function verifyPassword(pw: string, stored: string): Promise<boolean> {
  const [kind, n, r, p, salt, hash] = stored.split(":");
  if (kind !== "scrypt" || !salt || !hash) return false;
  const N = Number(n), R = Number(r), P = Number(p);
  if (!(N >= 1 << 14 && N <= 1 << 20 && R >= 8 && R <= 32 && P >= 1 && P <= 4)) return false;
  const want = Buffer.from(hash, "base64url");
  const got = await scrypt(pw.normalize("NFKC"), Buffer.from(salt, "base64url"), want.length, { N, r: R, p: P, maxmem: 256 * N * R });
  return got.length === want.length && timingSafeEqual(got, want);
}

// ---------- TOTP (RFC 6238, SHA-1, 30 s, 6 digits) ----------
const B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
export function base32Decode(s: string): Buffer {
  const clean = s.toUpperCase().replace(/[^A-Z2-7]/g, "");
  let bits = 0, value = 0;
  const out: number[] = [];
  for (const c of clean) {
    value = (value << 5) | B32.indexOf(c);
    bits += 5;
    if (bits >= 8) { out.push((value >>> (bits - 8)) & 255); bits -= 8; }
  }
  return Buffer.from(out);
}
export function base32Encode(b: Buffer): string {
  let bits = 0, value = 0, out = "";
  for (const byte of b) {
    value = (value << 8) | byte; bits += 8;
    while (bits >= 5) { out += B32[(value >>> (bits - 5)) & 31]; bits -= 5; }
  }
  if (bits > 0) out += B32[(value << (5 - bits)) & 31];
  return out;
}
export function totpAt(secret: Buffer, counter: number): string {
  const msg = Buffer.alloc(8);
  msg.writeBigUInt64BE(BigInt(counter));
  const h = createHmac("sha1", secret).update(msg).digest();
  const off = h[h.length - 1] & 15;
  const code = (h.readUInt32BE(off) & 0x7fffffff) % 1_000_000;
  return code.toString().padStart(6, "0");
}
let lastTotpCounter = -1; // one code can't be replayed within this server instance
export function verifyTotp(code: string, secretB32: string, now = Date.now()): boolean {
  if (!/^\d{6}$/.test(code)) return false;
  const secret = base32Decode(secretB32);
  const c = Math.floor(now / 30_000);
  for (const d of [0, -1, 1]) {
    const counter = c + d;
    if (counter <= lastTotpCounter) continue;
    const want = Buffer.from(totpAt(secret, counter));
    if (timingSafeEqual(want, Buffer.from(code))) { lastTotpCounter = counter; return true; }
  }
  return false;
}

// ---------- login throttling (per IP and global) ----------
const failures = new Map<string, { n: number; until: number }>();
let globalFails: number[] = [];
export function loginBlockedFor(ip: string, now = Date.now()): number {
  globalFails = globalFails.filter((t) => now - t < 15 * 60_000);
  if (globalFails.length >= 30) return 15 * 60_000 - (now - globalFails[0]);
  const f = failures.get(ip);
  return f && f.until > now ? f.until - now : 0;
}
export function recordLoginFailure(ip: string, now = Date.now()) {
  globalFails.push(now);
  const f = failures.get(ip) ?? { n: 0, until: 0 };
  f.n += 1;
  // 3 free tries, then 30 s, 60 s, 2 min ... capped at 1 h
  f.until = f.n <= 3 ? 0 : now + Math.min(3_600_000, 30_000 * 2 ** (f.n - 4));
  failures.set(ip, f);
  if (failures.size > 10_000) failures.clear();
}
export function recordLoginSuccess(ip: string) { failures.delete(ip); }

// ---------- session tokens ----------
export type Session = { sid: string; iat: number; exp: number; v: string };

function sign(payload: string) {
  return createHmac("sha256", deriveKey("session")).update(payload).digest("base64url");
}
export function createSessionToken(now = Date.now()): { token: string; session: Session } {
  const session: Session = {
    sid: randomBytes(16).toString("base64url"),
    iat: now,
    exp: now + config.sessionHours * 3_600_000,
    v: process.env.SESSION_VERSION ?? "1",
  };
  const payload = Buffer.from(JSON.stringify(session)).toString("base64url");
  return { token: `${payload}.${sign(payload)}`, session };
}
export function readSessionToken(token: string | undefined, now = Date.now()): Session | null {
  if (!token || token.length > 1024) return null;
  const [payload, mac] = token.split(".");
  if (!payload || !mac) return null;
  let want: Buffer;
  try { want = Buffer.from(sign(payload), "base64url"); } catch { return null; }
  const got = Buffer.from(mac, "base64url");
  if (got.length !== want.length || !timingSafeEqual(got, want)) return null;
  try {
    const s = JSON.parse(Buffer.from(payload, "base64url").toString()) as Session;
    if (typeof s.exp !== "number" || s.exp <= now) return null;
    if (s.v !== (process.env.SESSION_VERSION ?? "1")) return null;
    return s;
  } catch { return null; }
}

export function cookieOptions(maxAgeSeconds: number) {
  return { httpOnly: true, secure: httpsOnly, sameSite: "strict" as const, path: "/", maxAge: maxAgeSeconds };
}
