// "Temporary" API keys: pasted in the browser once, then kept only inside an
// AES-256-GCM sealed, HttpOnly cookie that is bound to the current session id and
// expires with it. The browser's JavaScript never sees the key again, the server
// never writes it to disk, and the cookie is useless with any other session.
import { createCipheriv, createDecipheriv, randomBytes } from "node:crypto";
import { cookies } from "next/headers";
import { cookieOptions, deriveKey, type Session } from "./auth";
import { httpsOnly } from "./config";

export const KEYS_COOKIE = httpsOnly ? "__Host-bz_keys" : "bz_keys";
export type ApiProvider = "anthropic" | "openai" | "openrouter";
type Sealed = Partial<Record<ApiProvider, string>>;

function seal(data: Sealed, sid: string): string {
  const iv = randomBytes(12);
  const c = createCipheriv("aes-256-gcm", deriveKey("api-keys"), iv);
  c.setAAD(Buffer.from(sid));
  const body = Buffer.concat([c.update(JSON.stringify(data)), c.final()]);
  return [iv, c.getAuthTag(), body].map((b) => b.toString("base64url")).join(".");
}

function unseal(value: string | undefined, sid: string): Sealed {
  if (!value) return {};
  try {
    const [iv, tag, body] = value.split(".").map((s) => Buffer.from(s, "base64url"));
    const d = createDecipheriv("aes-256-gcm", deriveKey("api-keys"), iv);
    d.setAAD(Buffer.from(sid));
    d.setAuthTag(tag);
    return JSON.parse(Buffer.concat([d.update(body), d.final()]).toString());
  } catch {
    return {};
  }
}

export async function sessionKeys(s: Session): Promise<Sealed> {
  return unseal((await cookies()).get(KEYS_COOKIE)?.value, s.sid);
}

export async function setSessionKey(s: Session, provider: ApiProvider, key: string | null) {
  const jar = await cookies();
  const data = unseal(jar.get(KEYS_COOKIE)?.value, s.sid);
  if (key) data[provider] = key; else delete data[provider];
  const maxAge = Math.max(0, Math.floor((s.exp - Date.now()) / 1000));
  if (!Object.keys(data).length) jar.set(KEYS_COOKIE, "", cookieOptions(0));
  else jar.set(KEYS_COOKIE, seal(data, s.sid), cookieOptions(maxAge));
}

export function looksLikeKey(provider: ApiProvider, key: string): boolean {
  if (key.length < 20 || key.length > 300 || /\s/.test(key)) return false;
  if (provider === "anthropic") return key.startsWith("sk-ant-");
  if (provider === "openrouter") return key.startsWith("sk-or-");
  return key.startsWith("sk-");
}
