#!/usr/bin/env node
// One-time owner setup. Creates the passphrase hash, the session secret and (recommended,
// required on Vercel) an authenticator-app secret.
//
//   npm run setup               writes .env.local for running on this computer
//   npm run setup -- --vercel   prints the variables to add in Vercel (writes nothing)
import { randomBytes, scrypt as scryptCb, createHmac } from "node:crypto";
import { existsSync, writeFileSync, chmodSync, readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { promisify } from "node:util";
import QRCode from "qrcode";

const scrypt = promisify(scryptCb);
const vercel = process.argv.includes("--vercel");
const tty = Boolean(process.stdin.isTTY);
const rl = createInterface({ input: process.stdin, output: process.stdout, terminal: tty });
let muted = false;
const writeOut = rl._writeToOutput?.bind(rl);
if (writeOut) rl._writeToOutput = (s) => { if (!muted) writeOut(s); };
const queued = [];
let waiting = null;
rl.on("line", (l) => { if (waiting) { const w = waiting; waiting = null; w(l); } else queued.push(l); });
rl.on("close", () => { if (waiting) { console.error("\nSetup cancelled."); process.exit(1); } });

/** Asks a question; with hidden, what you type is not shown. Works with piped input too. */
async function ask(q, { hidden = false } = {}) {
  process.stdout.write(q);
  muted = hidden && tty;
  const a = await new Promise((res) => (queued.length ? res(queued.shift()) : (waiting = res)));
  if (muted) process.stdout.write("\n");
  muted = false;
  return hidden ? a : a.trim();
}
const yes = async (q, d = true) => { const a = (await ask(`${q} ${d ? "[Y/n]" : "[y/N]"} `)).toLowerCase(); return a ? a.startsWith("y") : d; };

const B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
function b32(buf) { let bits = 0, v = 0, o = ""; for (const b of buf) { v = (v << 8) | b; bits += 8; while (bits >= 5) { o += B32[(v >>> (bits - 5)) & 31]; bits -= 5; } } if (bits) o += B32[(v << (5 - bits)) & 31]; return o; }
function totp(secret, counter) {
  const m = Buffer.alloc(8); m.writeBigUInt64BE(BigInt(counter));
  const h = createHmac("sha1", secret).update(m).digest(); const off = h[h.length - 1] & 15;
  return String((h.readUInt32BE(off) & 0x7fffffff) % 1e6).padStart(6, "0");
}

console.log(`\nBrainZap reader: owner setup (${vercel ? "Vercel" : "this computer"})\n`);
if (!vercel && existsSync(".env.local") && !(await yes(".env.local already exists. Replace it? Everyone signed in will be signed out.", false))) process.exit(0);

let pw;
for (;;) {
  pw = await ask("Choose a passphrase (at least 12 characters, a few random words work well): ", { hidden: true });
  if (pw.length < 12) { console.log("Too short."); continue; }
  if ((await ask("Repeat it: ", { hidden: true })) !== pw) { console.log("They don't match."); continue; }
  break;
}
const N = 1 << 15, r = 8, p = 1, salt = randomBytes(16);
const hash = await scrypt(pw.normalize("NFKC"), salt, 32, { N, r, p, maxmem: 256 * N * r });
const env = {
  OWNER_PASSWORD_HASH: ["scrypt", N, r, p, salt.toString("base64url"), hash.toString("base64url")].join(":"),
  SESSION_SECRET: randomBytes(32).toString("base64url"),
};

if (vercel || (await yes("Add an authenticator app code (TOTP) as a second step? Recommended."))) {
  const secret = randomBytes(20);
  const s32 = b32(secret);
  const uri = `otpauth://totp/BrainZap:owner?secret=${s32}&issuer=BrainZap&algorithm=SHA1&digits=6&period=30`;
  console.log("\nScan this with your authenticator app (1Password, Google Authenticator, Aegis, ...):\n");
  console.log(await QRCode.toString(uri, { type: "terminal", small: true }));
  console.log(`Or enter the key by hand: ${s32}\n`);
  for (;;) {
    const code = (await ask("Type the 6-digit code it shows, to confirm: ")).replace(/\s/g, "");
    const c = Math.floor(Date.now() / 30000);
    if ([c - 1, c, c + 1].some((k) => totp(secret, k) === code)) break;
    console.log("That code doesn't match. Check the app's clock and try again.");
  }
  env.OWNER_TOTP_SECRET = s32;
}

if (vercel) {
  console.log("\nAdd these in Vercel → your project → Settings → Environment Variables (Production), marked Sensitive:\n");
  for (const [k, v] of Object.entries(env)) console.log(`${k}=${v}`);
  console.log("\nOr with the Vercel CLI, from the server folder (paste each value when asked):");
  for (const k of Object.keys(env)) console.log(`  vercel env add ${k} production --sensitive`);
  console.log("\nOptional: ANTHROPIC_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY to keep a key on the server instead of pasting one per session.");
  console.log("Then redeploy. Keep these values out of git, chat and screenshots.\n");
} else {
  env.ENABLE_LOCAL_SUBSCRIPTIONS = (await yes("Allow the companion to use the `claude` / `codex` command-line tools signed in on this computer (your subscriptions)?")) ? "1" : "0";
  const lines = [
    "# Created by `npm run setup`. Private: never commit or share this file.",
    ...Object.entries(env).map(([k, v]) => `${k}=${v}`),
    "# Optional: keep an API key on the server instead of pasting one per session.",
    "# ANTHROPIC_API_KEY=",
    "# OPENAI_API_KEY=",
    "# OPENROUTER_API_KEY=",
    "",
  ];
  writeFileSync(".env.local", lines.join("\n"), { mode: 0o600 });
  try { chmodSync(".env.local", 0o600); } catch {}
  const gi = existsSync(".gitignore") ? readFileSync(".gitignore", "utf8") : "";
  if (!/^\.env\.\*$/m.test(gi)) console.log("Warning: .env.local is not ignored by git here. Do not commit it.");
  console.log("\nSaved .env.local (readable only by you). Start the reader with:\n\n  npm run build && npm start     (or: npm run dev)\n\nthen open http://127.0.0.1:3000\n");
}
rl.close();
