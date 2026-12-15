#!/usr/bin/env node
// BrainZap bridge: relays the reader's Workbench terminal to a shell on your own VM over SSH.
//
// It runs on your computer, listens on 127.0.0.1 only, and opens the SSH connection itself with
// your ssh-agent (or a key file on this computer). The reader, wherever it is hosted, never sees
// the key: the browser talks straight to this process over a loopback WebSocket.
//
// Guards: loopback-only listener, exact Origin and Host checks, a one-off pairing code checked in
// constant time, an explicitly trusted host key fingerprint, one terminal at a time, no agent or
// port forwarding.
import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import { readFileSync, realpathSync } from "node:fs";
import { createServer } from "node:http";
import { homedir } from "node:os";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import ssh2 from "ssh2";
import { WebSocketServer } from "ws";

const { Client } = ssh2;
const AUTH_TIMEOUT_MS = 10_000;

/** OpenSSH-style fingerprint of a raw public key blob: SHA256:<base64 without padding>. */
export function fingerprint(keyBlob) {
  return "SHA256:" + createHash("sha256").update(keyBlob).digest("base64").replace(/=+$/, "");
}

function parseTarget(target) {
  const at = target.lastIndexOf("@");
  if (at <= 0 || at === target.length - 1) throw new Error("--host must look like user@hostname");
  return { username: target.slice(0, at), host: target.slice(at + 1) };
}

function sameSecret(a, b) {
  const x = Buffer.from(String(a)), y = Buffer.from(String(b));
  return x.length === y.length && timingSafeEqual(x, y);
}

const clampSize = (n, fallback) => (Number.isInteger(n) && n >= 2 && n <= 1000 ? n : fallback);

/**
 * Start the bridge. Returns { port, token, close() } once it is listening.
 * Options: target "user@host", origins (allowed page origins), port (0 picks a free one),
 * sshPort, identity (path to a private key file; otherwise SSH_AUTH_SOCK is used), trust
 * (expected host key fingerprint), command (run instead of a login shell), log.
 */
export async function startBridge(opts) {
  const { username, host } = parseTarget(opts.target);
  const origins = new Set(opts.origins.map((o) => o.replace(/\/+$/, "")));
  const log = opts.log ?? ((...a) => console.error(...a));
  const token = opts.token ?? randomBytes(18).toString("base64url");
  let active = false;

  const http = createServer((_req, res) => {
    res.writeHead(404, { "content-type": "text/plain" }).end("BrainZap bridge: open the Workbench in the reader.\n");
  });
  const wss = new WebSocketServer({ noServer: true, maxPayload: 256 * 1024 });

  http.on("upgrade", (req, socket, head) => {
    const deny = (code, why) => {
      log(`refused a connection: ${why}`);
      socket.end(`HTTP/1.1 ${code} ${why}\r\nConnection: close\r\n\r\n`);
    };
    const { port } = http.address();
    const hostHeader = String(req.headers.host ?? "").toLowerCase();
    if (![`127.0.0.1:${port}`, `localhost:${port}`].includes(hostHeader)) return deny(421, "Misdirected Request");
    if (new URL(req.url ?? "/", "http://x").pathname !== "/term") return deny(404, "Not Found");
    if (!origins.has(String(req.headers.origin ?? ""))) return deny(403, "Forbidden origin");
    if (active) return deny(409, "Conflict");
    wss.handleUpgrade(req, socket, head, (ws) => session(ws));
  });

  function session(ws) {
    active = true;
    let conn = null, stream = null, authed = false;
    const send = (msg) => { if (ws.readyState === ws.OPEN) ws.send(JSON.stringify(msg)); };
    const fail = (text) => { send({ type: "error", text }); ws.close(4000, "error"); };
    const authTimer = setTimeout(() => { if (!authed) fail("Pairing timed out."); }, AUTH_TIMEOUT_MS);

    ws.on("close", () => {
      clearTimeout(authTimer);
      active = false;
      stream?.end();
      conn?.end();
    });

    ws.on("message", (raw) => {
      let msg;
      try { msg = JSON.parse(String(raw)); } catch { return fail("Bad message."); }
      if (!authed) {
        if (msg.type !== "auth" || !sameSecret(msg.token ?? "", token)) {
          log("refused a connection: wrong pairing code");
          return fail("Wrong pairing code. Copy it again from the bridge's terminal window.");
        }
        authed = true;
        clearTimeout(authTimer);
        openSsh(clampSize(msg.cols, 80), clampSize(msg.rows, 24));
        return;
      }
      if (msg.type === "data" && typeof msg.data === "string") stream?.write(msg.data);
      else if (msg.type === "resize") stream?.setWindow(clampSize(msg.rows, 24), clampSize(msg.cols, 80), 0, 0);
    });

    function openSsh(cols, rows) {
      send({ type: "status", text: `Connecting to ${username}@${host}...` });
      conn = new Client();
      let seenFingerprint = null;
      conn.on("ready", () => {
        const onStream = (err, s) => {
          if (err) return fail(`Could not open a shell: ${err.message}`);
          stream = s;
          send({ type: "status", text: `Connected to ${host}.` });
          s.on("data", (d) => send({ type: "data", data: d.toString("utf8") }));
          s.stderr?.on("data", (d) => send({ type: "data", data: d.toString("utf8") }));
          s.on("close", () => { send({ type: "status", text: "The remote shell ended." }); ws.close(1000, "done"); });
        };
        const pty = { term: "xterm-256color", cols, rows };
        if (opts.command) conn.exec(opts.command, { pty }, onStream);
        else conn.shell(pty, onStream);
      });
      conn.on("error", (e) => {
        if (seenFingerprint) {
          log(`host key ${seenFingerprint} is not trusted. Check it on the VM, then restart with --trust ${seenFingerprint}`);
          return fail(`The VM's host key ${seenFingerprint} is not trusted yet. Check it on the VM with ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub, then restart the bridge with --trust ${seenFingerprint}`);
        }
        fail(`SSH error: ${e.message}`);
      });
      const auth = opts.identity
        ? { privateKey: readFileSync(opts.identity.replace(/^~(?=\/)/, homedir())), passphrase: process.env.BRAINZAP_SSH_PASSPHRASE }
        : { agent: process.env.SSH_AUTH_SOCK };
      if (!opts.identity && !process.env.SSH_AUTH_SOCK) return fail("No ssh-agent found. Start one and ssh-add your key, or restart the bridge with --identity.");
      conn.connect({
        host,
        port: opts.sshPort ?? 22,
        username,
        ...auth,
        agentForward: false,
        readyTimeout: 15_000,
        keepaliveInterval: 15_000,
        hostVerifier: (key) => {
          const fp = fingerprint(key);
          if (opts.trust && sameSecret(fp, opts.trust)) return true;
          seenFingerprint = fp;
          return false;
        },
      });
    }
  }

  await new Promise((resolve, reject) => {
    http.once("error", reject);
    http.listen(opts.port ?? 7681, "127.0.0.1", resolve);
  });
  return {
    port: http.address().port,
    address: http.address().address,
    token,
    close: () => new Promise((r) => { for (const c of wss.clients) c.terminate(); http.close(() => r()); }),
  };
}

async function main() {
  const { values } = parseArgs({
    options: {
      host: { type: "string" },
      origin: { type: "string", multiple: true },
      port: { type: "string", default: "7681" },
      "ssh-port": { type: "string", default: "22" },
      identity: { type: "string" },
      trust: { type: "string" },
      command: { type: "string" },
      help: { type: "boolean", short: "h" },
    },
  });
  if (values.help || !values.host || !values.origin?.length) {
    console.error(`Usage: brainzap-bridge --host user@vm --origin https://your-reader.example [options]

  --host user@vm        the VM to open a shell on (your own machine or one you are allowed to use)
  --origin URL          the reader's address, exactly as in the browser bar (repeat for several)
  --trust SHA256:...    the VM's host key fingerprint (the bridge prints it on first contact)
  --identity PATH       a private key file on this computer (default: your ssh-agent)
  --ssh-port N          SSH port on the VM (default 22)
  --port N              local port for the Workbench (default 7681, always on 127.0.0.1)
  --command CMD         run this instead of a login shell, for example "nvim"`);
    process.exit(values.help ? 0 : 2);
  }
  const bridge = await startBridge({
    target: values.host,
    origins: values.origin,
    port: Number(values.port),
    sshPort: Number(values["ssh-port"]),
    identity: values.identity,
    trust: values.trust,
    command: values.command,
  });
  console.error(`BrainZap bridge listening on ws://127.0.0.1:${bridge.port} for ${values.origin.join(", ")}`);
  console.error(`Pairing code: ${bridge.token}`);
  if (!values.trust) console.error("No --trust given yet: the first connection will print the VM's host key fingerprint for you to check.");
  const stop = () => bridge.close().then(() => process.exit(0));
  process.on("SIGINT", stop);
  process.on("SIGTERM", stop);
}

const invokedDirectly = (() => { try { return import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href; } catch { return false; } })();
if (invokedDirectly) {
  main().catch((e) => { console.error(e.message); process.exit(1); });
}
