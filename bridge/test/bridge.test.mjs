// End-to-end tests for the bridge against an in-process SSH server (no real VM needed).
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";
import ssh2 from "ssh2";
import WebSocket from "ws";
import { fingerprint, startBridge } from "../bridge.mjs";

const { Server, utils } = ssh2;
const ORIGIN = "https://reader.example";

let sshServer, sshPort, hostFp, identityPath;
const windowChanges = [];

before(async () => {
  const hostKey = utils.generateKeyPairSync("ed25519");
  const userKey = utils.generateKeyPairSync("ed25519");
  const dir = mkdtempSync(join(tmpdir(), "bz-bridge-"));
  identityPath = join(dir, "id_ed25519");
  writeFileSync(identityPath, userKey.private, { mode: 0o600 });
  hostFp = fingerprint(utils.parseKey(hostKey.public).getPublicSSH());
  const allowed = utils.parseKey(userKey.public);

  sshServer = new Server({ hostKeys: [hostKey.private] }, (client) => {
    client.on("authentication", (ctx) => {
      const keyOk = ctx.method === "publickey" && ctx.key.algo === allowed.type && ctx.key.data.equals(allowed.getPublicSSH());
      if (keyOk && (!ctx.signature || allowed.verify(ctx.blob, ctx.signature, ctx.hashAlgo) === true)) return ctx.accept();
      ctx.reject(["publickey"]);
    });
    client.on("ready", () => {
      client.on("session", (accept) => {
        const session = accept();
        session.on("pty", (ok) => ok && ok());
        session.on("window-change", (ok, _no, info) => { windowChanges.push([info.cols, info.rows]); ok && ok(); });
        session.on("shell", (ok) => {
          const stream = ok();
          stream.write("welcome\r\n");
          stream.on("data", (d) => stream.write("echo:" + d.toString()));
        });
      });
    });
    client.on("error", () => {});
  });
  await new Promise((r) => sshServer.listen(0, "127.0.0.1", r));
  sshPort = sshServer.address().port;
});

after(() => sshServer.close());

function bridge(extra = {}) {
  return startBridge({
    target: "learner@127.0.0.1", origins: [ORIGIN], port: 0, sshPort, identity: identityPath,
    trust: hostFp, log: () => {}, ...extra,
  });
}

function connect(port, { origin = ORIGIN, host } = {}) {
  return new WebSocket(`ws://127.0.0.1:${port}/term`, { origin, headers: host ? { host } : {} });
}

function collect(ws) {
  const msgs = [];
  ws.on("message", (m) => msgs.push(JSON.parse(String(m))));
  return msgs;
}

async function until(fn, ms = 3000) {
  const end = Date.now() + ms;
  while (Date.now() < end) { if (fn()) return; await new Promise((r) => setTimeout(r, 20)); }
  throw new Error("timed out waiting");
}

const opened = (ws) => new Promise((resolve, reject) => { ws.once("open", resolve); ws.once("error", reject); });
const rejected = (ws) => new Promise((resolve) => { ws.once("unexpected-response", (_req, res) => resolve(res.statusCode)); ws.once("error", () => resolve("error")); });

test("listens on the loopback interface only", async () => {
  const b = await bridge();
  try { assert.equal(b.address, "127.0.0.1"); } finally { await b.close(); }
});

test("relays a terminal after pairing, including resizes", async () => {
  const b = await bridge();
  try {
    const ws = connect(b.port);
    const msgs = collect(ws);
    await opened(ws);
    ws.send(JSON.stringify({ type: "auth", token: b.token, cols: 100, rows: 30 }));
    await until(() => msgs.some((m) => m.type === "data" && m.data.includes("welcome")));
    ws.send(JSON.stringify({ type: "data", data: "nvim\r" }));
    await until(() => msgs.some((m) => m.type === "data" && m.data.includes("echo:nvim")));
    ws.send(JSON.stringify({ type: "resize", cols: 120, rows: 40 }));
    await until(() => windowChanges.some(([c, r]) => c === 120 && r === 40));
    ws.close();
  } finally { await b.close(); }
});

test("refuses a page from another origin", async () => {
  const b = await bridge();
  try { assert.equal(await rejected(connect(b.port, { origin: "https://evil.example" })), 403); } finally { await b.close(); }
});

test("refuses a request for another host name (DNS rebinding)", async () => {
  const b = await bridge();
  try { assert.equal(await rejected(connect(b.port, { host: "attacker.example:" + b.port })), 421); } finally { await b.close(); }
});

test("refuses a wrong pairing code", async () => {
  const b = await bridge();
  try {
    const ws = connect(b.port);
    const msgs = collect(ws);
    await opened(ws);
    ws.send(JSON.stringify({ type: "auth", token: "guess", cols: 80, rows: 24 }));
    await until(() => msgs.some((m) => m.type === "error" && /pairing code/.test(m.text)));
  } finally { await b.close(); }
});

test("refuses an untrusted host key and shows its fingerprint", async () => {
  const b = await bridge({ trust: "SHA256:somethingelse" });
  try {
    const ws = connect(b.port);
    const msgs = collect(ws);
    await opened(ws);
    ws.send(JSON.stringify({ type: "auth", token: b.token, cols: 80, rows: 24 }));
    await until(() => msgs.some((m) => m.type === "error" && m.text.includes(hostFp)));
    assert.ok(!msgs.some((m) => m.type === "data"), "no shell output before the host key is trusted");
  } finally { await b.close(); }
});

test("allows one terminal at a time", async () => {
  const b = await bridge();
  try {
    const first = connect(b.port);
    await opened(first);
    assert.equal(await rejected(connect(b.port)), 409);
    first.close();
  } finally { await b.close(); }
});
