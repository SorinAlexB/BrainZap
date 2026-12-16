"use client";
// The Workbench: a terminal in the browser wired to a shell on the learner's own VM through the
// local BrainZap bridge (../bridge). The browser talks only to ws://127.0.0.1, so the SSH key stays
// with the bridge on the learner's computer and never reaches the reader's server.
import type { FitAddon } from "@xterm/addon-fit";
import type { Terminal } from "@xterm/xterm";
import "@xterm/xterm/css/xterm.css";
import { useEffect, useRef, useState } from "react";

type Status = "idle" | "connecting" | "connected" | "error";
const PORT_KEY = "bz-bridge-port";

export function Workbench() {
  const hostEl = useRef<HTMLDivElement>(null);
  const term = useRef<Terminal | null>(null);
  const fit = useRef<FitAddon | null>(null);
  const ws = useRef<WebSocket | null>(null);
  const [origin, setOrigin] = useState("");
  const [port, setPort] = useState("7681");
  const [code, setCode] = useState("");
  const [status, setStatus] = useState<Status>("idle");
  const [message, setMessage] = useState("Not connected.");

  const send = (msg: object) => {
    if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify(msg));
  };

  useEffect(() => {
    setOrigin(location.origin);
    setPort(localStorage.getItem(PORT_KEY) ?? "7681");
    let disposed = false;
    let observer: ResizeObserver | null = null;
    (async () => {
      const [{ Terminal }, { FitAddon }] = await Promise.all([import("@xterm/xterm"), import("@xterm/addon-fit")]);
      if (disposed || !hostEl.current) return;
      const t = new Terminal({
        cursorBlink: true,
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace",
        fontSize: 14,
        scrollback: 5000,
        theme: { background: "#0f0d0a", foreground: "#e9e1cf", cursor: "#d4b06a", selectionBackground: "#4a3f2a" },
      });
      const f = new FitAddon();
      t.loadAddon(f);
      t.open(hostEl.current);
      f.fit();
      t.writeln("BrainZap Workbench");
      t.writeln("Start the bridge on your computer, paste its pairing code and press Connect.");
      t.onData((data) => send({ type: "data", data }));
      t.onResize(({ cols, rows }) => send({ type: "resize", cols, rows }));
      term.current = t;
      fit.current = f;
      observer = new ResizeObserver(() => fit.current?.fit());
      observer.observe(hostEl.current);
    })();
    return () => {
      disposed = true;
      observer?.disconnect();
      ws.current?.close();
      term.current?.dispose();
    };
  }, []);

  function connect(e: React.FormEvent) {
    e.preventDefault();
    const p = Number(port);
    if (!Number.isInteger(p) || p < 1024 || p > 65535) return fail("The port must be a number from 1024 to 65535.");
    if (!code.trim()) return fail("Paste the pairing code the bridge printed.");
    localStorage.setItem(PORT_KEY, String(p));
    ws.current?.close();
    setStatus("connecting");
    setMessage("Reaching the bridge...");
    const socket = new WebSocket(`ws://127.0.0.1:${p}/term`);
    ws.current = socket;
    const token = code.trim();
    setCode("");
    let failed = false;
    socket.onopen = () => {
      const t = term.current;
      socket.send(JSON.stringify({ type: "auth", token, cols: t?.cols ?? 80, rows: t?.rows ?? 24 }));
      t?.focus();
    };
    socket.onmessage = (ev) => {
      let msg: { type: string; data?: string; text?: string };
      try { msg = JSON.parse(String(ev.data)); } catch { return; }
      if (msg.type === "data" && msg.data) term.current?.write(msg.data);
      else if (msg.type === "status" && msg.text) {
        setMessage(msg.text);
        if (msg.text.startsWith("Connected")) setStatus("connected");
      } else if (msg.type === "error" && msg.text) {
        failed = true;
        fail(msg.text);
        term.current?.writeln(`\r\n\x1b[31m${msg.text}\x1b[0m`);
      }
    };
    socket.onerror = () => {
      if (failed) return;
      failed = true;
      fail(`Could not reach the bridge on port ${p}. Is it running, started with --origin ${location.origin}?`);
    };
    socket.onclose = () => {
      if (ws.current === socket) ws.current = null;
      if (!failed) { setStatus("idle"); setMessage("Disconnected."); }
    };
  }

  function fail(text: string) {
    setStatus("error");
    setMessage(text);
  }

  function disconnect() {
    ws.current?.close();
    setStatus("idle");
    setMessage("Disconnected.");
  }

  const command = `node bridge/bridge.mjs --host you@your-vm --origin ${origin || "https://your-reader"}`;

  return (
    <main className="wb">
      <section className="wb-side">
        <div className="eyebrow">Final assignment</div>
        <h1>Workbench</h1>
        <p className="wb-lead">
          A terminal on <strong>your own VM</strong>, in the reader. Run Neovim with LazyVim there and build the
          orders SaaS without leaving the book. The connection goes from this page to a small bridge on your
          computer, and from the bridge to the VM over SSH. Your SSH key stays on your computer.
        </p>
        <ol className="wb-steps">
          <li>Start a VM you own (a local one with Multipass, UTM or VirtualBox is fine) and check that <code>ssh you@your-vm</code> works from this computer.</li>
          <li>In a clone of the BrainZap repository, run <code>npm ci --prefix bridge</code> once, then start the bridge from the repository folder:
            <pre className="wb-cmd">{command}</pre>
            On first contact it prints the VM&apos;s host key fingerprint. Check it on the VM, then restart with <code>--trust</code> followed by that fingerprint.
          </li>
          <li>Paste the pairing code it prints and connect. Your browser may ask whether this page may connect to apps on your device: allow it.</li>
        </ol>
        <form className="wb-form" onSubmit={connect}>
          <label>Bridge port
            <input inputMode="numeric" value={port} onChange={(e) => setPort(e.target.value)} />
          </label>
          <label>Pairing code
            <input type="password" autoComplete="off" value={code} onChange={(e) => setCode(e.target.value)} placeholder="from the bridge's window" />
          </label>
          <div className="wb-actions">
            <button className="btn primary" type="submit" disabled={status === "connecting"}>Connect</button>
            <button className="btn" type="button" onClick={disconnect} disabled={status === "idle"}>Disconnect</button>
          </div>
        </form>
        <p className={`wb-status wb-${status}`} role="status">{message}</p>
        <details className="wb-tips">
          <summary>Set up Neovim and LazyVim on the VM</summary>
          <p>Install a recent Neovim, git and a C compiler, then use the LazyVim starter:</p>
          <pre className="wb-cmd">git clone https://github.com/LazyVim/starter ~/.config/nvim{"\n"}rm -rf ~/.config/nvim/.git{"\n"}nvim</pre>
          <p>LazyVim lists the minimum Neovim version and other requirements on <a href="https://www.lazyvim.org/installation" target="_blank" rel="noreferrer">its installation page</a>.</p>
          <p>Browsers keep a few shortcuts for themselves, such as Ctrl+W and Ctrl+T. Use the app or full-screen mode, or remap those keys in Neovim.</p>
        </details>
      </section>
      <section className="wb-term" aria-label="Terminal">
        <div ref={hostEl} className="wb-xterm" />
      </section>
    </main>
  );
}
