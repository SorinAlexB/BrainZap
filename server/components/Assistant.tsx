"use client";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ProviderInfo } from "@/lib/availability";
import { IconClose, IconGear, IconSend, IconStop, IconTrash } from "./Icons";

export type AskRequest = { text: string; selection?: string; id: number };
type Msg = { role: "user" | "assistant"; content: string; selection?: string };

// Replies never load images (an image URL can carry data to another site), and links open in a new tab.
const mdComponents: Components = {
  img: ({ alt }) => <span className="faint">[image: {alt || "untitled"}]</span>,
  a: ({ href, children }) =>
    href && /^https?:\/\//i.test(href)
      ? <a href={href} target="_blank" rel="noopener noreferrer nofollow">{children}</a>
      : <span>{children}</span>,
};

const STARTERS = [
  "Give me the big idea of this chapter in three sentences.",
  "Explain the hardest part of this chapter with a small worked example.",
  "Quiz me on this chapter, one question at a time.",
  "How does this connect to what I've read before?",
];

export function Assistant(props: {
  chapterKey: string; stack: string; part: string; slug: string; chapterTitle: string;
  providers: ProviderInfo[]; ask: AskRequest | null; onClose: () => void; onProvidersChanged: () => void; resizer: React.ReactNode;
}) {
  const { providers } = props;
  const storeKey = `bz-chat:${props.chapterKey}`;
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [selection, setSelection] = useState<string | undefined>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [provider, setProvider] = useState<string>("");
  const [showSettings, setShowSettings] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  const handled = useRef<number>(0);

  const current = providers.find((p) => p.id === provider);
  const ready = Boolean(current?.ready);

  useEffect(() => {
    try { setMsgs(JSON.parse(sessionStorage.getItem(storeKey) ?? "[]")); } catch {}
    const saved = localStorage.getItem("bz-provider");
    const pick = providers.find((p) => p.id === saved && p.ready) ?? providers.find((p) => p.ready);
    setProvider(pick?.id ?? saved ?? "anthropic");
    if (!providers.some((p) => p.ready)) setShowSettings(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [storeKey]);
  useEffect(() => { try { sessionStorage.setItem(storeKey, JSON.stringify(msgs)); } catch {} }, [msgs, storeKey]);
  useEffect(() => { scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: "smooth" }); }, [msgs]);

  // A request from the page (selected passage, quiz button).
  useEffect(() => {
    const a = props.ask;
    if (!a || a.id === handled.current) return;
    handled.current = a.id;
    if (a.selection) { setSelection(a.selection); setInput(a.text); box.current?.focus(); }
    else void send(a.text);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.ask]);

  async function send(text: string, sel = selection) {
    const content = text.trim();
    if (!content || busy) return;
    if (!ready) { setShowSettings(true); setError("Choose how the companion should connect first."); return; }
    setError(null);
    const history: Msg[] = [...msgs, { role: "user", content, selection: sel }];
    setMsgs([...history, { role: "assistant", content: "" }]);
    setInput(""); setSelection(undefined); setBusy(true);
    const ctrl = new AbortController();
    abort.current = ctrl;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "content-type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          stack: props.stack, part: props.part, chapter: props.slug, provider,
          // Selections are folded into the message text on the server for the newest turn only.
          messages: history.map((m, i) => ({ role: m.role, content: i < history.length - 1 && m.selection ? `> ${m.selection}\n\n${m.content}` : m.content })),
          selection: sel,
        }),
      });
      if (!res.ok || !res.body) {
        const j = await res.json().catch(() => null);
        if (res.status === 401 && !j?.error?.includes("key")) { location.href = "/login"; return; }
        throw new Error(j?.error ?? `Request failed (${res.status}).`);
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let acc = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        acc += dec.decode(value, { stream: true });
        setMsgs([...history, { role: "assistant", content: acc }]);
      }
      if (!acc.trim()) setMsgs([...history, { role: "assistant", content: "*(No reply.)*" }]);
    } catch (e) {
      if ((e as Error).name === "AbortError") {
        setMsgs((m) => (m[m.length - 1]?.content ? m : m.slice(0, -1)));
      } else {
        // Nothing was answered: take the question back so it can be re-sent.
        setMsgs(msgs);
        setInput(content);
        setSelection(sel);
        setError((e as Error).message);
      }
    } finally {
      setBusy(false);
      abort.current = null;
    }
  }

  return (
    <aside className="assistant" aria-label="Study companion">
      {props.resizer}
      <header>
        <div className="title"><span className={`dot ${ready ? "ok" : ""}`} />Study companion</div>
        <span className="spacer" />
        <button className="icon-btn" onClick={() => { abort.current?.abort(); setMsgs([]); setError(null); }} title="New conversation" aria-label="New conversation"><IconTrash /></button>
        <button className="icon-btn" aria-pressed={showSettings} onClick={() => setShowSettings(!showSettings)} title="Connection" aria-label="Connection"><IconGear /></button>
        <button className="icon-btn" onClick={props.onClose} title="Hide" aria-label="Hide"><IconClose /></button>
      </header>

      {showSettings && (
        <ProviderSettings
          providers={providers}
          selected={provider}
          onSelect={(id) => { setProvider(id); try { localStorage.setItem("bz-provider", id); } catch {} }}
          onChanged={props.onProvidersChanged}
          onDone={() => setShowSettings(false)}
        />
      )}

      <div className="scroll" ref={scroller}>
        {msgs.length === 0 && (
          <div>
            <p style={{ fontFamily: "var(--font-serif)", fontSize: 16, lineHeight: 1.6, marginTop: 4 }}>
              I&apos;ve read <em>{props.chapterTitle}</em> along with you. Ask about anything on the page, or select a passage and ask about that.
            </p>
            <div className="starters">
              {STARTERS.map((s) => <button key={s} onClick={() => send(s)} disabled={busy}>{s}</button>)}
            </div>
          </div>
        )}
        {msgs.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="msg user">
              {m.selection && <span className="quote">{m.selection.slice(0, 240)}{m.selection.length > 240 ? "…" : ""}</span>}
              {m.content}
            </div>
          ) : (
            <div key={i} className="msg bot">
              {m.content ? <ReactMarkdown remarkPlugins={[remarkGfm]} components={mdComponents}>{m.content}</ReactMarkdown> : <span className="typing"><i /><i /><i /></span>}
            </div>
          ),
        )}
        {error && <div className="error" role="alert">{error}</div>}
      </div>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); void send(input); }}>
        {selection && (
          <div className="quote-chip">
            <span>“{selection}”</span>
            <button type="button" className="icon-btn" style={{ width: 22, height: 22 }} onClick={() => setSelection(undefined)} aria-label="Remove passage"><IconClose /></button>
          </div>
        )}
        <div className="row">
          <textarea
            ref={box}
            rows={1}
            value={input}
            placeholder={ready ? "Ask about this chapter…" : "Connect the companion first (gear icon)"}
            onChange={(e) => { setInput(e.target.value); e.target.style.height = "auto"; e.target.style.height = `${e.target.scrollHeight}px`; }}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void send(input); } }}
            maxLength={8000}
          />
          {busy
            ? <button type="button" className="btn" onClick={() => abort.current?.abort()} aria-label="Stop"><IconStop /></button>
            : <button className="btn primary" disabled={!input.trim()} aria-label="Send"><IconSend /></button>}
        </div>
        <div className="faint" style={{ fontSize: 11.5 }}>{current ? current.label : "Not connected"} · Enter to send, Shift+Enter for a new line</div>
      </form>
    </aside>
  );
}

function ProviderSettings(props: { providers: ProviderInfo[]; selected: string; onSelect: (id: string) => void; onChanged: () => void; onDone: () => void }) {
  const [keyDraft, setKeyDraft] = useState<Record<string, string>>({});
  const [msg, setMsg] = useState<string | null>(null);
  async function saveKey(provider: string, key: string | null) {
    setMsg(null);
    const r = await fetch("/api/keys", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ provider, key }) });
    const j = await r.json().catch(() => null);
    if (!r.ok) { setMsg(j?.error ?? "Could not save the key."); return; }
    setKeyDraft((d) => ({ ...d, [provider]: "" }));
    setMsg(key ? "Key saved for this session. It is sealed in a cookie only this server can read and is forgotten when you sign out." : "Key forgotten.");
    props.onSelect(provider);
    props.onChanged();
  }
  return (
    <div className="settings">
      <div style={{ fontSize: 13, color: "var(--ink-soft)" }}>How should the companion connect?</div>
      {props.providers.map((p) => (
        <label key={p.id} className={`prov ${props.selected === p.id ? "sel" : ""} ${p.kind === "subscription" && !p.ready ? "off" : ""}`}>
          <input type="radio" name="provider" checked={props.selected === p.id} onChange={() => props.onSelect(p.id)} disabled={p.kind === "subscription" && !p.ready} />
          <span className="lbl">{p.label}{p.ready && <span className="badge" style={{ marginLeft: 8 }}>ready</span>}</span>
          <span className="note">{p.note}</span>
          {p.kind === "api" && p.source !== "server" && (
            <span className="keyrow">
              {p.source === "session" ? (
                <button type="button" className="btn" onClick={() => saveKey(p.id, null)}>Forget key</button>
              ) : (
                <>
                  <input
                    type="password"
                    autoComplete="off"
                    spellCheck={false}
                    placeholder={p.id === "anthropic" ? "sk-ant-…" : p.id === "openrouter" ? "sk-or-…" : "sk-…"}
                    value={keyDraft[p.id] ?? ""}
                    onChange={(e) => setKeyDraft((d) => ({ ...d, [p.id]: e.target.value }))}
                  />
                  <button type="button" className="btn" disabled={!keyDraft[p.id]} onClick={() => saveKey(p.id, keyDraft[p.id])}>Save</button>
                </>
              )}
            </span>
          )}
        </label>
      ))}
      {msg && <div style={{ fontSize: 12.5, color: "var(--ink-soft)" }}>{msg}</div>}
      <div><button type="button" className="btn" onClick={props.onDone}>Done</button></div>
    </div>
  );
}
