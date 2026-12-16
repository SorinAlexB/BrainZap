"use client";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import type { ProviderInfo } from "@/lib/availability";
import type { QuizItem, Stack } from "@/lib/content";
import { Assistant, type AskRequest } from "./Assistant";
import { LogoutButton, ThemeToggle } from "./Chrome";
import { IconBook, IconChat, IconClose, IconMenu, IconSide } from "./Icons";
import { Play } from "./Play";
import { Quiz } from "./Quiz";
import type { Level } from "@/lib/levels/types.ts";
import { Toc } from "./Toc";

type Nav = { href: string; title: string; label: string } | null;
type Props = {
  stack: Stack; part: string; slug: string; title: string; label: string; track?: "Core" | "Deep"; partTitle: string;
  position: number; prev: Nav; next: Nav; providers: ProviderInfo[]; quiz: QuizItem[];
  lesson: React.ReactNode; exercises: React.ReactNode | null;
  level?: Level | null; levelBrief?: React.ReactNode;
};
type Tab = "lesson" | "exercises" | "quiz" | "play";

function usePref<T>(key: string, initial: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(initial);
  useEffect(() => { try { const s = localStorage.getItem(key); if (s !== null) setV(JSON.parse(s)); } catch {} }, [key]);
  const set = useCallback((nv: T) => { setV(nv); try { localStorage.setItem(key, JSON.stringify(nv)); } catch {} }, [key]);
  return [v, set];
}

export function ReaderShell(p: Props) {
  const router = useRouter();
  const search = useSearchParams();
  const [tab, setTab] = useState<Tab>((search.get("tab") as Tab) || "lesson");
  const [drawer, setDrawer] = useState(false);
  const [assistantOpen, setAssistantOpen] = usePref("bz-assistant-open", true);
  const [side, setSide] = usePref<"left" | "right">("bz-assistant-side", "right");
  const [width, setWidth] = usePref("bz-assistant-width", 420);
  const [ask, setAsk] = useState<AskRequest | null>(null);
  const [sel, setSel] = useState<{ text: string; x: number; y: number } | null>(null);
  const [progress, setProgress] = useState(0);
  const [back, setBack] = useState(false);
  const desk = useRef<HTMLDivElement>(null);
  const pageRef = useRef<HTMLElement>(null);

  // Page-turn direction and "last read" bookkeeping.
  useEffect(() => {
    try {
      setBack(sessionStorage.getItem("bz-turn") === "back");
      sessionStorage.removeItem("bz-turn");
      localStorage.setItem(`bz-last:${p.stack.id}`, JSON.stringify({ href: location.pathname, title: `${p.label} ${p.title}` }));
    } catch {}
    desk.current?.scrollTo({ top: 0 });
  }, [p.stack.id, p.label, p.title]);

  // Reading progress; a chapter counts as read once you reach the end.
  useEffect(() => {
    const el = desk.current;
    if (!el) return;
    const onScroll = () => {
      setSel(null);
      const max = el.scrollHeight - el.clientHeight;
      const f = max > 0 ? el.scrollTop / max : 1;
      setProgress(f);
      if (f > 0.9 && p.slug !== "index") {
        try {
          const k = `bz-done:${p.stack.id}`;
          const s = new Set<string>(JSON.parse(localStorage.getItem(k) ?? "[]"));
          if (!s.has(`${p.part}/${p.slug}`)) { s.add(`${p.part}/${p.slug}`); localStorage.setItem(k, JSON.stringify([...s])); }
        } catch {}
      }
    };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, [p.stack.id, p.part, p.slug]);

  // Arrow keys turn pages.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, [contenteditable]") || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "ArrowRight" && p.next) { router.push(p.next.href); }
      if (e.key === "ArrowLeft" && p.prev) { try { sessionStorage.setItem("bz-turn", "back"); } catch {} router.push(p.prev.href); }
      if (e.key === "Escape") { setDrawer(false); setSel(null); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [p.next, p.prev, router]);

  // Select text in the page -> "Ask about this".
  useEffect(() => {
    const onUp = () => {
      const s = window.getSelection();
      const text = s?.toString().trim() ?? "";
      if (!s || !text || text.length < 3 || !pageRef.current?.contains(s.anchorNode)) { setSel(null); return; }
      const r = s.getRangeAt(0).getBoundingClientRect();
      setSel({ text: text.slice(0, 4000), x: Math.min(window.innerWidth - 120, Math.max(120, r.left + r.width / 2)), y: Math.min(window.innerHeight - 20, Math.max(100, r.top)) });
    };
    document.addEventListener("mouseup", onUp);
    document.addEventListener("keyup", onUp);
    return () => { document.removeEventListener("mouseup", onUp); document.removeEventListener("keyup", onUp); };
  }, []);

  const askTutor = (text: string, selection?: string) => {
    setAssistantOpen(true);
    setAsk({ text, selection, id: Date.now() });
  };

  // Drag to resize the assistant.
  const startResize = (e: React.PointerEvent) => {
    e.preventDefault();
    const startX = e.clientX, startW = width;
    const move = (ev: PointerEvent) => {
      const d = side === "right" ? startX - ev.clientX : ev.clientX - startX;
      setWidth(Math.min(760, Math.max(320, startW + d)));
    };
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  const chapterKey = `${p.stack.id}/${p.part}/${p.slug}`;
  return (
    <div className={`reader ${assistantOpen ? "with-assistant" : ""} ${side}`} style={{ ["--assistant-w" as string]: `${width}px` }}>
      <div className="desk" ref={desk}>
        <div className="readbar">
          <button className="icon-btn" onClick={() => setDrawer(true)} aria-label="Contents" title="Contents"><IconMenu /></button>
          <Link className="icon-btn" href={`/read/${p.stack.id}`} aria-label="Book cover" title="Book cover"><IconBook /></Link>
          <div className="where">
            <small>{p.stack.title} · {p.partTitle}</small>
            <span>{p.slug === "index" ? p.partTitle : `${p.label} ${p.title}`}</span>
          </div>
          <span className="spacer" />
          <ThemeToggle />
          {assistantOpen && (
            <button className="icon-btn" onClick={() => setSide(side === "right" ? "left" : "right")} aria-label="Move the assistant to the other side" title="Move the assistant to the other side">
              <span style={{ display: "inline-flex", transform: side === "left" ? "scaleX(-1)" : undefined }}><IconSide /></span>
            </button>
          )}
          <button className="icon-btn" aria-pressed={assistantOpen} onClick={() => setAssistantOpen(!assistantOpen)} aria-label="Study companion" title="Study companion"><IconChat /></button>
          <LogoutButton />
          <div className="progress" style={{ width: `${progress * 100}%` }} />
        </div>

        <div className="page-holder">
          <article className={`page ${back ? "back" : ""}`} key={chapterKey} ref={pageRef}>
            <div className="folio">
              <span>{p.slug === "index" ? p.label : `Chapter ${p.label}`}</span>
              <span>{p.track === "Deep" ? <span className="badge deep">Deep</span> : p.track ? <span className="badge">Core</span> : p.partTitle}</span>
            </div>
            {(p.exercises || p.quiz.length > 0 || p.level) && (
              <div className="tabs" role="tablist">
                <button role="tab" aria-selected={tab === "lesson"} onClick={() => setTab("lesson")}>Lesson</button>
                {p.exercises && <button role="tab" aria-selected={tab === "exercises"} onClick={() => setTab("exercises")}>Exercises</button>}
                {p.quiz.length > 0 && <button role="tab" aria-selected={tab === "quiz"} onClick={() => setTab("quiz")}>Self-check · {p.quiz.length}</button>}
                {p.level && <button role="tab" aria-selected={tab === "play"} onClick={() => setTab("play")}>{p.level.kind === "system" ? "Build the System" : "Play"}</button>}
              </div>
            )}
            <div hidden={tab !== "lesson"}>{p.lesson}</div>
            {p.exercises && <div hidden={tab !== "exercises"}>{p.exercises}</div>}
            {tab === "quiz" && <Quiz items={p.quiz} onAskTutor={(q) => askTutor(q)} />}
            {tab === "play" && p.level && <Play level={p.level} levelKey={`${p.stack.id}/${p.part}/${p.slug}`} brief={p.levelBrief} onAskTutor={(q) => askTutor(q)} />}

            <nav className="turns" aria-label="Turn the page">
              {p.prev && (
                <Link href={p.prev.href} onClick={() => { try { sessionStorage.setItem("bz-turn", "back"); } catch {} }}>
                  <small>← {p.prev.label}</small>{p.prev.title}
                </Link>
              )}
              {p.next && <Link className="next" href={p.next.href}><small>{p.next.label} →</small>{p.next.title}</Link>}
            </nav>
          </article>
        </div>
      </div>

      {assistantOpen && (
        <Assistant
          key={chapterKey}
          chapterKey={chapterKey}
          stack={p.stack.id}
          part={p.part}
          slug={p.slug}
          chapterTitle={p.slug === "index" ? p.partTitle : `${p.label} ${p.title}`}
          providers={p.providers}
          ask={ask}
          onClose={() => setAssistantOpen(false)}
          onProvidersChanged={() => router.refresh()}
          resizer={<div className="resizer" onPointerDown={startResize} role="separator" aria-orientation="vertical" aria-label="Resize" />}
        />
      )}

      {sel && (
        <button
          className="ask-pop"
          style={{ left: sel.x, top: sel.y }}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => { askTutor("Explain this passage in a different way, then check that I got it.", sel.text); setSel(null); window.getSelection()?.removeAllRanges(); }}
        >
          Ask the companion about this
        </button>
      )}

      {drawer && (
        <>
          <div className="drawer-backdrop" onClick={() => setDrawer(false)} />
          <aside className="drawer" aria-label="Contents">
            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button className="icon-btn" onClick={() => setDrawer(false)} aria-label="Close"><IconClose /></button>
            </div>
            <Toc stack={p.stack} current={{ part: p.part, slug: p.slug }} onNavigate={() => setDrawer(false)} />
          </aside>
        </>
      )}
    </div>
  );
}
