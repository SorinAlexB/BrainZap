"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import type { Stack } from "@/lib/content";

const num = (partId: string, slug?: string) => (slug ? `${parseInt(partId, 10)}.${parseInt(slug, 10)}` : String(parseInt(partId, 10)));

export function useProgress(stackId: string) {
  const [done, setDone] = useState<Set<string>>(new Set());
  const [last, setLast] = useState<{ href: string; title: string } | null>(null);
  useEffect(() => {
    try {
      setDone(new Set(JSON.parse(localStorage.getItem(`bz-done:${stackId}`) ?? "[]")));
      setLast(JSON.parse(localStorage.getItem(`bz-last:${stackId}`) ?? "null"));
    } catch {}
  }, [stackId]);
  return { done, last };
}

export function ContinueReading({ stack }: { stack: Stack }) {
  const { last, done } = useProgress(stack.id);
  const first = stack.parts[0];
  const href = last?.href ?? `/read/${stack.id}/${first.id}/index`;
  return (
    <div style={{ display: "flex", gap: 14, alignItems: "center", flexWrap: "wrap" }}>
      <Link href={href} className="btn primary" style={{ textDecoration: "none", padding: "12px 18px" }}>
        {last ? "Continue reading" : "Start reading"}
      </Link>
      <span className="muted ui" style={{ fontSize: 14 }}>
        {last ? <>at <em>{last.title}</em></> : "from the beginning"}
        {done.size > 0 && <> · {done.size} of {stack.chapterCount} read</>}
      </span>
    </div>
  );
}

export function Toc({ stack, current, onNavigate }: { stack: Stack; current?: { part: string; slug: string }; onNavigate?: () => void }) {
  const { done } = useProgress(stack.id);
  return (
    <nav className="toc" aria-label="Contents">
      <h2>Contents</h2>
      {stack.parts.map((p) => (
        <details key={p.id} open={current ? current.part === p.id : undefined}>
          <summary>
            <span className="num">{num(p.id)}</span>
            <span className="t">{p.title}</span>
            <span className="c">{p.chapters.length}</span>
          </summary>
          <ol>
            <li>
              <Link href={`/read/${stack.id}/${p.id}/index`} onClick={onNavigate} aria-current={current?.part === p.id && current.slug === "index" ? "page" : undefined}>
                <span className="n">—</span><span className="tt"><em>About this part</em></span>
              </Link>
            </li>
            {p.chapters.map((c) => {
              const href = `/read/${stack.id}/${p.id}/${c.slug}`;
              const here = current?.part === p.id && current.slug === c.slug;
              return (
                <li key={c.slug} className={done.has(`${p.id}/${c.slug}`) ? "done" : undefined}>
                  <Link href={href} onClick={onNavigate} aria-current={here ? "page" : undefined} style={here ? { background: "var(--amber-soft)" } : undefined}>
                    <span className="n">{num(p.id, c.slug)}</span>
                    <span className="tt">{c.title}</span>
                    {c.track === "Deep" && <span className="badge deep">Deep</span>}
                  </Link>
                </li>
              );
            })}
          </ol>
        </details>
      ))}
    </nav>
  );
}
