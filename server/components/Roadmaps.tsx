"use client";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Ref, Roadmap, RoadmapData, Specialisation, Stage, Topic } from "@/lib/roadmaps";

const DEPTH = { know: "know it", use: "use it", master: "master it" } as const;
const SRC = { bz: "BrainZap", bk: "Your book", ex: "Free" } as const;
const KEY = "bz-roadmaps-v1";

type Done = Record<string, 1>;
type Drawer =
  | { kind: "topic"; id: string; topic: Topic; where: string; stage: Stage }
  | { kind: "stage"; stage: Stage; where: string }
  | { kind: "branch"; branch: Specialisation; where: string };

/** Stable id of a topic: roadmap.c.stage.topic or roadmap.b.branch.stage.topic. */
const tid = (r: Roadmap, ...parts: (string | number)[]) => [r.id, ...parts].join(".");
function topicIds(r: Roadmap) {
  const out: string[] = [];
  r.core.forEach((s, si) => s.topics.forEach((_, ti) => out.push(tid(r, "c", si, ti))));
  (r.specialisations ?? []).forEach((b, bi) => b.stages.forEach((s, si) => s.topics.forEach((_, ti) => out.push(tid(r, "b", bi, si, ti)))));
  return out;
}
const weeks = (r: Roadmap) => r.core.reduce((a, s) => a + (s.weeks ?? 0), 0);

export function Roadmaps({ data }: { data: RoadmapData }) {
  const { roadmaps, refs } = data;
  const byId = useMemo(() => Object.fromEntries(roadmaps.map((r) => [r.id, r])), [roadmaps]);
  const [cur, setCur] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [done, setDone] = useState<Done>({});
  const [drawer, setDrawer] = useState<Drawer | null>(null);
  const lastFocus = useRef<HTMLElement | null>(null);
  const closeBtn = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    try { setDone(JSON.parse(localStorage.getItem(KEY) || "{}")); } catch {}
    const h = location.hash.slice(1);
    if (byId[h]) setCur(h);
  }, [byId]);

  const toggle = (id: string, on: boolean) => setDone((d) => {
    const n = { ...d };
    if (on) n[id] = 1; else delete n[id];
    try { localStorage.setItem(KEY, JSON.stringify(n)); } catch {}
    return n;
  });

  const pct = useCallback((r: Roadmap) => {
    const ids = topicIds(r);
    return ids.length ? Math.round((100 * ids.filter((i) => done[i]).length) / ids.length) : 0;
  }, [done]);

  const go = (id: string | null, stage?: number) => {
    setCur(id);
    setDrawer(null);
    try { history.replaceState(null, "", "#" + (id ?? "all")); } catch {}
    requestAnimationFrame(() => {
      const el = stage ? document.getElementById(`${id}-s${stage}`) : null;
      if (el) el.scrollIntoView({ block: "center" }); else window.scrollTo(0, 0);
    });
  };

  const open = (d: Drawer) => { lastFocus.current = document.activeElement as HTMLElement; setDrawer(d); };
  const close = useCallback(() => { setDrawer(null); lastFocus.current?.focus?.(); }, []);
  useEffect(() => { if (drawer) closeBtn.current?.focus(); }, [drawer]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") close(); };
    document.addEventListener("keydown", k);
    return () => document.removeEventListener("keydown", k);
  }, [close]);

  const q = query.trim().toLowerCase();
  const hit = (t: Topic) => !q || `${t.name} ${(t.covers ?? []).join(" ")}`.toLowerCase().includes(q);
  const r = cur ? byId[cur] : null;

  const leaf = (id: string, t: Topic, where: string, stage: Stage) => (
    <button key={id} className={`rm-leaf ${t.depth}${done[id] ? " done" : ""}${hit(t) ? "" : " dim"}`} onClick={() => open({ kind: "topic", id, topic: t, where, stage })}>
      <span className="rm-dot" aria-hidden /><span className="rm-ln">{t.name}</span><span className="rm-dp">{DEPTH[t.depth]}</span>
    </button>
  );
  const count = (ids: string[]) => `${ids.filter((i) => done[i]).length}/${ids.length}`;

  return (
    <main className="rm">
      <div className="rm-top">
        <div>
          <div className="eyebrow">Career roadmaps</div>
          <h1>{r ? r.name : "Where do you want to go?"}</h1>
          <p className="rm-lead">{r ? r.blurb : "Nine roadmaps drawn as trees: a trunk of core stages, topics branching off each stage, and specialisations growing from the bottom. Every topic links to where you learn it: a BrainZap chapter, a chapter in your books, or a free resource. Stages shared between roadmaps are marked, so you study them once."}</p>
        </div>
        {r && (
          <div className="rm-meter">
            <b>{pct(r)}%</b>
            <p>{topicIds(r).filter((i) => done[i]).length} of {topicIds(r).length} topics · core about {Math.round(weeks(r) / 4.3)} months at 10 h a week</p>
            <span className="rm-bar"><i style={{ width: `${pct(r)}%` }} /></span>
          </div>
        )}
      </div>

      <nav className="rm-tabs" role="tablist" aria-label="Roadmaps">
        <button role="tab" aria-selected={!cur} className={`rm-tab${!cur ? " on" : ""}`} onClick={() => go(null)}>All roadmaps</button>
        {roadmaps.map((x) => (
          <button key={x.id} role="tab" aria-selected={cur === x.id} className={`rm-tab${cur === x.id ? " on" : ""}`} onClick={() => go(x.id)}>
            {x.name} <small>{pct(x)}%</small>
          </button>
        ))}
      </nav>

      {!r && (
        <div className="rm-cards">
          {roadmaps.map((x) => {
            const sh = new Set<string>();
            x.core.forEach((s) => (s.shared_with ?? []).forEach((w) => byId[w.roadmap] && sh.add(byId[w.roadmap].name)));
            return (
              <button key={x.id} className="rm-card" onClick={() => go(x.id)}>
                <span className="rm-cn">{x.name}</span>
                <span className="rm-cb">{x.blurb}</span>
                <span className="rm-cm">{x.core.length} core stages · {(x.specialisations ?? []).length} specialisations · {topicIds(x).length} topics · about {Math.round(weeks(x) / 4.3)} months core</span>
                <span className="rm-bar"><i style={{ width: `${pct(x)}%` }} /></span>
                {sh.size > 0 && <span className="rm-cs">Shares stages with {[...sh].join(", ")}</span>}
              </button>
            );
          })}
        </div>
      )}

      {r && (
        <>
          <div className="rm-tools">
            <input type="search" placeholder="Find a topic, e.g. Kafka or XSS" aria-label="Find a topic" value={query} onChange={(e) => setQuery(e.target.value)} />
            <div className="rm-key">
              <span><i className="rm-kd know" />know it</span>
              <span><i className="rm-kd use" />use it</span>
              <span><i className="rm-kd master" />master it</span>
              <span><i className="rm-kd shared" />stage shared with another roadmap</span>
            </div>
          </div>

          <div className="rm-trunk">
            {r.core.map((s, si) => {
              const half = Math.ceil(s.topics.length / 2);
              const where = `Stage ${si + 1}: ${s.title}`;
              const ids = s.topics.map((_, ti) => tid(r, "c", si, ti));
              return (
                <section key={si} id={`${r.id}-s${si + 1}`} className={`rm-stage${s.topics.some(hit) ? "" : " dim"}`}>
                  <div className="rm-side l">{s.topics.slice(0, half).map((t, ti) => leaf(ids[ti], t, where, s))}</div>
                  <button className={`rm-node${s.shared_with?.length ? " shared" : ""}`} onClick={() => open({ kind: "stage", stage: s, where: `${r.name} · stage ${si + 1}` })}>
                    <span className="rm-sn">{si + 1}</span>
                    <span className="rm-st">{s.title}</span>
                    <span className="rm-sm">{s.weeks ? `${s.weeks} wk · ` : ""}{count(ids)}</span>
                  </button>
                  <div className="rm-side r">{s.topics.slice(half).map((t, ti) => leaf(ids[ti + half], t, where, s))}</div>
                </section>
              );
            })}
          </div>

          {(r.specialisations ?? []).length > 0 && (
            <>
              <div className="rm-fork">
                <h2>Specialisations</h2>
                <p className="rm-lead">The trunk splits here. Each branch builds on the core stages it names and goes deeper.</p>
              </div>
              <div className="rm-branches">
                {(r.specialisations ?? []).map((b, bi) => (
                  <div key={bi} className="rm-branch">
                    <button className="rm-bhead" onClick={() => open({ kind: "branch", branch: b, where: `${r.name} · specialisation` })}>
                      <span className="rm-bt">{b.title}</span>
                      {b.builds_on && <span className="rm-bb">{b.builds_on}</span>}
                    </button>
                    {b.stages.map((s, si) => {
                      const ids = s.topics.map((_, ti) => tid(r, "b", bi, si, ti));
                      return (
                        <div key={si} className={`rm-bst${s.topics.some(hit) ? "" : " dim"}`}>
                          <button className="rm-bnode" onClick={() => open({ kind: "stage", stage: s, where: `${r.name} · ${b.title}` })}>
                            <span className="rm-sn">{si + 1}</span>{s.title}<span className="rm-sm">{count(ids)}</span>
                          </button>
                          <div className="rm-bleaves">{s.topics.map((t, ti) => leaf(ids[ti], t, `${b.title} · ${s.title}`, s))}</div>
                        </div>
                      );
                    })}
                  </div>
                ))}
              </div>
            </>
          )}
        </>
      )}

      <div className={`rm-scrim${drawer ? " open" : ""}`} onClick={close} aria-hidden />
      <aside className={`rm-drawer${drawer ? " open" : ""}`} aria-hidden={!drawer} inert={!drawer} aria-label="Details" role="dialog">
        <div className="rm-dtop"><button ref={closeBtn} onClick={close}>Close</button></div>
        <div className="rm-dbody">
          {drawer?.kind === "topic" && (
            <TopicDetail d={drawer} refs={refs} byId={byId} go={go} done={!!done[drawer.id]} onDone={(on) => toggle(drawer.id, on)} />
          )}
          {drawer?.kind === "stage" && <StageDetail s={drawer.stage} where={drawer.where} byId={byId} go={go} />}
          {drawer?.kind === "branch" && <BranchDetail b={drawer.branch} where={drawer.where} />}
        </div>
      </aside>
    </main>
  );
}

type Go = (id: string | null, stage?: number) => void;

function Shared({ s, byId, go }: { s: Stage; byId: Record<string, Roadmap>; go: Go }) {
  return <>{(s.shared_with ?? []).filter((w) => byId[w.roadmap]).map((w) => (
    <button key={w.roadmap + w.stage} className="rm-chip shared" onClick={() => go(w.roadmap, w.stage)}>Also in {byId[w.roadmap].name}, stage {w.stage}</button>
  ))}</>;
}

function RefLink({ r }: { r: Ref }) {
  if (!r.u) return <>{r.t}{r.soon && <span className="muted"> (coming soon)</span>}</>;
  if (r.u.startsWith("/")) return <Link href={r.u}>{r.t}</Link>;
  return <a href={r.u} target="_blank" rel="noopener noreferrer">{r.t}</a>;
}

function TopicDetail({ d, refs, byId, go, done, onDone }: { d: Extract<Drawer, { kind: "topic" }>; refs: Record<string, Ref>; byId: Record<string, Roadmap>; go: Go; done: boolean; onDone: (on: boolean) => void }) {
  const order = { bz: 0, bk: 1, ex: 2 };
  const links = (d.topic.learn ?? []).map((c) => refs[c]).filter(Boolean).sort((a, b) => order[a.k] - order[b.k]);
  return (
    <>
      <p className="rm-where">{d.where}</p>
      <h2>{d.topic.name}</h2>
      <div className="rm-facts"><span className={`rm-chip ${d.topic.depth}`}>{DEPTH[d.topic.depth]}</span><Shared s={d.stage} byId={byId} go={go} /></div>
      {!!d.topic.covers?.length && <><h3>What it covers</h3><ul className="rm-subs">{d.topic.covers.map((c, i) => <li key={i}>{c}</li>)}</ul></>}
      <h3>Where to learn it</h3>
      {links.length
        ? <ul className="rm-links">{links.map((l, i) => <li key={i}><span className={`rm-src ${l.k}`}>{SRC[l.k]}</span><RefLink r={l} /></li>)}</ul>
        : <p className="muted">No chapter yet. Ask the study companion.</p>}
      {!!d.stage.levels?.length && <><h3>Practise it</h3><ul className="rm-subs">{d.stage.levels.map((x, i) => <li key={i}>{x}</li>)}</ul></>}
      <label className="rm-donebox"><input type="checkbox" checked={done} onChange={(e) => onDone(e.target.checked)} /> I know this</label>
    </>
  );
}

function StageDetail({ s, where, byId, go }: { s: Stage; where: string; byId: Record<string, Roadmap>; go: Go }) {
  return (
    <>
      <p className="rm-where">{where}</p>
      <h2>{s.title}</h2>
      <div className="rm-facts">
        {s.weeks && <span className="rm-chip">About {s.weeks} weeks at 10 h a week</span>}
        {(s.certs ?? []).map((c) => <span key={c} className="rm-chip">{c}</span>)}
        <Shared s={s} byId={byId} go={go} />
      </div>
      {s.note && <p>{s.note}</p>}
      <h3>Topics</h3>
      <ul className="rm-subs">{s.topics.map((t) => <li key={t.name}>{t.name} <span className="muted">({DEPTH[t.depth]})</span></li>)}</ul>
      {s.project && <><h3>Project</h3><p>{s.project}</p></>}
      {!!s.levels?.length && <><h3>Levels to play</h3><ul className="rm-subs">{s.levels.map((x, i) => <li key={i}>{x}</li>)}</ul></>}
      {s.milestone && <><h3>Ready to move on when</h3><p>{s.milestone}</p></>}
    </>
  );
}

function BranchDetail({ b, where }: { b: Specialisation; where: string }) {
  return (
    <>
      <p className="rm-where">{where}</p>
      <h2>{b.title}</h2>
      <div className="rm-facts">{(b.certs ?? []).map((c) => <span key={c} className="rm-chip">{c}</span>)}</div>
      {b.builds_on && <><h3>Builds on</h3><p>{b.builds_on}</p></>}
      {b.roles && <><h3>Roles it leads to</h3><p>{b.roles}</p></>}
      <h3>Stages</h3>
      <ol className="rm-subs">{b.stages.map((s) => <li key={s.title}>{s.title}</li>)}</ol>
      {b.capstone && <><h3>Capstone</h3><p>{b.capstone}</p></>}
    </>
  );
}
