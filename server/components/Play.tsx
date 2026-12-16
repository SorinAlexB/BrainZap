"use client";
// The Play tab: a chapter's level. Code levels run in a sandboxed Web Worker (/play/worker),
// config levels are checked against rules, and Build the System levels run the simulator.
// Everything runs in the browser; progress is kept in localStorage.
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { buildHarness, CODE_TIME_LIMIT_MS } from "@/lib/levels/code-harness.ts";
import { checkConfig } from "@/lib/levels/config-check.ts";
import { CATALOGUE, designCost, simulate, type Phase, type SimResult } from "@/lib/levels/system.ts";
import type { CodeRunResult, ComponentType, Design, DesignNode, Level, SystemLevel, TestResult } from "@/lib/levels/types.ts";

type Props = { level: Level; levelKey: string; brief: ReactNode; onAskTutor: (q: string) => void };

const store = {
  get<T>(k: string, fallback: T): T {
    try { const v = localStorage.getItem(k); return v ? (JSON.parse(v) as T) : fallback; } catch { return fallback; }
  },
  set(k: string, v: unknown) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* storage full or blocked */ } },
};

export function recordStars(levelKey: string, stars: number) {
  const best = store.get<Record<string, number>>("bz-stars", {});
  if ((best[levelKey] ?? 0) < stars) { best[levelKey] = stars; store.set("bz-stars", best); }
}

export function Play({ level, levelKey, brief, onAskTutor }: Props) {
  const kind = level.kind === "code" ? "Coding challenge" : level.kind === "config" ? "Config challenge" : "Build the System";
  return (
    <div className="play">
      <p className="eyebrow ui">{kind}</p>
      <h2 className="play-title">{level.title}</h2>
      <div className="play-brief">{brief}</div>
      {level.kind === "system"
        ? <SystemPlay level={level} levelKey={levelKey} onAskTutor={onAskTutor} />
        : <TextPlay level={level} levelKey={levelKey} onAskTutor={onAskTutor} />}
    </div>
  );
}

/* ---------- Code and config levels ---------- */

function runInWorker(source: string): Promise<CodeRunResult> {
  return new Promise((done) => {
    let w: Worker;
    try { w = new Worker("/play/worker"); } catch (e) { done({ ok: false, results: [], logs: [], error: `Could not start the sandbox: ${String(e)}` }); return; }
    const timer = setTimeout(() => { w.terminate(); done({ ok: false, results: [], logs: [], error: `Stopped after ${CODE_TIME_LIMIT_MS / 1000} seconds. Look for an infinite loop or a promise that never resolves.` }); }, CODE_TIME_LIMIT_MS);
    w.onmessage = (e) => { clearTimeout(timer); w.terminate(); done(e.data as CodeRunResult); };
    w.onerror = (e) => { clearTimeout(timer); w.terminate(); done({ ok: false, results: [], logs: [], error: e.message || "The sandbox failed to start." }); };
    w.postMessage({ source });
  });
}

function Editor({ value, onChange, label }: { value: string; onChange: (v: string) => void; label: string }) {
  const ref = useRef<HTMLTextAreaElement>(null);
  return (
    <textarea
      ref={ref}
      className="play-editor"
      aria-label={label}
      spellCheck={false}
      value={value}
      rows={Math.min(32, Math.max(12, value.split("\n").length + 2))}
      onChange={(e) => onChange(e.target.value)}
      onKeyDown={(e) => {
        if (e.key !== "Tab" || e.shiftKey) return;
        e.preventDefault();
        const t = e.currentTarget;
        const { selectionStart: s, selectionEnd: end } = t;
        const next = `${value.slice(0, s)}  ${value.slice(end)}`;
        onChange(next);
        requestAnimationFrame(() => { t.selectionStart = t.selectionEnd = s + 2; });
      }}
    />
  );
}

function TextPlay({ level, levelKey, onAskTutor }: { level: Exclude<Level, SystemLevel>; levelKey: string; onAskTutor: (q: string) => void }) {
  const key = `bz-level:${levelKey}`;
  const [text, setText] = useState(level.starter);
  const [results, setResults] = useState<TestResult[] | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [hints, setHints] = useState(0);
  const [showSolution, setShowSolution] = useState(false);

  useEffect(() => { setText(store.get(key, level.starter)); }, [key, level.starter]);
  const update = (v: string) => { setText(v); store.set(key, v); };

  async function run() {
    setRunning(true); setError(null); setLogs([]);
    if (level.kind === "code") {
      const r = await runInWorker(buildHarness(text, level.tests));
      setResults(r.results); setLogs(r.logs ?? []); setError(r.error ?? null);
      if (r.ok) recordStars(levelKey, 3);
    } else {
      const r = checkConfig(text, level.checks);
      setResults(r);
      if (r.every((x) => x.ok)) recordStars(levelKey, 3);
    }
    setRunning(false);
  }

  const passed = results?.filter((r) => r.ok).length ?? 0;
  const allOk = !!results && results.length > 0 && passed === results.length && !error;
  const failing = results?.filter((r) => !r.ok) ?? [];

  return (
    <div className="play-text">
      <div className="play-bar ui">
        <span className="muted">{level.kind === "code" ? "JavaScript" : level.language}</span>
        <span style={{ flex: 1 }} />
        <button className="btn ghost" onClick={() => { update(level.starter); setResults(null); setError(null); }}>Reset</button>
        <button className="btn primary" onClick={run} disabled={running}>{running ? "Running…" : level.kind === "code" ? "Run tests" : "Check"}</button>
      </div>
      <Editor value={text} onChange={update} label={level.kind === "code" ? "Your code" : "Your config"} />

      {(results || error) && (
        <div className={`play-results ${allOk ? "ok" : ""}`} role="status">
          <p className="ui"><b>{allOk ? "Level complete." : `${passed} of ${results?.length ?? 0} passing.`}</b></p>
          {error && <p className="play-error">{error}</p>}
          <ul>
            {results?.map((r, i) => (
              <li key={i} className={r.ok ? "pass" : "fail"}>
                <span aria-hidden>{r.ok ? "✓" : "✗"}</span> {r.name}{r.error && <span className="muted"> · {r.error}</span>}
              </li>
            ))}
          </ul>
          {logs.length > 0 && <pre className="play-logs">{logs.join("\n")}</pre>}
          {!allOk && failing.length > 0 && (
            <button className="btn ghost" onClick={() => onAskTutor(`I'm on the level "${level.title}". This check fails: "${failing[0].name}" (${failing[0].error ?? ""}). Give me a hint, not the answer. My attempt:\n\n${text}`)}>
              Ask the tutor for a hint
            </button>
          )}
        </div>
      )}

      <Extras hints={level.hints ?? []} shown={hints} onMore={() => setHints((h) => h + 1)}
        solution={showSolution ? <pre className="play-solution"><code>{level.solution}</code></pre> : null}
        onSolution={() => setShowSolution((s) => !s)} solutionShown={showSolution} />
    </div>
  );
}

function Extras({ hints, shown, onMore, solution, onSolution, solutionShown }: { hints: string[]; shown: number; onMore: () => void; solution: ReactNode; onSolution: () => void; solutionShown: boolean }) {
  return (
    <div className="play-extras">
      {hints.slice(0, shown).map((h, i) => <p key={i} className="play-hint"><b className="ui">Hint {i + 1}.</b> {h}</p>)}
      <div className="play-bar ui">
        {shown < hints.length && <button className="btn ghost" onClick={onMore}>{shown ? "Another hint" : "Show a hint"}</button>}
        <span style={{ flex: 1 }} />
        <button className="btn ghost" onClick={onSolution}>{solutionShown ? "Hide the reference solution" : "Show the reference solution"}</button>
      </div>
      {solution}
    </div>
  );
}

/* ---------- Build the System ---------- */

const SETTINGS: Partial<Record<ComponentType, (keyof DesignNode)[]>> = {
  cdn: ["hit_rate"],
  lb: ["instances", "zones"],
  app: ["instances", "size", "zones"],
  cache: ["instances", "zones", "hit_rate"],
  db: ["replicas", "multi_zone"],
  worker: ["instances", "size", "zones"],
};

function SystemPlay({ level, levelKey, onAskTutor }: { level: SystemLevel; levelKey: string; onAskTutor: (q: string) => void }) {
  const key = `bz-level:${levelKey}`;
  const [design, setDesign] = useState<Design>(level.starter);
  const [result, setResult] = useState<SimResult | null>(null);
  const [phaseIdx, setPhaseIdx] = useState(0);
  const [hints, setHints] = useState(0);
  const [showSolution, setShowSolution] = useState(false);
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");

  useEffect(() => { setDesign(store.get(key, level.starter)); }, [key, level.starter]);
  const update = (d: Design) => { setDesign(d); store.set(key, d); setResult(null); };
  const cost = useMemo(() => designCost(design), [design]);

  const addNode = (type: ComponentType) => {
    let n = 1;
    while (design.nodes.some((x) => x.id === `${type}${n === 1 ? "" : n}`)) n++;
    const id = `${type}${n === 1 ? "" : n}`;
    const node: DesignNode = { id, type, ...(SETTINGS[type]?.includes("instances") ? { instances: 2 } : {}), ...(SETTINGS[type]?.includes("zones") ? { zones: 1 } : {}), ...(type === "cache" ? { hit_rate: 0.8 } : {}), ...(type === "cdn" ? { hit_rate: 0.9 } : {}) };
    update({ ...design, nodes: [...design.nodes, node] });
  };
  const setNode = (id: string, patch: Partial<DesignNode>) => update({ ...design, nodes: design.nodes.map((n) => (n.id === id ? { ...n, ...patch } : n)) });
  const removeNode = (id: string) => update({ nodes: design.nodes.filter((n) => n.id !== id), edges: design.edges.filter(([a, b]) => a !== id && b !== id) });
  const addEdge = () => {
    if (!from || !to || from === to || design.edges.some(([a, b]) => a === from && b === to)) return;
    update({ ...design, edges: [...design.edges, [from, to]] });
  };

  function run() {
    const r = simulate(level, design);
    setResult(r); setPhaseIdx(0);
    if (r.stars) recordStars(levelKey, r.stars);
  }

  const phase: Phase | undefined = result?.phases[phaseIdx];
  return (
    <div className="sys">
      <div className="sys-targets ui">
        <span><b>{level.traffic.rps.toLocaleString()}</b> req/s</span>
        <span>p99 ≤ <b>{level.targets.p99_ms} ms</b></span>
        <span>availability ≥ <b>{(level.targets.availability * 100).toFixed(2)}%</b></span>
        <span>budget <b>${level.targets.budget_usd_month.toLocaleString()}</b>/month</span>
        <span className={cost > level.targets.budget_usd_month ? "over" : ""}>your design <b>${Math.round(cost).toLocaleString()}</b>/month</span>
      </div>

      <Diagram design={design} phase={phase} />

      <div className="play-bar ui">
        <span className="muted">Add:</span>
        {level.palette.map((t) => <button key={t} className="btn" onClick={() => addNode(t)}>{CATALOGUE[t].label}</button>)}
        <span style={{ flex: 1 }} />
        <button className="btn ghost" onClick={() => update(level.starter)}>Reset</button>
        <button className="btn primary" onClick={run}>Run</button>
      </div>

      <div className="sys-nodes">
        {design.nodes.filter((n) => n.type !== "client").map((n) => (
          <div className="sys-node" key={n.id}>
            <div className="sys-node-head ui"><b>{n.id}</b> <span className="muted">{CATALOGUE[n.type].label}</span><span style={{ flex: 1 }} /><span className="muted">${Math.round(CATALOGUE[n.type].cost(n))}</span><button className="btn ghost" aria-label={`Remove ${n.id}`} onClick={() => removeNode(n.id)}>×</button></div>
            {(SETTINGS[n.type] ?? []).map((s) => <Setting key={s} node={n} name={s} onChange={(v) => setNode(n.id, { [s]: v })} />)}
          </div>
        ))}
      </div>

      <div className="sys-edges ui">
        <span className="muted">Connections:</span>
        {design.edges.map(([a, b]) => (
          <span key={`${a}-${b}`} className="sys-edge">{a} → {b} <button className="btn ghost" aria-label={`Remove ${a} to ${b}`} onClick={() => update({ ...design, edges: design.edges.filter(([x, y]) => !(x === a && y === b)) })}>×</button></span>
        ))}
        <select value={from} onChange={(e) => setFrom(e.target.value)} aria-label="From"><option value="">from…</option>{design.nodes.map((n) => <option key={n.id}>{n.id}</option>)}</select>
        <select value={to} onChange={(e) => setTo(e.target.value)} aria-label="To"><option value="">to…</option>{design.nodes.filter((n) => n.type !== "client").map((n) => <option key={n.id}>{n.id}</option>)}</select>
        <button className="btn" onClick={addEdge}>Connect</button>
      </div>

      {result && (
        <div className={`play-results ${result.stars === 3 ? "ok" : ""}`} role="status">
          {result.errors.length ? <p className="play-error">{result.errors.join(" · ")}</p> : <>
            <p className="stars" aria-label={`${result.stars} of 3 stars`}>
              {result.starsDetail.map((s, i) => <span key={i} className={s ? "on" : ""} title={["Meets the targets under normal traffic", "Survives every event", "Within budget"][i]}>★</span>)}
            </p>
            <p className="ui muted">★ normal traffic · ★ survives every event · ★ within budget</p>
            <div className="sys-phases ui">
              {result.phases.map((p, i) => (
                <button key={p.name} className={`sys-phase ${i === phaseIdx ? "sel" : ""} ${p.ok ? "pass" : "fail"}`} onClick={() => setPhaseIdx(i)}>
                  {p.ok ? "✓" : "✗"} {p.name}<br /><span className="muted">p99 {Math.round(p.p99)} ms · {(p.availability * 100).toFixed(2)}%</span>
                </button>
              ))}
            </div>
            <ul className="sys-debrief">{result.debrief.map((d, i) => <li key={i}>{d}</li>)}</ul>
            <button className="btn ghost" onClick={() => onAskTutor(`Review my Build the System design for "${level.title}" like a senior engineer. Targets: ${JSON.stringify(level.targets)}, traffic ${JSON.stringify(level.traffic)}. Result: ${result.stars} stars. Debrief: ${result.debrief.join(" ")} Design: ${JSON.stringify(design)}`)}>
              Ask the tutor to review my design
            </button>
          </>}
        </div>
      )}

      <Extras hints={level.hints ?? []} shown={hints} onMore={() => setHints((h) => h + 1)}
        solution={showSolution ? <div className="play-solution"><Diagram design={level.solution} /><p className="ui muted">Reference design, ${Math.round(designCost(level.solution)).toLocaleString()}/month. <button className="btn ghost" onClick={() => update(level.solution)}>Load it into the editor</button></p></div> : null}
        onSolution={() => setShowSolution((s) => !s)} solutionShown={showSolution} />
    </div>
  );
}

function Setting({ node, name, onChange }: { node: DesignNode; name: keyof DesignNode; onChange: (v: unknown) => void }) {
  const v = node[name];
  if (name === "size") return (
    <label className="sys-setting ui">size <select value={(v as string) ?? "medium"} onChange={(e) => onChange(e.target.value)}><option>small</option><option>medium</option><option>large</option></select></label>
  );
  if (name === "multi_zone") return (
    <label className="sys-setting ui"><input type="checkbox" checked={!!v} onChange={(e) => onChange(e.target.checked)} /> multi-zone standby</label>
  );
  if (name === "hit_rate") return (
    <label className="sys-setting ui">hit rate {Math.round(((v as number) ?? 0.8) * 100)}% <input type="range" min={0} max={0.99} step={0.01} value={(v as number) ?? 0.8} onChange={(e) => onChange(Number(e.target.value))} /></label>
  );
  const [min, max] = name === "zones" ? [1, 3] : name === "replicas" ? [0, 5] : [1, 50];
  return (
    <label className="sys-setting ui">{name} <input type="number" min={min} max={max} value={(v as number) ?? (name === "replicas" ? 0 : 1)} onChange={(e) => onChange(Math.max(min, Math.min(max, Number(e.target.value) || min)))} /></label>
  );
}

/** Layered drawing of the design: columns by distance from Users, colours by load in the selected phase. */
function Diagram({ design, phase }: { design: Design; phase?: Phase }) {
  const depth = new Map<string, number>();
  const client = design.nodes.find((n) => n.type === "client");
  if (client) {
    depth.set(client.id, 0);
    for (let changed = true, guard = 0; changed && guard < 50; guard++) {
      changed = false;
      for (const [a, b] of design.edges) {
        const d = depth.get(a);
        if (d !== undefined && (depth.get(b) ?? -1) < d + 1 && d + 1 < 12) { depth.set(b, d + 1); changed = true; }
      }
    }
  }
  const cols = new Map<number, string[]>();
  for (const n of design.nodes) { const d = depth.get(n.id) ?? 0; cols.set(d, [...(cols.get(d) ?? []), n.id]); }
  const W = 150, H = 64, GX = 60, GY = 22;
  const pos = new Map<string, { x: number; y: number }>();
  let maxRows = 1;
  for (const [d, ids] of cols) { maxRows = Math.max(maxRows, ids.length); ids.forEach((id, i) => pos.set(id, { x: 16 + d * (W + GX), y: 16 + i * (H + GY) })); }
  const width = 32 + (Math.max(...cols.keys(), 0) + 1) * (W + GX) - GX;
  const height = 32 + maxRows * (H + GY) - GY;
  const load = new Map(phase?.nodes.map((n) => [n.id, n]) ?? []);
  const tone = (u?: number) => (u === undefined ? "idle" : u >= 1 ? "hot" : u >= 0.7 ? "warm" : "cool");

  return (
    <svg className="sys-diagram" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="System design diagram">
      {design.edges.map(([a, b]) => {
        const p = pos.get(a), q = pos.get(b);
        if (!p || !q) return null;
        const d = `M ${p.x + W} ${p.y + H / 2} C ${p.x + W + GX / 2} ${p.y + H / 2}, ${q.x - GX / 2} ${q.y + H / 2}, ${q.x} ${q.y + H / 2}`;
        const flowing = phase && (load.get(b)?.load ?? 0) > 0;
        return (
          <g key={`${a}-${b}`}>
            <path d={d} className="sys-link" markerEnd="url(#arrow)" />
            {flowing && [0, 0.5].map((o) => (
              <circle key={o} r={3} className="sys-dot"><animateMotion dur="1.6s" begin={`${o * 1.6}s`} repeatCount="indefinite" path={d} /></circle>
            ))}
          </g>
        );
      })}
      <defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" className="sys-arrow" /></marker></defs>
      {design.nodes.map((n) => {
        const p = pos.get(n.id)!;
        const l = load.get(n.id);
        const count = CATALOGUE[n.type].instances(n);
        return (
          <g key={n.id} transform={`translate(${p.x} ${p.y})`} className={`sys-box ${tone(l?.utilisation)}`}>
            <rect width={W} height={H} rx={10} />
            <text x={12} y={22} className="sys-box-title">{n.id}</text>
            <text x={12} y={40} className="sys-box-sub">{CATALOGUE[n.type].label}{count > 1 ? ` ×${count}` : ""}{n.zones && n.zones > 1 ? ` · ${n.zones} zones` : ""}{n.multi_zone ? " · multi-zone" : ""}</text>
            {l && <text x={12} y={56} className="sys-box-sub">{l.load.toLocaleString()} req/s · {Number.isFinite(l.utilisation) ? Math.round(l.utilisation * 100) : "∞"}%</text>}
          </g>
        );
      })}
    </svg>
  );
}
