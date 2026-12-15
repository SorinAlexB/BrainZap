// Build the System simulator. Simple, honest maths so results are explainable:
// - Each request class (read, write, static) flows from the client along the design's edges.
//   A node either serves a class itself or hands it to the child best suited to it.
// - Utilisation u = load / capacity of the instances still alive. Latency of a node is
//   base / (1 - u) (a single-queue approximation), and when u >= 1 the node serves only
//   capacity / load of what arrives and drops the rest.
// - p99 is estimated as 3 times the slowest class's mean path latency (a fixed tail factor).
// - Each event (spike, zone outage, cache flush, slow dependency) is simulated as its own phase.
// Stars: 1) normal traffic meets the p99 target and availability, 2) every event phase keeps
// availability and stays within twice the p99 target, 3) monthly cost is within budget.
import type { ComponentType, Design, DesignNode, SystemEvent, SystemLevel } from "./types.ts";

type Cls = "read" | "write" | "static";
const CLASSES: Cls[] = ["read", "write", "static"];

type Spec = {
  label: string;
  /** Classes the component can serve as an endpoint. */
  serves: Cls[];
  capacity: (n: DesignNode) => number; // requests per second per instance
  latency: number; // ms at low load
  cost: (n: DesignNode) => number; // USD per month for the whole node
  instances: (n: DesignNode) => number;
  hint: string;
};

const SIZE = { small: 0.5, medium: 1, large: 2 } as const;
const sizeOf = (n: DesignNode) => SIZE[n.size ?? "medium"];

export const CATALOGUE: Record<ComponentType, Spec> = {
  client: { label: "Users", serves: [], capacity: () => Infinity, latency: 0, cost: () => 0, instances: () => 1, hint: "" },
  cdn: { label: "CDN", serves: ["static"], capacity: () => 1e6, latency: 8, cost: () => 150, instances: () => 1, hint: "A CDN serves cached static content close to users; set its hit rate." },
  lb: { label: "Load balancer", serves: [], capacity: () => 40000, latency: 1, cost: (n) => 25 * (n.instances ?? 1), instances: (n) => n.instances ?? 1, hint: "Spread a load balancer over at least two zones." },
  app: { label: "App servers", serves: ["read", "write", "static"], capacity: (n) => 500 * sizeOf(n), latency: 20, cost: (n) => 140 * sizeOf(n) * (n.instances ?? 1), instances: (n) => n.instances ?? 1, hint: "Add app instances or use a larger size, and spread them across zones." },
  cache: { label: "Cache", serves: ["read"], capacity: () => 50000, latency: 1, cost: (n) => 110 * (n.instances ?? 1), instances: (n) => n.instances ?? 1, hint: "A cache in front of the database absorbs reads; its hit rate decides how much." },
  db: { label: "Database", serves: ["read", "write"], capacity: () => 2500, latency: 6, cost: (n) => (n.multi_zone ? 2 : 1) * 450 + 320 * (n.replicas ?? 0), instances: (n) => 1 + (n.replicas ?? 0), hint: "Read replicas add read capacity; a multi-zone standby survives a zone outage." },
  queue: { label: "Queue", serves: ["write"], capacity: () => 20000, latency: 3, cost: () => 60, instances: () => 1, hint: "A queue accepts writes quickly and lets workers process them at their own pace." },
  worker: { label: "Workers", serves: ["write"], capacity: (n) => 300 * sizeOf(n), latency: 30, cost: (n) => 120 * sizeOf(n) * (n.instances ?? 1), instances: (n) => n.instances ?? 1, hint: "Add workers until they keep up with the queue." },
  storage: { label: "Object storage", serves: ["static"], capacity: () => 1e6, latency: 25, cost: () => 30, instances: () => 1, hint: "Serve files from object storage, ideally behind a CDN." },
  external: { label: "Third-party API", serves: ["write"], capacity: (n) => n.capacity ?? 300, latency: 120, cost: () => 0, instances: () => 1, hint: "A slow or limited third party needs timeouts, a queue, or a circuit breaker." },
};

/** Which child takes a class, in order of preference. */
const PREFER: Record<Cls, ComponentType[]> = {
  read: ["cdn", "lb", "app", "cache", "db"],
  write: ["cdn", "lb", "app", "queue", "worker", "db", "external"],
  static: ["cdn", "lb", "storage", "app"],
};
// Data stores consume a class here; passthrough nodes (lb, cdn on a miss) always forward.
const FORWARDS: Partial<Record<ComponentType, Cls[]>> = { client: CLASSES, lb: CLASSES, cdn: ["read", "write", "static"], cache: ["read"] };

export type NodeLoad = { id: string; type: ComponentType; load: number; capacity: number; utilisation: number; latency: number; served: number };
export type Phase = { name: string; ok: boolean; p99: number; availability: number; nodes: NodeLoad[]; backlog: number; notes: string[] };
export type SimResult = { stars: number; starsDetail: [boolean, boolean, boolean]; cost: number; phases: Phase[]; debrief: string[]; errors: string[] };

export function validateDesign(d: Design): string[] {
  const errs: string[] = [];
  const ids = new Set<string>();
  for (const n of d.nodes) {
    if (!CATALOGUE[n.type]) errs.push(`unknown component type ${n.type}`);
    if (ids.has(n.id)) errs.push(`duplicate id ${n.id}`);
    ids.add(n.id);
  }
  if (d.nodes.filter((n) => n.type === "client").length !== 1) errs.push("the design needs exactly one Users node");
  for (const [a, b] of d.edges) if (!ids.has(a) || !ids.has(b)) errs.push(`edge ${a} → ${b} points at a missing node`);
  return errs;
}

function aliveFraction(n: DesignNode, ev?: SystemEvent): number {
  if (ev?.type !== "zone_outage") return 1;
  const total = CATALOGUE[n.type].instances(n);
  if (n.type === "client" || n.type === "external" || n.type === "cdn" || n.type === "storage" || n.type === "queue") return 1; // managed, regional services
  if (n.type === "db") return n.multi_zone ? 1 : ev.zone === "a" ? 0 : 1; // single-zone primaries live in zone a
  const zones = Math.max(1, Math.min(3, n.zones ?? 1));
  const zoneIndex = { a: 0, b: 1, c: 2 }[ev.zone];
  if (zoneIndex >= zones) return 1;
  // instances are spread round-robin over zones a, b, c
  let lost = 0;
  for (let i = 0; i < total; i++) if (i % zones === zoneIndex) lost++;
  return (total - lost) / total;
}

function phase(level: SystemLevel, d: Design, name: string, ev?: SystemEvent): Phase {
  const byId = new Map(d.nodes.map((n) => [n.id, n]));
  const children = new Map<string, DesignNode[]>();
  for (const [a, b] of d.edges) children.set(a, [...(children.get(a) ?? []), byId.get(b)!]);
  const factor = ev?.type === "spike" ? ev.factor : 1;
  const t = level.traffic;
  const total = t.read + t.write + (t.static ?? 0);
  const rate: Record<Cls, number> = { read: (level.traffic.rps * factor * t.read) / total, write: (level.traffic.rps * factor * t.write) / total, static: (level.traffic.rps * factor * (t.static ?? 0)) / total };

  const load = new Map<string, number>();
  const routes: { cls: Cls; path: string[]; share: number }[] = [];
  const notes: string[] = [];

  // Walk each class through the graph, splitting by hit rates, and record the paths.
  const walk = (node: DesignNode, cls: Cls, r: number, path: string[], share: number) => {
    if (r <= 0 || path.includes(node.id) || path.length > 20) return;
    const p = [...path, node.id];
    if (node.type !== "client") load.set(node.id, (load.get(node.id) ?? 0) + r);
    let hit = 0;
    if (node.type === "cdn" && cls === "static") hit = node.hit_rate ?? 0.9;
    if (node.type === "cache" && cls === "read") hit = ev?.type === "cache_flush" ? 0 : (node.hit_rate ?? 0.8);
    if (hit > 0) routes.push({ cls, path: p, share: share * hit });
    const rest = r * (1 - hit);
    const restShare = share * (1 - hit);
    if (rest <= 0) return;
    const kids = children.get(node.id) ?? [];
    const forwards = FORWARDS[node.type]?.includes(cls) ?? false;
    let next: DesignNode[] = [];
    for (const type of PREFER[cls]) {
      const c = kids.filter((k) => k.type === type && (CATALOGUE[type].serves.includes(cls) || FORWARDS[type]?.includes(cls)));
      if (c.length) { next = c; break; }
    }
    // A queue hands writes to its workers asynchronously; the user's path ends at the queue.
    if (node.type === "queue") {
      routes.push({ cls, path: p, share: restShare });
      const workers = kids.filter((k) => k.type === "worker");
      if (!workers.length) notes.push(`${node.id} has no workers, so messages are never processed`);
      for (const w of workers) asyncWalk(w, cls, rest / workers.length, p);
      return;
    }
    if (next.length && (forwards || node.type === "app" || node.type === "worker")) {
      for (const k of next) walk(k, cls, rest / next.length, p, restShare / next.length);
    } else if (CATALOGUE[node.type].serves.includes(cls)) {
      routes.push({ cls, path: p, share: restShare });
    } else {
      notes.push(`${cls} requests reach ${node.id} but nothing behind it can serve them`);
      routes.push({ cls, path: [...p, "__dropped"], share: restShare });
    }
  };
  const asyncLoad = new Map<string, number>();
  const asyncWalk = (node: DesignNode, cls: Cls, r: number, path: string[]) => {
    if (path.includes(node.id)) return;
    asyncLoad.set(node.id, (asyncLoad.get(node.id) ?? 0) + r);
    load.set(node.id, (load.get(node.id) ?? 0) + r);
    const kids = (children.get(node.id) ?? []).filter((k) => CATALOGUE[k.type].serves.includes(cls));
    for (const k of kids) asyncWalk(k, cls, r / kids.length, [...path, node.id]);
  };

  const client = d.nodes.find((n) => n.type === "client")!;
  for (const cls of CLASSES) if (rate[cls] > 0) walk(client, cls, rate[cls], [], rate[cls] / (level.traffic.rps * factor));

  // Utilisation and latency per node.
  const nodes: NodeLoad[] = [];
  const stat = new Map<string, NodeLoad>();
  for (const n of d.nodes) {
    if (n.type === "client") continue;
    const spec = CATALOGUE[n.type];
    let cap = spec.capacity(n) * spec.instances(n) * aliveFraction(n, ev);
    // Database writes go only to the primary: replicas add read capacity, not write capacity.
    const l = load.get(n.id) ?? 0;
    const u = cap > 0 ? l / cap : l > 0 ? Infinity : 0;
    let lat = spec.latency * (n.type === "external" && n.latency_ms ? n.latency_ms / spec.latency : 1);
    if (ev?.type === "slow_dependency" && ev.node === n.id) lat *= ev.factor;
    const latency = u >= 1 ? lat * 20 : lat / (1 - Math.min(u, 0.95));
    const served = l === 0 ? 1 : Math.min(1, cap / l);
    const s = { id: n.id, type: n.type, load: Math.round(l), capacity: Math.round(cap), utilisation: u, latency, served };
    if (n.type === "db" && cap > 0) {
      const writes = routes.filter((r) => r.cls === "write" && r.path.includes(n.id)).reduce((a, r) => a + r.share, 0) * level.traffic.rps * factor + (asyncLoad.get(n.id) ?? 0);
      const writeCap = spec.capacity(n) * aliveFraction(n, ev);
      if (writes > writeCap) { s.served = Math.min(s.served, writeCap / writes); s.utilisation = Math.max(s.utilisation, writes / writeCap); notes.push(`${n.id} primary receives ${Math.round(writes)} writes/s but handles ${writeCap}`); }
    }
    stat.set(n.id, s);
    nodes.push(s);
  }

  // Availability and latency per route.
  let availability = 0;
  let worst = 0;
  for (const r of routes) {
    let served = 1;
    let latency = 0;
    for (const id of r.path) {
      if (id === "__dropped") { served = 0; continue; }
      const s = stat.get(id);
      if (!s) continue;
      served *= s.served;
      latency += s.latency;
    }
    availability += r.share * served;
    if (r.share > 0.001) worst = Math.max(worst, latency);
  }
  // Async backlog: work arriving at workers faster than they finish.
  let backlog = 0;
  for (const [id, l] of asyncLoad) {
    const s = stat.get(id)!;
    if (s.served < 1) backlog += l * (1 - s.served);
  }
  if (backlog > 0) notes.push(`workers fall behind by about ${Math.round(backlog)} jobs per second, so the queue grows without limit`);
  const p99 = worst * 3;
  const okAvail = availability >= level.targets.availability - 1e-9;
  const limit = ev ? level.targets.p99_ms * 2 : level.targets.p99_ms;
  return { name, ok: okAvail && p99 <= limit && backlog === 0, p99, availability, nodes, backlog, notes };
}

export function designCost(d: Design): number {
  return d.nodes.reduce((a, n) => a + (CATALOGUE[n.type]?.cost(n) ?? 0), 0);
}

const eventName = (e: SystemEvent) => e.label ?? (e.type === "spike" ? `Traffic spike x${e.factor}` : e.type === "zone_outage" ? `Zone ${e.zone} outage` : e.type === "cache_flush" ? "Cache flushed" : `${e.node} slows down x${e.factor}`);

export function simulate(level: SystemLevel, d: Design): SimResult {
  const errors = validateDesign(d);
  if (errors.length) return { stars: 0, starsDetail: [false, false, false], cost: 0, phases: [], debrief: [], errors };
  const base = phase(level, d, "Normal traffic");
  const events = level.events.map((e) => phase(level, d, eventName(e), e));
  const cost = designCost(d);
  const s1 = base.ok;
  const s2 = s1 && events.every((p) => p.ok);
  const s3 = s1 && cost <= level.targets.budget_usd_month;
  const debrief: string[] = [];
  for (const p of [base, ...events]) {
    for (const n of p.nodes) if (n.utilisation >= 1) debrief.push(`${p.name}: ${n.id} is overloaded (${n.load} req/s against a capacity of ${n.capacity}). ${CATALOGUE[n.type].hint}`);
    for (const note of p.notes) debrief.push(`${p.name}: ${note}.`);
    if (!p.ok && p.availability < level.targets.availability) debrief.push(`${p.name}: only ${(p.availability * 100).toFixed(2)}% of requests succeed (target ${(level.targets.availability * 100).toFixed(2)}%).`);
    else if (!p.ok && p.backlog === 0) debrief.push(`${p.name}: estimated p99 is ${Math.round(p.p99)} ms (limit ${p === base ? level.targets.p99_ms : level.targets.p99_ms * 2} ms).`);
  }
  if (!s3 && s1) debrief.push(`The design costs $${Math.round(cost)} a month against a budget of $${level.targets.budget_usd_month}. Remove capacity you do not need.`);
  if (s1 && s2 && s3) debrief.push("Every target met. Compare your design with the reference to see other trade-offs.");
  return { stars: [s1, s2, s3].filter(Boolean).length, starsDetail: [s1, s2, s3], cost, phases: [base, ...events], debrief: [...new Set(debrief)], errors };
}
