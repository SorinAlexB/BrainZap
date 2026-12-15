// Shapes of a chapter's level.yaml. The format is documented in
// backend_devops_stack/CONTRIBUTING.md ("Levels"). Keep this file free of runtime code
// so scripts/check-levels.ts can import it under Node's type stripping.

export type CodeLevel = {
  kind: "code";
  title: string;
  brief: string;
  language: "javascript";
  starter: string;
  solution: string;
  /** JavaScript that calls test(name, fn) with assert / assertEqual; runs after the learner's code in the same scope. */
  tests: string;
  hints?: string[];
};

export type ConfigCheck = {
  name: string;
  contains?: string;
  not_contains?: string;
  regex?: string;
  not_regex?: string;
  flags?: string;
  /** Dotted path into the parsed YAML document, for example spec.template.spec.containers.0.image */
  yaml_path?: string;
  exists?: boolean;
  equals?: unknown;
  matches?: string;
  /** Run the yaml_path check on every YAML document of a multi-document file and pass if any matches. */
  any_document?: boolean;
};

export type ConfigLevel = {
  kind: "config";
  title: string;
  brief: string;
  language: "dockerfile" | "yaml" | "sql" | "hcl" | "groovy" | "shell" | "text";
  starter: string;
  solution: string;
  checks: ConfigCheck[];
  hints?: string[];
};

export type ComponentType = "client" | "cdn" | "lb" | "app" | "cache" | "db" | "queue" | "worker" | "storage" | "external";

export type DesignNode = {
  id: string;
  type: ComponentType;
  instances?: number;
  size?: "small" | "medium" | "large";
  zones?: number;
  hit_rate?: number;
  replicas?: number;
  multi_zone?: boolean;
  /** For type external: requests per second the third party accepts, and its latency in ms. */
  capacity?: number;
  latency_ms?: number;
};

export type Design = { nodes: DesignNode[]; edges: [string, string][] };

export type SystemEvent =
  | { type: "spike"; factor: number; label?: string }
  | { type: "zone_outage"; zone: "a" | "b" | "c"; label?: string }
  | { type: "cache_flush"; label?: string }
  | { type: "slow_dependency"; node: string; factor: number; label?: string };

export type SystemLevel = {
  kind: "system";
  title: string;
  brief: string;
  traffic: { rps: number; read: number; write: number; static?: number };
  targets: { p99_ms: number; availability: number; budget_usd_month: number };
  events: SystemEvent[];
  /** Component types the learner may add from the palette. */
  palette: ComponentType[];
  starter: Design;
  solution: Design;
  hints?: string[];
};

export type Level = CodeLevel | ConfigLevel | SystemLevel;

export type TestResult = { name: string; ok: boolean; error?: string };
export type CodeRunResult = { ok: boolean; results: TestResult[]; logs: string[]; error?: string };
