// Schema checks for level.yaml, shared by check-levels and the content build.
import type { Level } from "./types.ts";
import { CATALOGUE, validateDesign } from "./system.ts";

const str = (v: unknown) => typeof v === "string" && v.trim().length > 0;

export function validateLevel(raw: unknown): string[] {
  const l = raw as Partial<Level> & Record<string, unknown>;
  const errs: string[] = [];
  if (!l || typeof l !== "object") return ["level.yaml is empty or not a mapping"];
  if (!str(l.title)) errs.push("title is required");
  if (!str(l.brief)) errs.push("brief is required");
  if (l.hints !== undefined && !(Array.isArray(l.hints) && l.hints.every(str))) errs.push("hints must be a list of strings");
  if (l.kind === "code") {
    if (l.language !== "javascript") errs.push("code levels use language: javascript");
    for (const k of ["starter", "solution", "tests"]) if (typeof l[k] !== "string") errs.push(`${k} is required`);
  } else if (l.kind === "config") {
    if (!["dockerfile", "yaml", "sql", "hcl", "groovy", "shell", "text"].includes(String(l.language))) errs.push("config language must be dockerfile, yaml, sql, hcl, groovy, shell or text");
    for (const k of ["starter", "solution"]) if (typeof l[k] !== "string") errs.push(`${k} is required`);
    if (!Array.isArray(l.checks) || !l.checks.length) errs.push("checks must be a non-empty list");
    else l.checks.forEach((c, i) => { if (!str((c as { name?: string }).name)) errs.push(`checks[${i}] needs a name`); });
  } else if (l.kind === "system") {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const s = l as Record<string, any>;
    if (!(s.traffic?.rps > 0)) errs.push("traffic.rps must be positive");
    if (!(s.targets?.p99_ms > 0 && s.targets?.availability > 0 && s.targets?.budget_usd_month > 0)) errs.push("targets need p99_ms, availability and budget_usd_month");
    if (!Array.isArray(s.events)) errs.push("events must be a list (it may be empty)");
    if (!Array.isArray(s.palette) || s.palette.some((p: string) => !(p in CATALOGUE))) errs.push("palette must list known component types");
    for (const k of ["starter", "solution"]) {
      if (!s[k]?.nodes || !s[k]?.edges) errs.push(`${k} must have nodes and edges`);
      else errs.push(...validateDesign(s[k]).map((e) => `${k}: ${e}`));
    }
  } else errs.push("kind must be code, config or system");
  return errs;
}
