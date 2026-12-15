// Checks a learner's config file (Dockerfile, Kubernetes YAML, SQL, Jenkinsfile...) against a
// level's rules. Pure functions: used by the Play tab in the browser and by check-levels.
import { parseAllDocuments } from "yaml";
import type { ConfigCheck, TestResult } from "./types.ts";

function get(doc: unknown, path: string): unknown {
  let cur: unknown = doc;
  for (const key of path.split(".")) {
    if (cur === null || cur === undefined) return undefined;
    if (Array.isArray(cur)) cur = cur[Number(key)];
    else if (typeof cur === "object") cur = (cur as Record<string, unknown>)[key];
    else return undefined;
  }
  return cur;
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

function yamlCheck(docs: unknown[], c: ConfigCheck): string | null {
  const one = (doc: unknown): string | null => {
    const v = get(doc, c.yaml_path!);
    if (c.exists === false) return v === undefined ? null : `${c.yaml_path} should not be set`;
    if (v === undefined) return `${c.yaml_path} is missing`;
    if (c.equals !== undefined && !same(v, c.equals)) return `${c.yaml_path} should be ${JSON.stringify(c.equals)}, found ${JSON.stringify(v)}`;
    if (c.matches !== undefined && !new RegExp(c.matches, c.flags).test(String(v))) return `${c.yaml_path} = ${JSON.stringify(v)} does not match ${c.matches}`;
    return null;
  };
  if (c.any_document) {
    const errs = docs.map(one);
    return errs.some((e) => e === null) ? null : errs[0] ?? `${c.yaml_path} is missing`;
  }
  return one(docs[0]);
}

export function checkConfig(text: string, checks: ConfigCheck[]): TestResult[] {
  let docs: unknown[] | null = null;
  let parseError: string | null = null;
  const needYaml = checks.some((c) => c.yaml_path);
  if (needYaml) {
    try {
      const parsed = parseAllDocuments(text);
      const list = Array.isArray(parsed) ? parsed : [parsed];
      const bad = list.find((d) => d.errors.length);
      if (bad) parseError = bad.errors[0].message;
      else docs = list.map((d) => d.toJS());
    } catch (e) {
      parseError = String((e as Error).message ?? e);
    }
  }
  return checks.map((c) => {
    let err: string | null = null;
    if (c.contains !== undefined && !text.includes(c.contains)) err = `expected to find "${c.contains}"`;
    else if (c.not_contains !== undefined && text.includes(c.not_contains)) err = `should not contain "${c.not_contains}"`;
    else if (c.regex !== undefined && !new RegExp(c.regex, c.flags ?? "m").test(text)) err = "the required line or pattern is missing";
    else if (c.not_regex !== undefined && new RegExp(c.not_regex, c.flags ?? "m").test(text)) err = "a forbidden pattern is present";
    else if (c.yaml_path) err = parseError ? `YAML does not parse: ${parseError}` : yamlCheck(docs ?? [], c);
    return err ? { name: c.name, ok: false, error: err } : { name: c.name, ok: true };
  });
}
