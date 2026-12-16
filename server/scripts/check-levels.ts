// Proves every level is playable: its reference solution passes and its starter does not.
// Usage: npm run check-levels            (all stacks next to server/)
//        npm run check-levels -- <stack>  (one stack)
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";
import YAML from "yaml";
import { buildHarness, CODE_TIME_LIMIT_MS } from "../lib/levels/code-harness.ts";
import { checkConfig } from "../lib/levels/config-check.ts";
import { simulate } from "../lib/levels/system.ts";
import type { CodeRunResult, Level } from "../lib/levels/types.ts";
import { validateLevel } from "../lib/levels/validate.ts";

const here = fileURLToPath(new URL(".", import.meta.url));
const root = resolve(join(here, "..", ".."));
const only = process.argv[2];

function runCode(code: string, tests: string): Promise<CodeRunResult> {
  const source = buildHarness(code, tests);
  return new Promise((done) => {
    const w = new Worker(
      `const { parentPort, workerData } = require("node:worker_threads");
      new Function(workerData)().then((r) => parentPort.postMessage(r), (e) => parentPort.postMessage({ ok: false, results: [], logs: [], error: String(e) }));`,
      { eval: true, workerData: source },
    );
    const timer = setTimeout(() => { void w.terminate(); done({ ok: false, results: [], logs: [], error: "time limit exceeded" }); }, CODE_TIME_LIMIT_MS);
    w.once("message", (r) => { clearTimeout(timer); void w.terminate(); done(r as CodeRunResult); });
    w.once("error", (e) => { clearTimeout(timer); done({ ok: false, results: [], logs: [], error: String(e) }); });
  });
}

async function passes(level: Level, which: "starter" | "solution"): Promise<{ pass: boolean; detail: string }> {
  if (level.kind === "code") {
    const r = await runCode(level[which], level.tests);
    const failed = r.results.filter((t) => !t.ok).map((t) => `${t.name}: ${t.error}`);
    return { pass: r.ok, detail: r.error ?? (failed.join("; ") || `${r.results.length} tests passed`) };
  }
  if (level.kind === "config") {
    const r = checkConfig(level[which], level.checks);
    const failed = r.filter((t) => !t.ok).map((t) => `${t.name}: ${t.error}`);
    return { pass: failed.length === 0, detail: failed.join("; ") || `${r.length} checks passed` };
  }
  const r = simulate(level, level[which]);
  return { pass: r.stars === 3, detail: r.errors.join("; ") || `${r.stars} stars, $${Math.round(r.cost)}/month; ${r.debrief.slice(0, 3).join(" ")}` };
}

let count = 0;
const problems: string[] = [];
for (const stack of readdirSync(root, { withFileTypes: true })) {
  if (!stack.isDirectory() || (only && stack.name !== only)) continue;
  const book = join(root, stack.name, "book");
  if (!existsSync(join(root, stack.name, "tools", "roadmap.yaml")) || !existsSync(book)) continue;
  for (const part of readdirSync(book, { withFileTypes: true })) {
    if (!part.isDirectory()) continue;
    for (const ch of readdirSync(join(book, part.name), { withFileTypes: true })) {
      const file = join(book, part.name, ch.name, "level.yaml");
      if (!ch.isDirectory() || !existsSync(file)) continue;
      const where = `${stack.name}/book/${part.name}/${ch.name}/level.yaml`;
      count++;
      let level: Level;
      try { level = YAML.parse(readFileSync(file, "utf8")); } catch (e) { problems.push(`${where}: YAML error ${(e as Error).message}`); continue; }
      const errs = validateLevel(level);
      if (errs.length) { problems.push(...errs.map((e) => `${where}: ${e}`)); continue; }
      const sol = await passes(level, "solution");
      if (!sol.pass) problems.push(`${where}: reference solution does not pass (${sol.detail})`);
      const start = await passes(level, "starter");
      if (start.pass) problems.push(`${where}: starter already passes, so there is nothing to do`);
      if (process.env.VERBOSE) console.log(`${where}: solution ${sol.detail} | starter ${start.detail}`);
    }
  }
}
for (const p of problems) console.log(`PROBLEM: ${p}`);
console.log(`check-levels: ${count} levels, ${problems.length} problems`);
process.exit(problems.length ? 1 : 0);
