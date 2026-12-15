// Builds the JavaScript that runs a code level: the learner's code, then the level's tests,
// in one function scope. The same source runs in a browser Web Worker (the Play tab) and in a
// Node worker thread (check-levels), each killed after a time limit.

const PRELUDE = String.raw`
const __tests = [];
const __logs = [];
const console = { log: (...a) => __logs.push(a.map((x) => typeof x === "string" ? x : JSON.stringify(x)).join(" ")) };
console.error = console.log; console.warn = console.log; console.info = console.log;
function test(name, fn) { __tests.push({ name, fn }); }
function assert(cond, message) { if (!cond) throw new Error(message || "assertion failed"); }
function assertEqual(actual, expected, message) {
  const a = JSON.stringify(actual), e = JSON.stringify(expected);
  if (a !== e) throw new Error((message ? message + ": " : "") + "expected " + e + ", got " + a);
}
async function assertThrows(fn, message) {
  try { await fn(); } catch (e) { return e; }
  throw new Error(message || "expected an error to be thrown");
}
/** A controllable clock for time-based levels (rate limiters, breakers, caches with TTL). */
const clock = { t: 0, now() { return this.t; }, advance(ms) { this.t += ms; } };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
`;

export function buildHarness(code: string, tests: string): string {
  return `${PRELUDE}
return (async () => {
  try {
${code}
;
${tests}
  } catch (e) {
    return { ok: false, results: [], logs: __logs, error: "Your code threw before the tests ran: " + (e && e.message || e) };
  }
  const results = [];
  for (const t of __tests) {
    try { await t.fn(); results.push({ name: t.name, ok: true }); }
    catch (e) { results.push({ name: t.name, ok: false, error: String(e && e.message || e) }); }
  }
  return { ok: results.length > 0 && results.every((r) => r.ok), results, logs: __logs.slice(0, 200) };
})();`;
}

export const CODE_TIME_LIMIT_MS = 4000;
