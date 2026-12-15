// The Play tab's code sandbox: a dedicated Web Worker that runs the learner's code and the
// level's tests. proxy.ts serves it with a policy that allows eval and nothing else
// (no fetch, no imports), and the page terminates it after a time limit.
import { currentSession } from "@/lib/request";

export const dynamic = "force-dynamic";

const WORKER = `self.onmessage = async (e) => {
  try {
    const result = await new Function(e.data.source)();
    self.postMessage(result);
  } catch (err) {
    self.postMessage({ ok: false, results: [], logs: [], error: String((err && err.message) || err) });
  }
};`;

export async function GET() {
  if (!(await currentSession())) return new Response("Sign in first.", { status: 401 });
  return new Response(WORKER, { headers: { "content-type": "text/javascript; charset=utf-8", "cache-control": "private, no-store" } });
}
