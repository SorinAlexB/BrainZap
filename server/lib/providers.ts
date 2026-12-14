// The assistant's back ends. Each one yields plain text chunks.
//  - anthropic / openai / openrouter: an API key, from the server environment or pasted for this session.
//  - claude-subscription / chatgpt-subscription: the official `claude` and `codex` command-line
//    tools on THIS computer, already signed in to your own account. Local only: the app never
//    sees or stores your subscription credentials, it just runs the tool you signed in to.
import Anthropic from "@anthropic-ai/sdk";
import OpenAI from "openai";
import { spawn } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { config } from "./config";

export type ProviderId = "anthropic" | "openai" | "openrouter" | "claude-subscription" | "chatgpt-subscription";
export type ChatTurn = { role: "user" | "assistant"; content: string };

export class ProviderError extends Error {
  constructor(message: string, readonly status = 502) { super(message); }
}

export async function* streamAnthropic(apiKey: string, system: string, turns: ChatTurn[], signal: AbortSignal) {
  const client = new Anthropic({ apiKey, maxRetries: 2 });
  try {
    const stream = client.beta.messages.stream(
      {
        model: config.anthropicModel,
        max_tokens: 16000,
        thinking: { type: "adaptive" },
        output_config: { effort: config.anthropicEffort },
        // The chapter is large and identical across turns: cache it.
        system: [{ type: "text", text: system, cache_control: { type: "ephemeral" } }],
        messages: turns,
        // If a safety classifier declines, retry on Anthropic's server-chosen fallback model.
        betas: ["server-side-fallback-2026-07-01"],
        fallbacks: "default",
      },
      { signal },
    );
    for await (const event of stream) {
      if (event.type === "content_block_delta" && event.delta.type === "text_delta") yield event.delta.text;
    }
    const final = await stream.finalMessage();
    if (final.stop_reason === "refusal") yield "\n\n*(The model declined to answer this one. Try rephrasing the question.)*";
    if (final.stop_reason === "max_tokens") yield "\n\n*(Reply cut off at the length limit.)*";
  } catch (e) {
    if (e instanceof Anthropic.AuthenticationError) throw new ProviderError("Anthropic rejected the API key.", 401);
    if (e instanceof Anthropic.RateLimitError) throw new ProviderError("Anthropic rate limit reached. Try again in a minute.", 429);
    if (e instanceof Anthropic.APIError) throw new ProviderError(`Anthropic API error ${e.status ?? ""}: ${e.message}`.slice(0, 300));
    throw e;
  }
}

export async function* streamOpenAI(apiKey: string, system: string, turns: ChatTurn[], signal: AbortSignal) {
  const client = new OpenAI({ apiKey, maxRetries: 2 });
  try {
    const stream = await client.responses.create(
      { model: config.openaiModel, instructions: system, input: turns, stream: true, store: false },
      { signal },
    );
    for await (const event of stream) {
      if (event.type === "response.output_text.delta") yield event.delta;
    }
  } catch (e) {
    if (e instanceof OpenAI.AuthenticationError) throw new ProviderError("OpenAI rejected the API key.", 401);
    if (e instanceof OpenAI.RateLimitError) throw new ProviderError("OpenAI rate limit reached. Try again in a minute.", 429);
    if (e instanceof OpenAI.APIError) throw new ProviderError(`OpenAI API error ${e.status ?? ""}: ${e.message}`.slice(0, 300));
    throw e;
  }
}

// OpenRouter speaks the OpenAI Chat Completions API, so the OpenAI SDK talks to it
// with a different base URL. One key reaches many vendors' models (OPENROUTER_MODEL).
export async function* streamOpenRouter(apiKey: string, system: string, turns: ChatTurn[], signal: AbortSignal) {
  const client = new OpenAI({
    apiKey,
    baseURL: "https://openrouter.ai/api/v1",
    maxRetries: 2,
    defaultHeaders: { "X-Title": "BrainZap reader" },
  });
  try {
    const stream = await client.chat.completions.create(
      { model: config.openrouterModel, messages: [{ role: "system", content: system }, ...turns], stream: true },
      { signal },
    );
    let finish: string | null = null;
    for await (const chunk of stream) {
      const choice = chunk.choices?.[0];
      if (choice?.delta?.content) yield choice.delta.content;
      if (choice?.finish_reason) finish = choice.finish_reason;
    }
    if (finish === "length") yield "\n\n*(Reply cut off at the length limit.)*";
  } catch (e) {
    if (e instanceof OpenAI.AuthenticationError) throw new ProviderError("OpenRouter rejected the API key.", 401);
    if (e instanceof OpenAI.RateLimitError) throw new ProviderError("OpenRouter rate limit reached. Try again in a minute.", 429);
    if (e instanceof OpenAI.APIError) {
      if (e.status === 402) throw new ProviderError("OpenRouter says the account is out of credit.", 402);
      throw new ProviderError(`OpenRouter API error ${e.status ?? ""}: ${e.message}`.slice(0, 300));
    }
    throw e;
  }
}

function transcript(turns: ChatTurn[]): string {
  const history = turns.slice(0, -1).map((t) => `${t.role === "user" ? "Reader" : "You"}: ${t.content}`).join("\n\n");
  const last = turns[turns.length - 1]?.content ?? "";
  return history ? `Conversation so far:\n\n${history}\n\nReader's new message:\n\n${last}` : last;
}

/** Runs a signed-in CLI with no tools, in an empty temporary folder, and streams stdout lines. */
async function* runCli(cmd: string, args: (dir: string) => string[], stdin: string, files: Record<string, string>, signal: AbortSignal) {
  if (!config.localSubscriptions) throw new ProviderError("Subscription sign-in is only available when the server runs on your own computer.", 403);
  const dir = await mkdtemp(join(tmpdir(), "brainzap-"));
  try {
    for (const [name, text] of Object.entries(files)) await writeFile(join(dir, name), text, { mode: 0o600 });
    // No shell, fixed argument list; only a minimal environment is passed through.
    const env = {} as NodeJS.ProcessEnv;
    for (const k of ["PATH", "HOME", "USER", "LANG", "TERM", "XDG_CONFIG_HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR", "APPDATA", "LOCALAPPDATA", "USERPROFILE", "SystemRoot"]) {
      if (process.env[k]) env[k] = process.env[k]!;
    }
    const child = spawn(cmd, args(dir), { cwd: dir, env, stdio: ["pipe", "pipe", "pipe"], signal, windowsHide: true });
    let stderr = "";
    child.stderr.on("data", (d) => { stderr = (stderr + d).slice(-2000); });
    const exited = new Promise<number>((res, rej) => { child.on("error", rej); child.on("close", (code) => res(code ?? 1)); });
    child.stdin.end(stdin);
    let buf = "";
    for await (const chunk of child.stdout) {
      buf += chunk;
      let i;
      while ((i = buf.indexOf("\n")) >= 0) { yield buf.slice(0, i); buf = buf.slice(i + 1); }
    }
    if (buf) yield buf;
    const code = await exited.catch((e: NodeJS.ErrnoException) => {
      if (e.code === "ENOENT") throw new ProviderError(`The \`${cmd}\` command is not installed on this computer.`, 501);
      throw e;
    });
    if (code !== 0) throw new ProviderError(`\`${cmd}\` exited with code ${code}. ${/log ?in|auth|credential/i.test(stderr) ? `Sign in first: run \`${cmd === "claude" ? "claude" : "codex login"}\` in a terminal.` : stderr.trim().split("\n").pop() ?? ""}`.slice(0, 400));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export async function* streamClaudeSubscription(system: string, turns: ChatTurn[], signal: AbortSignal) {
  const lines = runCli(
    "claude",
    (dir) => [
      "-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
      "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
      "--system-prompt-file", join(dir, "system.md"),
      ...(process.env.CLAUDE_CLI_MODEL ? ["--model", process.env.CLAUDE_CLI_MODEL] : []),
    ],
    transcript(turns),
    { "system.md": system },
    signal,
  );
  let streamed = false;
  for await (const line of lines) {
    let ev: any;
    try { ev = JSON.parse(line); } catch { continue; }
    if (ev.type === "stream_event" && ev.event?.type === "content_block_delta" && ev.event.delta?.type === "text_delta") {
      streamed = true;
      yield ev.event.delta.text as string;
    } else if (ev.type === "result" && !streamed && typeof ev.result === "string") {
      yield ev.result as string;
    } else if (ev.type === "result" && ev.is_error) {
      throw new ProviderError(`Claude: ${String(ev.result ?? "error").slice(0, 300)}`);
    }
  }
}

export async function* streamChatGPTSubscription(system: string, turns: ChatTurn[], signal: AbortSignal) {
  const prompt = `${system}\n\n---\n\n${transcript(turns)}`;
  const lines = runCli(
    "codex",
    () => ["exec", "--skip-git-repo-check", "--sandbox", "read-only", "--json", ...(process.env.CODEX_CLI_MODEL ? ["--model", process.env.CODEX_CLI_MODEL] : []), "-"],
    prompt,
    {},
    signal,
  );
  for await (const line of lines) {
    let ev: any;
    try { ev = JSON.parse(line); } catch { continue; }
    const item = ev.item ?? ev.msg;
    if ((ev.type === "item.completed" && item?.type === "agent_message") || item?.type === "agent_message") {
      const text = item.text ?? item.message;
      if (typeof text === "string") yield text;
    } else if (ev.type === "error" || ev.type === "turn.failed") {
      throw new ProviderError(`Codex: ${String(ev.message ?? ev.error?.message ?? "error").slice(0, 300)}`);
    }
  }
}
