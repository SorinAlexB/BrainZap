import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { Level } from "@/lib/levels/types.ts";

const ROOT = join(process.cwd(), "content", "generated");
const SLUG = /^[a-z0-9][a-z0-9_-]*$/;

export type StackSummary = { id: string; title: string; subtitle: string; blurb: string; chapterCount: number; partCount: number };
export type ChapterRef = { slug: string; title: string; track: "Core" | "Deep"; level?: "code" | "config" | "system" };
export type Part = { id: string; title: string; blurb: string; chapters: ChapterRef[] };
export type Stack = { id: string; title: string; subtitle: string; blurb: string; chapterCount: number; parts: Part[] };
export type QuizItem = { q: string; choices: string[]; answer: number; why: string };
export type Chapter = { readme: string | null; quiz: { quiz?: QuizItem[]; cards?: { front: string; back: string }[] } | null; quizRaw: string | null; exercises: string | null; level?: Level | null };

const cache = new Map<string, unknown>();
async function json<T>(...parts: string[]): Promise<T | null> {
  const key = parts.join("/");
  if (cache.has(key)) return cache.get(key) as T;
  try {
    const v = JSON.parse(await readFile(join(ROOT, ...parts), "utf8")) as T;
    if (!key.includes("/chapters/")) cache.set(key, v);
    return v;
  } catch { return null; }
}

export const listStacks = async () => (await json<StackSummary[]>("stacks.json")) ?? [];

export async function getStack(id: string): Promise<Stack | null> {
  return SLUG.test(id) ? json<Stack>(id, "index.json") : null;
}

/** Only ids that appear in the stack's own table of contents are ever turned into a path. */
export async function getChapter(stack: Stack, partId: string, slug: string): Promise<Chapter | null> {
  const part = stack.parts.find((p) => p.id === partId);
  if (!part) return null;
  if (slug !== "index" && !part.chapters.some((c) => c.slug === slug)) return null;
  return json<Chapter>(stack.id, "chapters", `${part.id}__${slug}.json`);
}

export async function getTutorGuide(stack: Stack): Promise<string> {
  try { return await readFile(join(ROOT, stack.id, "tutor.md"), "utf8"); } catch { return ""; }
}

/** Flat reading order, for previous/next. */
export function readingOrder(stack: Stack) {
  return stack.parts.flatMap((p) => [
    { part: p, slug: "index", title: p.title },
    ...p.chapters.map((c) => ({ part: p, slug: c.slug, title: c.title })),
  ]);
}

export function chapterNumber(partId: string, slug: string): string {
  const partNo = Number.parseInt(partId, 10);
  const chNo = Number.parseInt(slug, 10);
  if (slug === "index" || !Number.isFinite(chNo)) return `Part ${partNo}`;
  return `${partNo}.${chNo}`;
}
