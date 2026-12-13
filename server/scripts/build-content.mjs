// Packs every stack (a folder next to server/ that has tools/roadmap.yaml) into
// JSON under content/generated/, so the server never reads outside its own folder
// at runtime and Vercel ships exactly these files.
//
// Usage: node scripts/build-content.mjs [stacks-root]   (default: the repository root)
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import YAML from "yaml";

const here = fileURLToPath(new URL(".", import.meta.url));
const root = resolve(process.argv[2] ?? join(here, "..", ".."));
const out = join(here, "..", "content", "generated");
const SLUG = /^[a-z0-9][a-z0-9_-]*$/;

const read = (p) => (existsSync(p) ? readFileSync(p, "utf8") : null);
const titleOf = (md, fallback) => md?.match(/^#\s+(.+)$/m)?.[1].trim() ?? fallback;
const pretty = (slug) => slug.replace(/[_-]+/g, " ").replace(/\b(ml|ai|llm)\b/gi, (m) => m.toUpperCase()).replace(/^\w/, (c) => c.toUpperCase());

function blurb(md) {
  // First real paragraph after the title: skips headings, quotes, badges and lists.
  for (const para of (md ?? "").split(/\n\s*\n/)) {
    const t = para.trim();
    if (!t || /^(#|>|!|\||-|\*|```|<)/.test(t)) continue;
    return t.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1").replace(/[*_`]/g, "").slice(0, 400);
  }
  return "";
}

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
const stacks = [];

for (const dir of readdirSync(root, { withFileTypes: true })) {
  if (!dir.isDirectory() || !SLUG.test(dir.name)) continue;
  const base = join(root, dir.name);
  const roadmap = read(join(base, "tools", "roadmap.yaml"));
  if (!roadmap) continue;

  const stackOut = join(out, dir.name);
  mkdirSync(join(stackOut, "chapters"), { recursive: true });
  const readme = read(join(base, "README.md"));
  const parts = [];
  let chapterCount = 0;

  for (const part of YAML.parse(roadmap).parts ?? []) {
    if (!SLUG.test(part.id)) throw new Error(`bad part id ${part.id}`);
    const partDir = join(base, "book", part.id);
    const chapters = [];
    for (const [slug, title, track] of part.chapters ?? []) {
      if (!SLUG.test(slug)) throw new Error(`bad chapter slug ${slug}`);
      const md = read(join(partDir, slug, "README.md"));
      if (md === null) continue; // listed but not written yet
      const quiz = read(join(partDir, slug, "quiz.yaml"));
      writeFileSync(join(stackOut, "chapters", `${part.id}__${slug}.json`), JSON.stringify({
        readme: md,
        quiz: quiz ? YAML.parse(quiz) : null,
        quizRaw: quiz,
        exercises: read(join(partDir, slug, "exercises.md")),
      }));
      chapters.push({ slug, title, track: track === "D" ? "Deep" : "Core" });
    }
    if (!chapters.length) continue;
    chapterCount += chapters.length;
    const partMd = read(join(partDir, "README.md"));
    writeFileSync(join(stackOut, "chapters", `${part.id}__index.json`), JSON.stringify({ readme: partMd, quiz: null, quizRaw: null, exercises: null }));
    parts.push({ id: part.id, title: part.title, chapters, blurb: blurb(partMd) });
  }

  const custom = YAML.parse(read(join(base, "stack.yaml")) ?? "{}") ?? {};
  const meta = {
    id: dir.name,
    title: String(custom.title ?? pretty(dir.name)),
    subtitle: String(custom.subtitle ?? titleOf(readme, pretty(dir.name))),
    blurb: String(custom.blurb ?? blurb(readme)).trim(),
    chapterCount,
    parts,
  };
  writeFileSync(join(stackOut, "index.json"), JSON.stringify(meta));
  writeFileSync(join(stackOut, "tutor.md"), read(join(base, "tutor", "TUTOR.md")) ?? "");
  writeFileSync(join(stackOut, "glossary.md"), read(join(base, "GLOSSARY.md")) ?? "");
  stacks.push({ id: meta.id, title: meta.title, subtitle: meta.subtitle, blurb: meta.blurb, chapterCount, partCount: parts.length });
}

writeFileSync(join(out, "stacks.json"), JSON.stringify(stacks));
console.log(`build-content: ${stacks.map((s) => `${s.id} (${s.partCount} parts, ${s.chapterCount} chapters)`).join(", ") || "no stacks found"}`);
