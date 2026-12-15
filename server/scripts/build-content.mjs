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
      const level = read(join(partDir, slug, "level.yaml"));
      writeFileSync(join(stackOut, "chapters", `${part.id}__${slug}.json`), JSON.stringify({
        readme: md,
        quiz: quiz ? YAML.parse(quiz) : null,
        quizRaw: quiz,
        exercises: read(join(partDir, slug, "exercises.md")),
        level: level ? YAML.parse(level) : null,
      }));
      chapters.push({ slug, title, track: track === "D" ? "Deep" : "Core", ...(level ? { level: YAML.parse(level).kind } : {}) });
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
const roadmapCount = buildRoadmaps();

// Packs roadmaps/*.yaml into content/generated/roadmaps.json and resolves every
// "learn" code to a title and, for written chapters, a reader link. An unknown
// code or a broken shared-stage reference fails the build, so links never rot.
function buildRoadmaps() {
  const dir = join(root, "roadmaps");
  const cfgRaw = read(join(dir, "config.yaml"));
  if (!cfgRaw) return 0;
  const cfg = YAML.parse(cfgRaw);
  const resources = YAML.parse(read(join(dir, "resources.yaml")) ?? "{}") ?? {};
  const books = YAML.parse(read(join(dir, "books.yaml")) ?? "{}") ?? {};
  const chapters = {};
  for (const [letter, stackId] of Object.entries(cfg.stacks ?? {})) {
    const rm = read(join(root, stackId, "tools", "roadmap.yaml"));
    if (!rm) throw new Error(`roadmaps: stack ${stackId} not found`);
    for (const part of YAML.parse(rm).parts ?? []) {
      for (const [slug, title] of part.chapters ?? []) {
        const code = `${letter}${Number.parseInt(part.id, 10)}.${Number.parseInt(slug, 10)}`;
        const written = existsSync(join(root, stackId, "book", part.id, slug, "README.md"));
        chapters[code] = { k: "bz", t: `${letter === "m" ? "ML/AI book" : "Cookbook"} ${code.slice(1)} ${title}`, ...(written ? { u: `/read/${stackId}/${part.id}/${slug}` } : { soon: 1 }) };
      }
    }
  }
  const refs = {};
  const problems = [];
  const resolve = (code, where) => {
    if (refs[code]) return;
    let m;
    if (chapters[code]) refs[code] = chapters[code];
    else if ((m = code.match(/^@([\w-]+)$/)) && resources[m[1]]) refs[code] = { k: "ex", t: resources[m[1]].title, u: resources[m[1]].url };
    else if ((m = code.match(/^([A-Z]+):(\d+)$/)) && books[m[1]]?.chapters?.[Number(m[2]) - 1]) refs[code] = { k: "bk", t: `${books[m[1]].title}, ch. ${m[2]} ${books[m[1]].chapters[Number(m[2]) - 1]}` };
    else problems.push(`${where}: unknown code ${code}`);
  };
  const roadmaps = (cfg.order ?? []).map((id) => {
    if (!SLUG.test(id)) throw new Error(`roadmaps: bad id ${id}`);
    const r = YAML.parse(read(join(dir, `${id}.yaml`)) ?? "null");
    if (!r || r.id !== id) throw new Error(`roadmaps: ${id}.yaml missing or its id does not match`);
    const topics = (list, where) => (list ?? []).forEach((t) => (t.learn ?? []).forEach((c) => resolve(c, `${where} / ${t.name}`)));
    r.core.forEach((s, i) => topics(s.topics, `${id} stage ${i + 1}`));
    (r.specialisations ?? []).forEach((b) => b.stages.forEach((s) => topics(s.topics, `${id} / ${b.title}`)));
    return r;
  });
  for (const r of roadmaps) r.core.forEach((s, i) => (s.shared_with ?? []).forEach(({ roadmap, stage }) => {
    if (!roadmaps.find((x) => x.id === roadmap)?.core[stage - 1]) problems.push(`${r.id} stage ${i + 1}: shared_with ${roadmap} stage ${stage} does not exist`);
  }));
  if (problems.length) throw new Error(`roadmaps:\n  ${problems.join("\n  ")}`);
  writeFileSync(join(out, "roadmaps.json"), JSON.stringify({ roadmaps, refs }));
  return roadmaps.length;
}
console.log(`build-content: ${stacks.map((s) => `${s.id} (${s.partCount} parts, ${s.chapterCount} chapters)`).join(", ") || "no stacks found"}; ${roadmapCount} roadmaps`);
