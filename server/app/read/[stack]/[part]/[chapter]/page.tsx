import { notFound, redirect } from "next/navigation";
import { Markdown } from "@/components/Markdown";
import { ReaderShell } from "@/components/ReaderShell";
import { providerInfo } from "@/lib/availability";
import { chapterNumber, getChapter, getStack, readingOrder } from "@/lib/content";
import { currentSession } from "@/lib/request";

export const dynamic = "force-dynamic";

type Params = { stack: string; part: string; chapter: string };

export async function generateMetadata({ params }: { params: Promise<Params> }) {
  const { stack: id, part, chapter } = await params;
  const stack = await getStack(id);
  const p = stack?.parts.find((x) => x.id === part);
  const c = p?.chapters.find((x) => x.slug === chapter);
  return { title: c ? `${chapterNumber(part, chapter)} ${c.title} · BrainZap` : p ? `${p.title} · BrainZap` : "BrainZap" };
}

export default async function ChapterPage({ params }: { params: Promise<Params> }) {
  const session = await currentSession();
  if (!session) redirect("/login");
  const { stack: id, part, chapter: slug } = await params;
  const stack = await getStack(id);
  if (!stack) notFound();
  const chapter = await getChapter(stack, part, slug);
  if (!chapter) notFound();

  const where = { stack, part, slug };
  const order = readingOrder(stack);
  const i = order.findIndex((o) => o.part.id === part && o.slug === slug);
  const link = (o: (typeof order)[number] | undefined) =>
    o && { href: `/read/${stack.id}/${o.part.id}/${o.slug}`, title: o.slug === "index" ? o.part.title : o.title, label: chapterNumber(o.part.id, o.slug) };
  const partObj = stack.parts.find((p) => p.id === part)!;
  const ch = partObj.chapters.find((c) => c.slug === slug);

  return (
    <ReaderShell
      stack={stack}
      part={part}
      slug={slug}
      title={ch?.title ?? partObj.title}
      label={chapterNumber(part, slug)}
      track={ch?.track}
      partTitle={partObj.title}
      position={i}
      prev={link(order[i - 1]) || null}
      next={link(order[i + 1]) || null}
      providers={await providerInfo(session)}
      quiz={chapter.quiz?.quiz ?? []}
      lesson={chapter.readme ? <Markdown source={chapter.readme} where={where} /> : <p className="muted">This page is empty.</p>}
      exercises={chapter.exercises ? <Markdown source={chapter.exercises} where={where} /> : null}
      level={chapter.level ?? null}
      levelBrief={chapter.level ? <Markdown source={chapter.level.brief} where={where} /> : null}
    />
  );
}
