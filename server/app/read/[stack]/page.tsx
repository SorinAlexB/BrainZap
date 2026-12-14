import Link from "next/link";
import { notFound, redirect } from "next/navigation";
import { LogoutButton, ThemeToggle } from "@/components/Chrome";
import { ContinueReading, Toc } from "@/components/Toc";
import { getStack } from "@/lib/content";
import { Crest } from "@/components/Icons";
import { currentSession } from "@/lib/request";

export const dynamic = "force-dynamic";

export default async function StackPage({ params }: { params: Promise<{ stack: string }> }) {
  if (!(await currentSession())) redirect("/login");
  const stack = await getStack((await params).stack);
  if (!stack) notFound();
  const deep = stack.parts.reduce((n, p) => n + p.chapters.filter((c) => c.track === "Deep").length, 0);
  return (
    <>
      <header className="topbar">
        <Link href="/" className="brand"><Crest id="brand" /><span>BrainZap<small>Back to library</small></span></Link>
        <span className="spacer" />
        <ThemeToggle />
        <LogoutButton />
      </header>
      <div className="spread-wrap">
        <div className="spread">
          <div className="cover-flap" aria-hidden />
          <section className="leaf left">
            <div className="eyebrow">BrainZap stack</div>
            <h1>{stack.title}</h1>
            <p className="lede">{stack.blurb}</p>
            <div className="stats">
              <div><b>{stack.parts.length}</b><span>parts</span></div>
              <div><b>{stack.chapterCount - deep}</b><span>core chapters</span></div>
              <div><b>{deep}</b><span>deep dives</span></div>
            </div>
            <ContinueReading stack={stack} />
            <p className="muted ui" style={{ fontSize: 14, lineHeight: 1.6, marginTop: 28 }}>
              <span className="badge">Core</span> chapters are the fast track. <span className="badge deep">Deep</span> chapters go further and can be skipped on a first read.
            </p>
          </section>
          <section className="leaf right">
            <Toc stack={stack} />
          </section>
        </div>
      </div>
    </>
  );
}
