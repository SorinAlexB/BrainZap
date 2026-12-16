import Link from "next/link";
import { redirect } from "next/navigation";
import { LogoutButton, ThemeToggle } from "@/components/Chrome";
import { Crest, Monogram } from "@/components/Icons";
import { listStacks } from "@/lib/content";
import { currentSession } from "@/lib/request";

export const dynamic = "force-dynamic";

export default async function Library() {
  if (!(await currentSession())) redirect("/login");
  const stacks = await listStacks();
  return (
    <>
      <header className="topbar">
        <Link href="/" className="brand"><Crest id="brand" /><span>BrainZap<small>Private library</small></span></Link>
        <span className="spacer" />
        <Link href="/roadmaps" className="nav-link">Roadmaps</Link>
        <Link href="/workbench" className="nav-link">Workbench</Link>
        <ThemeToggle />
        <LogoutButton />
      </header>
      <main className="library">
        <div className="eyebrow">Your library</div>
        <h1>Pick a stack.<br /><em className="gold-text">Start reading.</em></h1>
        <p className="lede">
          Each stack opens like a book. A study companion sits beside every page, already familiar with the chapter you&apos;re on.
        </p>
        <Link href="/roadmaps" className="roadmap-cta">
          <span className="eyebrow">Career roadmaps</span>
          <strong>Nine roadmaps, drawn as trees</strong>
          <span>Backend, AI Engineer, Cyber Security, DevOps, Machine Learning, Network Engineer, Software Architect, DevSecOps and MLOps, each with its specialisations. Every topic links to the chapter that teaches it.</span>
        </Link>
        <div className="shelf">
          {stacks.map((s) => (
            <Link key={s.id} href={`/read/${s.id}`} className="book3d" aria-label={`Open ${s.title}`}>
              <div className="tome">
                <div className="spine" />
                <div className="cover">
                  <span className="kicker">BrainZap stack</span>
                  <h2>{s.title}</h2>
                  <span className="sub">{s.subtitle}</span>
                  <span className="seal"><Monogram id={`seal-${s.id}`} /></span>
                  <span className="meta">{s.partCount} parts · {s.chapterCount} chapters</span>
                </div>
                <div className="pages" />
              </div>
              <div className="book-caption"><strong>{s.title}</strong>{s.blurb.slice(0, 140)}{s.blurb.length > 140 ? "…" : ""}</div>
            </Link>
          ))}
          {!stacks.length && <p className="muted ui">No stacks found. Run <code>npm run build</code> (or <code>npm run dev</code>) to pack them.</p>}
        </div>
        <div className="lib-foot">
          <span><i />Owner-only access</span>
          <span><i />Keys sealed per session</span>
          <span><i />Companion on every page</span>
        </div>
      </main>
    </>
  );
}
