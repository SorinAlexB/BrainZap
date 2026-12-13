import Link from "next/link";
import { redirect } from "next/navigation";
import { LogoutButton, ThemeToggle } from "@/components/Chrome";
import { Bolt } from "@/components/Icons";
import { listStacks } from "@/lib/content";
import { currentSession } from "@/lib/request";

export const dynamic = "force-dynamic";

export default async function Library() {
  if (!(await currentSession())) redirect("/login");
  const stacks = await listStacks();
  return (
    <>
      <header className="topbar">
        <Link href="/" className="brand"><img src="/icon.svg" alt="" />BrainZap</Link>
        <span className="spacer" />
        <ThemeToggle />
        <LogoutButton />
      </header>
      <main className="library">
        <div className="ui faint" style={{ fontSize: 12, letterSpacing: ".18em", textTransform: "uppercase" }}>Your library</div>
        <h1>Pick a stack and start reading.</h1>
        <p className="muted" style={{ fontSize: 18, maxWidth: 640, lineHeight: 1.6 }}>
          Each stack opens like a book. A study companion sits beside every page, already familiar with the chapter you&apos;re on.
        </p>
        <div className="shelf">
          {stacks.map((s) => (
            <Link key={s.id} href={`/read/${s.id}`} className="book3d" aria-label={`Open ${s.title}`}>
              <div className="tome">
                <div className="spine" />
                <div className="cover">
                  <span className="kicker">BrainZap stack</span>
                  <h2>{s.title}</h2>
                  <span style={{ fontSize: 14, opacity: .85, lineHeight: 1.4 }}>{s.subtitle}</span>
                  <Bolt className="bolt" />
                  <span className="meta">{s.partCount} parts · {s.chapterCount} chapters</span>
                </div>
                <div className="pages" />
              </div>
              <div className="book-caption"><strong>{s.title}</strong>{s.blurb.slice(0, 140)}{s.blurb.length > 140 ? "…" : ""}</div>
            </Link>
          ))}
          {!stacks.length && <p className="muted ui">No stacks found. Run <code>npm run build</code> (or <code>npm run dev</code>) to pack them.</p>}
        </div>
      </main>
    </>
  );
}
