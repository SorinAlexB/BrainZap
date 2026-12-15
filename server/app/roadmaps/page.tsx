import Link from "next/link";
import { redirect } from "next/navigation";
import { LogoutButton, ThemeToggle } from "@/components/Chrome";
import { Crest } from "@/components/Icons";
import { Roadmaps } from "@/components/Roadmaps";
import { getRoadmaps } from "@/lib/roadmaps";
import { currentSession } from "@/lib/request";

export const dynamic = "force-dynamic";
export const metadata = { title: "Roadmaps · BrainZap" };

export default async function RoadmapsPage() {
  if (!(await currentSession())) redirect("/login");
  const data = await getRoadmaps();
  return (
    <>
      <header className="topbar">
        <Link href="/" className="brand"><Crest id="brand" /><span>BrainZap<small>Back to library</small></span></Link>
        <span className="spacer" />
        <ThemeToggle />
        <LogoutButton />
      </header>
      {data.roadmaps.length
        ? <Roadmaps data={data} />
        : <main className="library"><p className="muted ui">No roadmaps found. Run <code>npm run build</code> to pack them.</p></main>}
    </>
  );
}
