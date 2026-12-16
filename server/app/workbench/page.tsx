import Link from "next/link";
import { redirect } from "next/navigation";
import { LogoutButton, ThemeToggle } from "@/components/Chrome";
import { Crest } from "@/components/Icons";
import { Workbench } from "@/components/Workbench";
import { currentSession } from "@/lib/request";

export const dynamic = "force-dynamic";
export const metadata = { title: "Workbench · BrainZap" };

export default async function WorkbenchPage() {
  if (!(await currentSession())) redirect("/login");
  return (
    <>
      <header className="topbar">
        <Link href="/" className="brand"><Crest id="brand" /><span>BrainZap<small>Back to library</small></span></Link>
        <span className="spacer" />
        <ThemeToggle />
        <LogoutButton />
      </header>
      <Workbench />
    </>
  );
}
