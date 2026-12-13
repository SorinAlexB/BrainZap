import { redirect } from "next/navigation";
import { setupProblems } from "@/lib/config";
import { currentSession } from "@/lib/request";
import { LoginForm } from "./LoginForm";
import { Crest } from "@/components/Icons";

export const dynamic = "force-dynamic";

export default async function LoginPage() {
  if (await currentSession()) redirect("/");
  const problems = setupProblems();
  return (
    <main className="login-wrap">
      <div className="login-card">
        <Crest id="login" />
        <div className="eyebrow">BrainZap · Private library</div>
        <h1>Welcome <em>back</em></h1>
        <p className="muted" style={{ margin: 0, fontSize: 15.5, lineHeight: 1.6 }}>This reading room has a single owner.<br />Sign in to open your stacks.</p>
        {problems.length ? (
          <div className="setup ui" style={{ marginTop: 22, fontSize: 14 }}>
            <div className="error">The server isn&apos;t set up yet, so nobody can sign in.</div>
            <ul>{problems.map((p) => <li key={p}>{p}</li>)}</ul>
            <p>On your computer, in the <code>server</code> folder:</p>
            <pre>npm install{"\n"}npm run setup</pre>
            <p className="muted">For Vercel, <code>npm run setup -- --vercel</code> prints the environment variables to add.</p>
          </div>
        ) : (
          <LoginForm needsCode={Boolean(process.env.OWNER_TOTP_SECRET)} />
        )}
        <div className="login-foot"><i />Owner-only · encrypted session</div>
      </div>
    </main>
  );
}
