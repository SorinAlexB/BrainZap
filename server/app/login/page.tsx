import { redirect } from "next/navigation";
import { setupProblems } from "@/lib/config";
import { currentSession } from "@/lib/request";
import { LoginForm } from "./LoginForm";

export const dynamic = "force-dynamic";

export default async function LoginPage() {
  if (await currentSession()) redirect("/");
  const problems = setupProblems();
  return (
    <main className="login-wrap">
      <div className="login-card">
        <div className="ui faint" style={{ fontSize: 12, letterSpacing: ".16em", textTransform: "uppercase" }}>BrainZap · private library</div>
        <h1>Welcome back</h1>
        <p className="muted ui" style={{ margin: 0, fontSize: 14 }}>This reading room has a single owner. Sign in to open your stacks.</p>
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
      </div>
    </main>
  );
}
