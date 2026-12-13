"use client";
import { useEffect, useState } from "react";
import { IconLogout, IconMoon, IconSun } from "./Icons";

export function ThemeToggle() {
  const [dark, setDark] = useState<boolean | null>(null);
  useEffect(() => {
    const t = document.documentElement.dataset.theme;
    setDark(t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches);
  }, []);
  const flip = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.dataset.theme = next ? "dark" : "light";
    try { localStorage.setItem("bz-theme", next ? "dark" : "light"); } catch {}
  };
  return (
    <button className="icon-btn" onClick={flip} aria-label={dark ? "Light theme" : "Dark theme"} title={dark ? "Light theme" : "Dark theme"}>
      {dark ? <IconSun /> : <IconMoon />}
    </button>
  );
}

export function LogoutButton() {
  return (
    <button
      className="icon-btn"
      title="Sign out"
      aria-label="Sign out"
      onClick={async () => { await fetch("/api/auth/logout", { method: "POST" }); location.href = "/login"; }}
    >
      <IconLogout />
    </button>
  );
}
