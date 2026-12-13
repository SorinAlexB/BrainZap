const s = { width: 18, height: 18, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
export const IconMenu = () => <svg {...s}><path d="M4 6h16M4 12h16M4 18h10" /></svg>;
export const IconBook = () => <svg {...s}><path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z" /><path d="M4 21V5" /><path d="M9 7h6" /></svg>;
export const IconChat = () => <svg {...s}><path d="M21 12a8 8 0 0 1-11.8 7L4 20l1.1-4.6A8 8 0 1 1 21 12z" /><path d="M8.5 11h.01M12 11h.01M15.5 11h.01" /></svg>;
export const IconSide = () => <svg {...s}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M15 4v16" /></svg>;
export const IconSun = () => <svg {...s}><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></svg>;
export const IconMoon = () => <svg {...s}><path d="M20 14.5A8 8 0 1 1 9.5 4 6.5 6.5 0 0 0 20 14.5z" /></svg>;
export const IconGear = () => <svg {...s}><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" /></svg>;
export const IconClose = () => <svg {...s}><path d="M6 6l12 12M18 6 6 18" /></svg>;
export const IconSend = () => <svg {...s}><path d="M5 12h14M13 6l6 6-6 6" /></svg>;
export const IconStop = () => <svg {...s}><rect x="7" y="7" width="10" height="10" rx="1.5" /></svg>;
export const IconTrash = () => <svg {...s}><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" /></svg>;
export const IconLogout = () => <svg {...s}><path d="M15 4h3a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-3M10 17l5-5-5-5M15 12H3" /></svg>;
export const Bolt = (p: { className?: string }) => (
  <svg className={p.className} viewBox="0 0 40 40" fill="none"><circle cx="20" cy="20" r="19" stroke="currentColor" strokeOpacity=".35" /><path d="M22.5 8 13 22h6l-2 10 10-15h-6l1.5-9z" fill="#e8a05a" /></svg>
);

/** Gold-foil monogram: a bolt inside a fine ring. Gradient ids are per-instance so several can share a page. */
export const Monogram = ({ id = "m" }: { id?: string }) => (
  <svg viewBox="0 0 40 40" fill="none" aria-hidden>
    <defs>
      <linearGradient id={`g-${id}`} x1="8" y1="4" x2="32" y2="36" gradientUnits="userSpaceOnUse">
        <stop offset="0" stopColor="#f6e2b0" /><stop offset=".45" stopColor="#d4b06a" /><stop offset=".7" stopColor="#a8823f" /><stop offset="1" stopColor="#ecd398" />
      </linearGradient>
    </defs>
    <path d="M23 4 11 22h7.5L16 36l13-19h-7.5L23 4z" fill={`url(#g-${id})`} />
  </svg>
);

export const Crest = ({ id }: { id?: string }) => <span className="crest"><Monogram id={id} /></span>;
