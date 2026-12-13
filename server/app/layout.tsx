import type { Metadata, Viewport } from "next";
import { headers } from "next/headers";
import { Cormorant_Garamond, Inter_Tight, JetBrains_Mono, Literata } from "next/font/google";
import "./globals.css";

const display = Cormorant_Garamond({ subsets: ["latin", "latin-ext"], weight: ["400", "500", "600", "700"], style: ["normal", "italic"], variable: "--font-display" });
const ui = Inter_Tight({ subsets: ["latin", "latin-ext"], variable: "--font-ui-face" });
const serif = Literata({ subsets: ["latin", "latin-ext"], variable: "--font-serif" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono" });

export const metadata: Metadata = {
  title: "BrainZap Library",
  description: "A private reading room for BrainZap stacks.",
  robots: { index: false, follow: false },
};
export const viewport: Viewport = { themeColor: "#08080a" };

// Dark is the house style; a saved "light" (ivory) choice is applied before paint so it never flashes. Carries this request's CSP nonce.
const themeScript = `try{var t=localStorage.getItem("bz-theme");if(t)document.documentElement.dataset.theme=t}catch(e){}`;

export default async function RootLayout({ children }: { children: React.ReactNode }) {
  const nonce = (await headers()).get("x-nonce") ?? undefined;
  return (
    <html lang="en" className={`${display.variable} ${serif.variable} ${mono.variable} ${ui.variable}`} data-theme="dark" suppressHydrationWarning>
      <head>
        <script nonce={nonce} dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
