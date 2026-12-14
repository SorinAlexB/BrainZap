import ReactMarkdown, { type Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import rehypeRaw from "rehype-raw";
import rehypeSanitize, { defaultSchema } from "rehype-sanitize";
import rehypeSlug from "rehype-slug";
import remarkGfm from "remark-gfm";
import { posix } from "node:path";
import type { Stack } from "@/lib/content";

// The book's own markdown may contain a few inline HTML tags (<br>, <sup>, <details>).
// Everything else is stripped by the sanitizer; no scripts, no event handlers, no iframes.
const schema = {
  ...defaultSchema,
  tagNames: [...(defaultSchema.tagNames ?? []), "details", "summary"],
  attributes: { ...defaultSchema.attributes, code: [["className", /^language-./]] },
};

type Where = { stack: Stack; part: string; slug: string };

/** Turns a link inside the book into a reader URL, or null if it points at a file the reader can't show. */
export function resolveBookLink(href: string, { stack, part, slug }: Where): string | null {
  if (/^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith("//")) return href;
  if (href.startsWith("#")) return href;
  const [path, hash = ""] = href.split("#");
  const here = slug === "index" ? `book/${part}/README.md` : `book/${part}/${slug}/README.md`;
  const target = posix.normalize(posix.join(posix.dirname(here), path));
  const anchor = hash ? `#${hash}` : "";
  let m = target.match(/^book\/([^/]+)\/([^/]+)\/(README\.md)?$/);
  if (m && stack.parts.some((p) => p.id === m![1] && p.chapters.some((c) => c.slug === m![2]))) return `/read/${stack.id}/${m[1]}/${m[2]}${anchor}`;
  m = target.match(/^book\/([^/]+)\/(README\.md)?$/);
  if (m && stack.parts.some((p) => p.id === m![1])) return `/read/${stack.id}/${m[1]}/index${anchor}`;
  m = target.match(/^book\/([^/]+)\/([^/]+)\/exercises\.md$/);
  if (m) return `/read/${stack.id}/${m[1]}/${m[2]}?tab=exercises`;
  return null;
}

export function Markdown({ source, where }: { source: string; where: Where }) {
  const components: Components = {
    a({ href, children, node: _n, ...rest }) {
      const to = href ? resolveBookLink(href, where) : null;
      if (!to) return <span className="dead-link" title={href ? `In the repository: ${href}` : undefined}>{children}</span>;
      const external = /^https?:/i.test(to);
      return external
        ? <a {...rest} href={to} className="ext" target="_blank" rel="noopener noreferrer nofollow">{children}</a>
        : <a {...rest} href={to}>{children}</a>;
    },
    // Remote images are never loaded: in the book they only appear as examples of data-leaking injections.
    img({ alt, src }) {
      return <span className="img-blocked" title={typeof src === "string" ? src : undefined}>image: {alt || "untitled"} (not loaded)</span>;
    },
  };
  return (
    <div className="prose">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeRaw, [rehypeSanitize, schema], rehypeSlug, [rehypeHighlight, { detect: false, ignoreMissing: true }]]}
        components={components}
      >
        {source}
      </ReactMarkdown>
    </div>
  );
}
