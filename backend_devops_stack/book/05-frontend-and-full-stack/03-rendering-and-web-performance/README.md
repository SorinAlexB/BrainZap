# 5.3 Rendering strategies and web performance

> Track: **Deep** · Time: ~20 min · Prerequisites: [5.1 Frontend essentials for backend engineers](../01-frontend-essentials/README.md), [3.4 Caching](../../03-backend-services/04-caching/README.md)
>
> You will be able to: choose between client-side rendering, server-side rendering, static generation, incremental regeneration and streaming with server components; measure what users feel with Core Web Vitals; and fix the usual causes of slow pages across the browser, the CDN and the backend.

## Why this matters

Users leave slow pages, and search engines rank by real-user speed. Most slowness a user sees is not the database: it is a large JavaScript bundle, a blank screen while the client fetches data, an unoptimised hero image, or a layout that jumps. Where HTML is produced (browser, server, build or edge) decides how fast the first useful paint is, how much the CDN can cache, and how much load reaches your backend.

## The essentials

### Where the HTML comes from

| Strategy | HTML built | Good for | Costs |
| --- | --- | --- | --- |
| **CSR** (client-side rendering) | In the browser, after JavaScript loads and fetches data | Logged-in apps behind a login, heavy interactivity | Slow first load, blank screen, SEO depends on crawler JS |
| **SSR** (server-side rendering) | On the server per request | Personalised pages that must be fast and indexable | Server load per request, time to first byte depends on data |
| **SSG** (static generation) | At build time | Marketing pages, docs, blogs | Rebuild to change content |
| **ISR / revalidation** | At build, then regenerated in the background after a TTL or on demand | Catalogues and content that change hourly | Brief staleness; framework-specific |
| **Streaming SSR and server components** | On the server, sent in chunks as data resolves; components that need no interactivity ship no JavaScript | Mixed pages: fast shell, slow widgets later | Framework complexity, caching rules to learn |
| **Islands** | Static HTML with small interactive islands hydrated separately | Content sites with some interactivity | Fewer shared-state patterns |

Frameworks such as Next.js, Nuxt, SvelteKit, Remix (React Router), Astro and Angular support several of these per route. Pick per page, not per app: the marketing site static, the product catalogue regenerated, the dashboard client-rendered or streamed.

### The request path, from the user's view

```mermaid
flowchart LR
  B[Browser]:::client -->|"HTML request"| CDN[CDN edge]:::infra
  CDN -->|"cache hit: static or ISR page"| B
  CDN -->|"miss or personalised"| SSR[SSR or server components]:::service
  SSR -->|"parallel data calls"| API[Backend APIs]:::service
  API -->|"queries"| DB[(Database)]:::data
  SSR -->|"stream: shell first, then chunks"| B
  B -->|"hydrate interactive parts,<br/>load images lazily"| B
  SSR -.->|"sequential slow calls:<br/>high time to first byte"| Risk[Slow LCP]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Every page that can be served from the edge skips the backend entirely; for the rest, parallel data calls and streaming get useful content on screen before the slowest call finishes.*

### Measure what users feel: Core Web Vitals

Google's Core Web Vitals, measured at the 75th percentile of real page loads:

- **LCP** (Largest Contentful Paint): when the main content appears. Good: 2.5 s or less.
- **INP** (Interaction to Next Paint): how quickly the page responds to clicks and typing, across the visit. Good: 200 ms or less. INP replaced First Input Delay as a Core Web Vital in March 2024.
- **CLS** (Cumulative Layout Shift): how much content jumps. Good: 0.1 or less.

Collect them from real users (RUM) with the `web-vitals` library or your observability vendor, and in the lab with Lighthouse and WebPageTest. Lab numbers find problems; field numbers tell you whether users have them. Add time to first byte (TTFB) so backend latency is visible in the same dashboard.

### The usual fixes

- **LCP**: serve HTML from the CDN where possible; cut TTFB (cache, parallelise data calls, stream); preload the hero image, serve it in AVIF or WebP at the right size, never lazy-load it; avoid client-side fetch waterfalls for above-the-fold content.
- **INP**: ship less JavaScript (code-split by route, drop unused libraries, prefer server components for static parts); break long tasks; move heavy work off the main thread; debounce expensive handlers.
- **CLS**: set width and height (or aspect ratio) on images and embeds; reserve space for ads and late content; use `font-display` and matching fallback fonts.
- **Everywhere**: HTTP/2 or HTTP/3, compression (Brotli), long cache lifetimes for fingerprinted assets, a performance budget enforced in CI.

## In practice

A performance budget in CI with Lighthouse CI (`lighthouserc.json`):

```json
{
  "ci": {
    "collect": { "url": ["http://localhost:3000/", "http://localhost:3000/products/42"], "numberOfRuns": 3 },
    "assert": {
      "assertions": {
        "largest-contentful-paint": ["error", { "maxNumericValue": 2500 }],
        "cumulative-layout-shift": ["error", { "maxNumericValue": 0.1 }],
        "total-blocking-time": ["warn", { "maxNumericValue": 200 }],
        "resource-summary:script:size": ["error", { "maxNumericValue": 250000 }]
      }
    }
  }
}
```

Total blocking time is a lab proxy for INP; real INP comes from field data.

## Production checklist

- [ ] Each route has a deliberate rendering strategy and caching rule.
- [ ] Core Web Vitals are collected from real users and shown with TTFB per route.
- [ ] Hero images are sized, modern-format and preloaded; other images are lazy.
- [ ] JavaScript is split by route and a bundle budget fails CI when exceeded.
- [ ] Server-side data calls run in parallel, with timeouts and streaming for slow parts.

## Common mistakes

- **CSR for public pages.** A blank screen until 1 MB of JavaScript runs, then a fetch waterfall.
- **SSR without caching.** Every anonymous visit renders the same page again.
- **Lazy-loading the LCP image.** The most important image arrives last.
- **Optimising lab scores only.** Users on mid-range phones and slow networks see something else.
- **Hydrating everything.** Static content pays the cost of interactivity it does not have.

## Summary

- Choose CSR, SSR, SSG, ISR, streaming or islands per route, by personalisation, freshness and interactivity.
- Serve from the edge when you can; parallelise and stream when you cannot.
- Measure LCP, INP and CLS from real users, plus TTFB for the backend's share.
- Ship less JavaScript, size and prioritise images, reserve space, and enforce a budget in CI.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- web.dev, [Web Vitals](https://web.dev/articles/vitals) and [Interaction to Next Paint is officially a Core Web Vital](https://web.dev/blog/inp-cwv-launch) (2024).
- Lydia Hallie and Addy Osmani, [Patterns.dev](https://www.patterns.dev/): free book on rendering and performance patterns.
- Ilya Grigorik, [*High Performance Browser Networking*](https://hpbn.co/) (O'Reilly, 2013, free online).

### Watch

- Jake Archibald and Surma, "HTTP 203" series on the Chrome for Developers YouTube channel.

### Reference

- [web-vitals library](https://github.com/GoogleChrome/web-vitals), [Lighthouse CI](https://github.com/GoogleChrome/lighthouse-ci), [WebPageTest](https://www.webpagetest.org/).
