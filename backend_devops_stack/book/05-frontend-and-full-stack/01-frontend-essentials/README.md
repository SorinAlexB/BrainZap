# 5.1 Frontend essentials for backend engineers

> Track: **Core** · Time: ~20 min · Prerequisites: [1.1 How the web works: DNS, TCP, TLS, HTTP](../../01-foundations/01-how-the-web-works/README.md)
>
> You will be able to: read and change a modern React and TypeScript frontend, keep pages accessible, manage server state and forms without reinventing caching, and test the frontend at the right level.

## Why this matters

Backend engineers ship features that end in a screen. If you cannot read the frontend, every API change becomes a meeting, and bugs at the boundary (a missing loading state, a form that double-submits, a page that only works with a mouse) fall between teams. You do not need to be a frontend specialist; you need enough to build an honest full-stack feature and review the other half.

## The essentials

### The platform first: HTML, CSS, accessibility

- **Semantic HTML** gives you behaviour for free: `<button>` is focusable and works with the keyboard; a `<div onclick>` is not. Use `<label for>` on every input, headings in order, `<nav>`, `<main>`, lists for lists.
- **Accessibility** (WCAG 2.2, level AA as the usual target): everything works by keyboard, focus is visible, colour contrast is at least 4.5:1 for normal text, images have `alt` text, and errors are announced, not only shown in red. Use ARIA attributes only when no native element does the job.
- **CSS layout**: Flexbox for one dimension, Grid for two. Design mobile first with media queries. Utility CSS (Tailwind) and component libraries are common; the box model and the cascade still apply.

### TypeScript and React in one page

TypeScript adds types to JavaScript; turn on `strict`. React builds the UI from **components**: functions that take **props** and return markup. **State** (`useState`) is data that changes the screen; **effects** (`useEffect`) synchronise with the outside world. Keep components small and derive values instead of storing copies of them.

```mermaid
flowchart LR
  subgraph BROWSER["Browser"]
    UI[Components render from state]:::client
    SS[Server state cache: TanStack Query or SWR]:::client
    LS[Local UI state: useState, URL]:::client
    UI -->|"reads"| SS
    UI -->|"reads, updates"| LS
    UI -->|"mutation on submit"| SS
  end
  SS -->|"GET /api/orders, cached and refetched"| API[Backend API]:::service
  SS -->|"POST /api/orders with idempotency key"| API
  API -->|"4xx problem+json"| SS
  SS -.->|"invalidate after success"| SS
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
```

*Data from the server lives in a server-state cache that fetches, caches and invalidates; only purely visual state lives in components or the URL.*

The single most useful idea: **server state is not UI state**. Data that comes from the API belongs in a library such as TanStack Query or SWR, which handles caching, deduplication, retries, loading and error states and refetching. Global stores (Redux, Zustand) are for genuinely client-side state; filters and pagination often belong in the URL so links can be shared.

### Forms and the API boundary

- Validate on the client for fast feedback and **always again on the server**; share the schema where you can ([5.2](../02-api-contracts-and-typed-clients/README.md)).
- Disable the submit button while a request is in flight and send an idempotency key, so a double click does not create two orders.
- Show loading, empty and error states for every request; map problem+json errors to field messages.

### Frameworks and rendering

Next.js, Remix/React Router, Nuxt and SvelteKit add routing, server-side rendering and data loading on the server. They decide where each page is rendered (server, build time, or browser); that choice affects performance, SEO and caching ([5.3](../03-rendering-and-web-performance/README.md)).

### Testing the frontend

Unit-test pure logic; test components the way users use them (Testing Library: find by role and label, click, type); run a few end-to-end tests of critical journeys in a real browser (Playwright); and run an automated accessibility check (axe) in CI. Mock the network at the boundary (Mock Service Worker) rather than mocking components.

## In practice

A list and a create form with TanStack Query and an idempotency key:

```tsx
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";

export function Orders() {
  const qc = useQueryClient();
  const orders = useQuery({ queryKey: ["orders"], queryFn: () => api.get<Order[]>("/api/orders") });
  const create = useMutation({
    mutationFn: (input: NewOrder) =>
      api.post<Order>("/api/orders", input, { headers: { "Idempotency-Key": crypto.randomUUID() } }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["orders"] }),
  });

  if (orders.isPending) return <p aria-live="polite">Loading orders…</p>;
  if (orders.isError) return <p role="alert">Could not load orders. Try again.</p>;
  return (
    <section aria-labelledby="orders-h">
      <h2 id="orders-h">Orders</h2>
      {orders.data.length === 0 ? <p>No orders yet.</p> : <OrderTable rows={orders.data} />}
      <OrderForm disabled={create.isPending} onSubmit={(v) => create.mutate(v)} error={create.error} />
    </section>
  );
}
```

## Production checklist

- [ ] Every interactive element is reachable and usable by keyboard, with visible focus.
- [ ] Forms have labels, validate on client and server, and show server errors per field.
- [ ] Every request has loading, empty and error states.
- [ ] Mutations cannot be double-submitted (disabled button plus idempotency key).
- [ ] Server data lives in a server-state cache, not copied into global stores.
- [ ] CI runs type checks, component tests, a few Playwright journeys and an accessibility scan.

## Common mistakes

- **`div` buttons.** Not focusable, not announced, not usable by keyboard.
- **Copying API data into global state** and then fighting stale copies.
- **Client-only validation.** Anyone can call the API directly.
- **`useEffect` for everything.** Fetching, deriving and syncing in effects causes loops and race conditions; derive values and use a data library.
- **Testing implementation details.** Tests that break on every refactor; test what the user sees.

## Summary

- Semantic HTML and WCAG AA basics make pages usable for everyone and cost little.
- React components render from state; keep server state in TanStack Query or SWR.
- Validate on both sides, prevent double submits, and show every state of a request.
- Test like a user, plus a few end-to-end journeys and an accessibility scan.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- MDN, [Learn web development](https://developer.mozilla.org/en-US/docs/Learn_web_development): HTML, CSS, JavaScript and accessibility from the basics.
- [react.dev Learn](https://react.dev/learn), especially "You Might Not Need an Effect".
- Dan Vanderkam, *Effective TypeScript*, 2nd edition (O'Reilly, 2024).

### Watch

- Kent C. Dodds, talks and articles on testing user behaviour with Testing Library ([testing-library.com](https://testing-library.com/docs/guiding-principles)).

### Reference

- W3C, [WCAG 2.2](https://www.w3.org/TR/WCAG22/) and the [WAI-ARIA Authoring Practices](https://www.w3.org/WAI/ARIA/apg/).
- [TanStack Query documentation](https://tanstack.com/query/latest), [TypeScript handbook](https://www.typescriptlang.org/docs/handbook/intro.html), [Playwright](https://playwright.dev/docs/intro).
