# Exercises: 5.3 Rendering strategies and web performance

1. **Easy: pick per route.** List the routes of the orders SaaS and choose a rendering strategy and cache rule for each, with a one-line reason.
2. **Medium: measure.** Add the web-vitals library to send LCP, INP, CLS and TTFB to your observability stack, and build a p75 dashboard per route.
3. **Medium: fix LCP.** Take the slowest public page, find the LCP element, and bring LCP under 2.5 s in WebPageTest on a mid-range mobile profile.
4. **Hard: budget in CI.** Add Lighthouse CI with the budget above, then make a pull request that adds a heavy dependency and confirm the build fails.
