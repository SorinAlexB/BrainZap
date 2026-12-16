# Exercises: 6.3 Browser-facing security: cookies, CORS, CSRF, CSP

1. **Easy: headers check.** Run your app (or the orders frontend) through Mozilla's HTTP Observatory or securityheaders.com and fix every missing header.
2. **Medium: CSRF lab.** Build a tiny "attacker" page on another origin that auto-submits a form to the orders API. Show it works with `SameSite=None` cookies and no token, then fix it with SameSite, an Origin check and a CSRF token.
3. **Medium: CORS lab.** Configure the API to reflect any Origin with credentials and read a logged-in user's orders from the attacker page. Then replace it with an allow list and show the read fails.
4. **Hard: strict CSP.** Add a nonce-based CSP in report-only mode to the orders frontend, collect the violation reports, fix them, and switch to enforcing. Inject a script through a deliberately unsafe field and show the browser blocks it.
5. **Hard: PortSwigger.** Solve three apprentice labs each for CSRF, CORS and XSS in the Web Security Academy.
