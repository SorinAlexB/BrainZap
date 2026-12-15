# Exercises: 7.2 Application security and the OWASP Top 10

1. **Easy: grep for injection.** Search the orders service for every raw SQL string and every shell call. Make sure each is parameterised or allow-listed, and add a Semgrep or CodeQL scan to CI.
2. **Medium: attack yourself.** Complete the PortSwigger Web Security Academy labs on SQL injection and SSRF (the apprentice level is enough). Write down which of your own endpoints have the same shape.
3. **Medium: an SSRF-safe fetcher.** Implement "import product image from URL" that resolves the host, rejects private, loopback and link-local addresses at connect time, disallows redirects to such addresses, limits size and time, and only accepts image content types. Write tests for `http://169.254.169.254/` and a DNS name that resolves to `127.0.0.1`.
4. **Hard: threat model.** Draw the data flow of "place order and pay" with trust boundaries. Use STRIDE to list at least eight threats, and for each, the control that addresses it or a ticket to add one.
