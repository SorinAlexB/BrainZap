# Exercises: 1.1 How the web works: DNS, TCP, TLS, HTTP

1. **Easy: look up records.** Use `dig` to find the A, AAAA, MX and NS records and their TTLs for a domain you use. Which records would you change to move the website to a new host?
2. **Easy: time the phases.** Use the `curl -w` command from the chapter against three sites: one near you, one on another continent, and your own service. Explain the differences in connect and TLS times using RTT.
3. **Medium: connection reuse.** Write a small program that makes 200 HTTPS requests to the same host, first with a new client per request, then with one shared client. Measure total time and count connections with `ss -tan`. Explain the result.
4. **Hard: certificate expiry monitor.** Write a script that takes a list of hostnames and prints the days until each certificate expires, exiting non-zero if any is under 14 days. How would you run it on a schedule and alert on failure?
