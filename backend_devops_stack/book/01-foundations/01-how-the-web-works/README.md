# 1.1 How the web works: DNS, TCP, TLS, HTTP

> Track: **Core** · Time: ~40 min · Prerequisites: [0.2 What production-ready means](../../00-start-here/02-what-production-ready-means/README.md)
>
> You will be able to: trace a request through DNS, TCP, TLS and HTTP, estimate the round trips each costs, and choose sensible settings for connection reuse, timeouts and TLS.

## Why this matters

A team moves its API to a new load balancer and half the clients keep hitting the old IP for an hour: DNS caching and TTLs. Another team sees p99 latency triple after adding a service in another region: each new connection pays TCP and TLS handshakes across an ocean. A third finds their service out of ports: no connection reuse. All three are protocol basics.

## The essentials

### The journey of one request

```mermaid
sequenceDiagram
  participant C as Client
  participant R as DNS resolver
  participant S as Server
  C->>R: A/AAAA query for api.example.com
  R-->>C: 203.0.113.10 (TTL 300 s)
  C->>S: TCP SYN
  S-->>C: SYN-ACK
  C->>S: ACK + TLS ClientHello
  S-->>C: ServerHello, certificate, Finished
  C->>S: HTTP request (encrypted)
  S-->>C: HTTP response
```

Before the first byte of HTTP, a fresh HTTPS connection over TCP with TLS 1.3 costs about 2 round trips (1 for TCP, 1 for TLS), plus the DNS lookup if it is not cached. With a 100 ms round trip time (RTT), that is 200 ms of pure waiting. Reusing connections removes it.

### DNS

DNS maps names to records. The ones you will use: **A** (IPv4 address), **AAAA** (IPv6), **CNAME** (alias to another name), **MX** (mail), **TXT** (verification, SPF), **NS** (which servers are authoritative). Every answer has a **TTL**: resolvers and clients may cache it that long. Lower the TTL a day before a planned migration, not during it. Some clients (notably older JVM settings) cache longer than the TTL says.

### TCP

TCP gives a reliable, ordered byte stream over an unreliable network, using a three-way handshake, acknowledgements, retransmission and congestion control. Consequences for backends:

- A new connection costs one RTT before data, and starts slowly (congestion window), so short-lived connections are slow.
- Each connection holds a socket and a file descriptor on both ends. A client that opens a new connection per request can exhaust ephemeral ports (connections in `TIME_WAIT` linger for a while after close).
- Use connection pools for databases and keep-alive for HTTP.

### TLS

TLS encrypts and authenticates the connection. The server presents a certificate chain; the client checks it was issued by a trusted certificate authority for this hostname and has not expired. TLS 1.3 (RFC 8446, 2018) needs one round trip for a full handshake, versus two for TLS 1.2. Certificates expire: automate renewal with ACME (the protocol Let's Encrypt uses), and alert well before expiry. Mutual TLS (mTLS) also authenticates the client, and is common between services (chapter 8.8).

### HTTP

HTTP semantics (methods, status codes, headers, caching) are defined once in RFC 9110 and shared by all versions.

| Version | Transport | Key property |
| --- | --- | --- |
| HTTP/1.1 | TCP | One request at a time per connection; browsers open several connections |
| HTTP/2 | TCP | Many concurrent streams multiplexed on one connection; binary framing; header compression |
| HTTP/3 | QUIC over UDP | Multiplexing without TCP head-of-line blocking; faster handshakes; survives network changes |

HTTP/2's multiplexing still suffers when a TCP packet is lost, because every stream waits for the retransmission; QUIC (RFC 9000) fixes that by doing streams and loss recovery itself.

### Where latency goes

| Step | Typical cost |
| --- | --- |
| DNS lookup (uncached) | one or more RTTs to the resolver chain |
| TCP handshake | 1 RTT |
| TLS 1.3 handshake | 1 RTT (0 on resumption with 0-RTT, with replay caveats) |
| Request and response | at least 1 RTT, plus server time and transfer time |

Physics sets a floor: light in fibre covers about 200 km per millisecond, so a transatlantic RTT is rarely under 60 to 70 ms. Put chatty services close together, and reuse connections.

## In practice

```bash
# Which records and TTLs does a name have?
dig +noall +answer api.example.com A
# Time each phase of an HTTPS request
curl -o /dev/null -s -w 'dns %{time_namelookup}s  connect %{time_connect}s  tls %{time_appconnect}s  first-byte %{time_starttransfer}s  total %{time_total}s\n' https://example.com/
# Inspect a certificate chain and its expiry
openssl s_client -connect example.com:443 -servername example.com </dev/null 2>/dev/null | openssl x509 -noout -subject -issuer -enddate
```

## Production checklist

- [ ] HTTP clients reuse connections (keep-alive, pooled clients created once, not per request).
- [ ] Every outbound call has a connect timeout and a request timeout.
- [ ] TLS certificates renew automatically, and an alert fires at least two weeks before expiry.
- [ ] Only TLS 1.2 and 1.3 are enabled at the edge.
- [ ] DNS TTLs are lowered ahead of planned migrations.
- [ ] Services that talk a lot are deployed in the same region.

## Common mistakes

- **A new HTTP client per request.** Each one opens fresh TCP and TLS connections. Create the client once and share it.
- **No timeouts.** Many libraries default to waiting forever. One slow dependency then holds every worker.
- **Changing DNS and expecting instant cut-over.** Old answers live in caches until their TTL expires, sometimes longer.
- **Letting a certificate expire.** It remains one of the most common causes of complete outages. Automate and alert.
- **Ignoring RTT.** A loop of 20 sequential calls to a service 80 ms away costs 1.6 s before any work.

## Summary

- A fresh HTTPS connection costs DNS plus about 2 RTTs (TCP and TLS 1.3) before the request; reuse connections.
- DNS answers are cached for their TTL; plan migrations around it.
- TLS authenticates the server with a certificate chain; automate renewal with ACME and alert on expiry.
- HTTP/2 multiplexes streams on one TCP connection; HTTP/3 runs over QUIC to avoid TCP head-of-line blocking.
- Distance sets a latency floor: keep chatty services together.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Ilya Grigorik, [*High Performance Browser Networking*](https://hpbn.co/) (O'Reilly, 2013), free online. The best single explanation of TCP, TLS and HTTP performance; its HTTP/2 chapter is still accurate.
- James F. Kurose and Keith W. Ross, *Computer Networking: A Top-Down Approach*, 8th ed. (Pearson, 2020). The standard textbook if you want the full picture.
- Cloudflare Learning Center, [What is DNS?](https://www.cloudflare.com/learning/dns/what-is-dns/) and [What is HTTP/3?](https://www.cloudflare.com/learning/performance/what-is-http3/). Clear, short, accurate.
- Julia Evans, [wizardzines.com](https://wizardzines.com/): illustrated zines on DNS, HTTP and networking tools.

### Watch

- Hussein Nasser, [YouTube channel](https://www.youtube.com/@hnasr): long, detailed videos on TCP, TLS, HTTP/2, HTTP/3 and proxies, by a backend engineer.

### Reference

- MDN Web Docs, [HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP).
- RFC 9110 [HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110), RFC 9113 [HTTP/2](https://www.rfc-editor.org/rfc/rfc9113), RFC 9114 [HTTP/3](https://www.rfc-editor.org/rfc/rfc9114), RFC 9000 [QUIC](https://www.rfc-editor.org/rfc/rfc9000), RFC 8446 [TLS 1.3](https://www.rfc-editor.org/rfc/rfc8446).
- Let's Encrypt, [How It Works](https://letsencrypt.org/how-it-works/).
