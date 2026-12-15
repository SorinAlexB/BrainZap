# 6.8 DAST, API security testing and fuzzing

> Track: **Deep** · Time: ~20 min · Prerequisites: [6.6 Code security in the pipeline](../06-code-security-in-the-pipeline/README.md), [3.2 HTTP API design](../../03-backend-services/02-http-api-design/README.md)
>
> You will be able to: test a running application from the outside with dynamic scanners, test APIs against the OWASP API Security Top 10 (especially broken object-level authorisation), generate attacks from an OpenAPI schema, fuzz parsers and libraries with coverage-guided fuzzers, and fit all of it into CI without flooding teams.

## Why this matters

Static analysis reads code; it cannot see a misconfigured header, a missing authorisation check that depends on data, or a crash that only a strange input triggers. Dynamic testing attacks the running system the way an attacker would. APIs are where most modern breaches start, and the most common API flaw, one user reading another user's object by changing an id, is invisible to most scanners unless you teach them who owns what.

## The essentials

### Three kinds of dynamic testing

```mermaid
flowchart LR
  subgraph Staging["Ephemeral test environment, seeded data, test users A and B"]
    App[Running app and API]:::service
  end
  DAST["DAST scanner<br/>ZAP, Burp, Nuclei"]:::infra -->|"crawl, inject payloads,<br/>check headers and TLS"| App
  API["API tests from OpenAPI<br/>Schemathesis, RESTler"]:::infra -->|"generated requests,<br/>property checks"| App
  Authz["Authorisation tests<br/>user A requests B's ids"]:::infra -->|"expect 403 or 404"| App
  Fuzz["Coverage-guided fuzzing<br/>of parsers and libraries"]:::infra -->|"millions of mutated inputs"| Lib[Parser or library in isolation]:::service
  App -->|"findings: SARIF"| Tri[Triage: dedupe, severity, owner]:::note
  Lib -->|"crashes with reproducers"| Tri
  Tri -->|"tickets and PR comments"| Dev[Team backlog]:::service
  App -.->|"never against production<br/>without approval"| Prod[Production]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Scanners and API tests attack a disposable environment with known test users, fuzzers hammer parsing code in isolation, and every result goes through triage before it reaches a team.*

1. **DAST** (dynamic application security testing): scanners such as ZAP, Burp Suite and Nuclei crawl the app and send attack payloads, finding injection, reflected XSS, missing security headers, cookie flags, exposed files and known-vulnerable components. Run a passive or baseline scan on every deploy to a test environment, and a full active scan nightly.
2. **API security testing**: drive the API from its OpenAPI or GraphQL schema. Schemathesis and RESTler generate thousands of valid and invalid requests and check properties: no 500 errors, responses match the schema, no stack traces, consistent status codes.
3. **Fuzzing**: coverage-guided fuzzers (libFuzzer, AFL++, Go's built-in `go test -fuzz`, Atheris for Python, Jazzer for Java, cargo-fuzz for Rust) mutate inputs to reach new code paths, finding crashes, hangs and memory bugs in parsers, decoders and protocol handlers. OSS-Fuzz runs this continuously for open-source projects.

### The OWASP API Security Top 10 (2023)

The list is dominated by authorisation: **broken object-level authorisation** (BOLA: change `/orders/123` to `/orders/124`), broken authentication, **broken object property-level authorisation** (mass assignment and over-exposed fields), unrestricted resource consumption, **broken function-level authorisation** (a member calls an admin endpoint), unrestricted access to sensitive business flows, server-side request forgery, security misconfiguration, improper inventory management (forgotten old API versions) and unsafe consumption of third-party APIs.

Generic scanners rarely find BOLA because they do not know which objects belong to whom. Write explicit tests: create data as user A, then call every endpoint that takes an id as user B and assert 403 or 404. Generate these tests from the OpenAPI spec so new endpoints are covered automatically ([6.2](../02-authentication-and-authorization/README.md)).

### Making it work in CI

- Test **ephemeral environments** with seeded data and dedicated test users, never shared staging where scans corrupt data, and never production without explicit approval and rate limits.
- Give scanners **authenticated sessions** for each role; unauthenticated scans only see the login page.
- Gate pull requests on a fast baseline and on regressions only; run deep active scans and fuzzing on a schedule.
- Output **SARIF**, deduplicate across tools, assign owners and track time to fix ([6.10](../10-vulnerability-management/README.md)).
- Keep the API inventory current: anything not in the OpenAPI spec is not tested, which is how forgotten `/v1` endpoints get breached.
- Complement with **penetration tests** and bug bounty programmes for the creative, chained attacks tools miss.

## In practice

Schemathesis against an OpenAPI spec in CI, plus a hand-written BOLA test (Python, pytest):

```bash
schemathesis run http://localhost:8080/openapi.json \
  --header "Authorization: Bearer $TOKEN_USER_A" \
  --checks all --max-examples 200 --report junit
```

```python
import pytest

ID_ENDPOINTS = ["/orders/{id}", "/orders/{id}/invoice", "/orders/{id}/refunds"]

@pytest.mark.parametrize("path", ID_ENDPOINTS)
def test_user_b_cannot_read_user_a_objects(client, user_a, user_b, path):
    order = client.as_user(user_a).post("/orders", json={"items": [{"sku": "X1", "qty": 1}]}).json()
    resp = client.as_user(user_b).get(path.format(id=order["id"]))
    assert resp.status_code in (403, 404), f"{path} leaked user A's order to user B"
```

And a Go fuzz test that runs in normal `go test` and fuzzes with `go test -fuzz=FuzzParseMoney`:

```go
func FuzzParseMoney(f *testing.F) {
    f.Add("12.50 EUR")
    f.Fuzz(func(t *testing.T, s string) {
        m, err := ParseMoney(s)
        if err == nil && m.String() != Normalise(s) {
            t.Errorf("round trip changed %q to %q", s, m.String())
        }
    })
}
```

## Production checklist

- [ ] A baseline DAST scan runs on every deploy to a test environment; full scans run nightly with authenticated sessions.
- [ ] The OpenAPI or GraphQL schema is complete and drives generated API tests.
- [ ] Every endpoint that takes an object id has a cross-user authorisation test.
- [ ] Parsers and decoders of untrusted input have fuzz targets running on a schedule.
- [ ] Findings land as SARIF in one triage flow with owners and SLAs.
- [ ] Penetration tests cover what tools cannot, at least yearly and before major launches.

## Common mistakes

- **Unauthenticated scans only.** The scanner reports the login page as secure.
- **Scanning shared staging or production casually.** Payloads create junk data and can trigger real emails or payments.
- **Relying on scanners for authorisation bugs.** BOLA needs tests that know who owns what.
- **Treating every finding as a blocker.** Teams drown and disable the scanner.
- **Undocumented endpoints.** What is not in the spec is not tested and not monitored.

## Summary

- DAST attacks the running app; API testing uses the schema; fuzzing finds crashes in parsing code.
- The OWASP API Top 10 is mostly about authorisation; test cross-user access explicitly.
- Run fast scans per change and deep ones on a schedule, against ephemeral environments with real sessions.
- Route all findings through one triage process and keep the API inventory complete.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Corey Ball, *Hacking APIs* (No Starch Press, 2022).
- Andreas Zeller and colleagues, [*The Fuzzing Book*](https://www.fuzzingbook.org/) (free online).
- OWASP, [API Security Top 10 (2023)](https://owasp.org/API-Security/editions/2023/en/0x00-header/) and [Web Security Testing Guide](https://owasp.org/www-project-web-security-testing-guide/).

### Watch

- [API-schema-based testing with Schemathesis](https://pyvideo.org/europython-2020/api-schema-based-testing-with-schemathesis.html) (EuroPython 2020).

### Reference

- [ZAP](https://www.zaproxy.org/), [Nuclei](https://github.com/projectdiscovery/nuclei), [Schemathesis](https://schemathesis.readthedocs.io/), [RESTler](https://github.com/microsoft/restler-fuzzer).
- Go, [Fuzzing tutorial](https://go.dev/doc/tutorial/fuzz); [OSS-Fuzz](https://google.github.io/oss-fuzz/).
