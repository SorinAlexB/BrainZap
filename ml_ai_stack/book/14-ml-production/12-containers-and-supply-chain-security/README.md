# 14.12 Containers, secrets and supply-chain security

> Track: **Deep** · Time: ~100 min · Prerequisites: [14.6 Model serving](../06-model-serving/README.md), [14.9 MLOps pipelines and CI/CD](../09-mlops-pipelines-and-ci-cd/README.md), [14.11 Command-line tools and packaging](../11-command-line-tools-and-packaging/README.md)
>
> You will be able to: explain an image as an ordered stack of content-addressed layers and order a Dockerfile so rebuilds are cheap, show why deleting a file in a later layer does not shrink an image, tell a tag from a digest, lint a Dockerfile and scan pinned dependencies against an advisory list with a severity gate, load a secret without leaking it into logs or code, find secrets with patterns plus entropy, protect a model endpoint with a bearer token (401 versus 403), and audit a permission list for least privilege.

**Origin.** Linux gained the kernel features containers rest on (namespaces to give a process its own view of the system, control groups to limit what it may use) over the 2000s; Docker, released in 2013, packaged them with a layered image format and a registry, and [Merkel (2014)](#references) is the standard short introduction. The security habits are older. [Saltzer and Schroeder (1975)](#references) stated least privilege ("every program and every user should operate using the least set of privileges necessary"), and the entropy used to spot random-looking secrets is [Shannon's (1948)](#references) measure of information. The practice of scanning the packages inside an image against a vulnerability list, and of attesting how an artifact was built, is organised today by frameworks such as [SLSA](#references).

## Why this matters

A model that works on your laptop must run the same way on a server you do not control. A container image is the unit that moves: one file that holds the code, the libraries and the operating-system pieces, so "it works on my machine" becomes "it works from this image". It also becomes the unit that gets attacked. Images are shipped with known-vulnerable libraries, run as the administrator, carry an API key that was "temporarily" put in an environment variable, and are rebuilt from whatever a tag happens to point to this week. Most real incidents involving ML services were not clever attacks on a model; they were a leaked key, an exposed endpoint with no authentication, or an old dependency. This chapter builds, in miniature and with only the standard library, the checks that catch those mistakes before release. Docker itself is not available in this book's environment, so real commands and a real Dockerfile are shown as text, and the behaviour they rely on is modelled in code.

## Intuition

An **image** is a read-only stack of **layers**. Each Dockerfile instruction that changes files (`COPY`, `RUN`) adds one layer on top of the previous one, and each layer is named by a hash of its content and its parent. A **container** is a running instance of an image: the stack plus a thin writable layer on top and an isolated process. Because layers are named by content, two images that begin the same way share their first layers on disk and over the network, and the builder can skip any step whose inputs have not changed.

```mermaid
flowchart BT
  A["layer 1: base image<br>python:3.12-slim"] --> B["layer 2: requirements.txt"]
  B --> C["layer 3: pip install<br>(slow, large)"]
  C --> D["layer 4: your code<br>(changes every day)"]
  D --> E["container: image + writable layer"]
```

Two consequences drive almost everything here. First, **order matters**: put what changes rarely (dependencies) below what changes often (code), so an edit to the code rebuilds only the top layer. Second, **layers only add**: a later layer that deletes a file hides it but cannot remove it from the layer that wrote it, so the image keeps its size, and a secret copied in one step and deleted in the next is still in the image for anyone who unpacks it.

## The idea, precisely

**Layer id.** For a step with identity `s` on top of a parent with id `p`, the id is a hash of `p` and `s`. A `COPY` step's identity includes the hash of the files it copies; a `RUN` step's identity is its command text only (the builder cannot know what it would produce without running it). If a layer's id is already in the cache, it is reused. A change in any step changes the parent id of every later step, so everything after the first change is rebuilt.

**Digest versus tag.** An image **digest** (`sha256:...`) is a hash of the image content: it names exactly one image forever. A **tag** (`app:prod`, `python:3.12`) is a label a registry lets its owner move. Deploying by tag means "whatever the label points to now"; deploying by digest means "exactly this". Reproducibility and rollbacks want digests; humans want tags; pipelines record the digest that a tag pointed to at test time and deploy that.

**The recipe's weak points.** A short list covers most of the damage: an unpinned base image (`FROM python`, or `:latest`) so the base changes under you; running as root (no `USER`); a secret in `ENV` or `ARG`, which is stored in the image's metadata; `ADD` where `COPY` is meant; `pip install` without `--no-cache-dir`, which leaves the download cache in a layer; `apt-get install` without removing the package lists in the same `RUN`; and copying the whole source tree before installing dependencies, which re-runs the install on every code edit. A **linter** reads the recipe and reports these.

**The supply chain.** An image contains many packages you did not write. A **vulnerability scanner** compares the exact versions installed against a database of advisories, each saying which versions are affected, what was fixed where, and how severe it is. A **severity gate** turns the list into a decision: fail the build if anything at or above, say, `high` is present. The list changes every day while your image does not, so an image that passed last month can fail today; scanning belongs in the pipeline and also on what is already deployed. A **software bill of materials** (SBOM) is the machine-readable list of what an image contains, which makes that comparison possible later; **signing** an image proves who built it.

**Secrets.** A secret is a value that grants access: a token, a password, a private key. Rules: never in the source or the image; supply it at run time through the environment or a mounted file; fail at start-up if it is missing; never print it; compare tokens in constant time; and rotate it when it leaks. **Least privilege** says each identity gets only the permissions its job needs, so a leaked credential does limited harm. **Encryption** has two parts you must ask for: *in transit* (TLS on every connection that carries a token or data) and *at rest* (storage encrypted with keys managed by a key service). Do not invent your own cryptography; use the platform's.

## Build it

The code is in [`src/toy_image.py`](src/toy_image.py) (layers, cache, digests, tags, a Dockerfile linter, a dependency scanner) and [`src/secure_ops.py`](src/secure_ops.py) (secrets, redaction, a secret scanner, a token-protected server, a permission audit). **The advisory list used below is invented**: the package names, versions and identifiers are made up so that nothing here can be mistaken for real vulnerability data. Real scanners read databases such as the Open Source Vulnerabilities feed.

### Step 1: layers and the build cache

Here is a recipe in the order the chapter recommends, and the same files in the careless order (all code copied first). Sizes are in megabytes and are made up; what matters is which layers are rebuilt after a one-line change to the code.

```python
import sys

sys.path.append("../06-model-serving/src")
from toy_image import Registry, Step, build, copy_step, run_step

BASE = Step("FROM", "python:3.12-slim", sizes=(("/base", 120),))


def careful(code):
    return [BASE,
            copy_step("COPY requirements.txt .", {"/app/requirements.txt": ("numpy==2.0.0\nscikit-learn==1.5.0", 1)}),
            run_step("RUN pip install -r requirements.txt", {"/site-packages": 450}),
            copy_step("COPY src/ src/", {"/app/src/model.py": (code, 2)})]


def careless(code):
    return [BASE,
            copy_step("COPY . .", {"/app/requirements.txt": ("numpy==2.0.0\nscikit-learn==1.5.0", 1),
                                   "/app/src/model.py": (code, 2)}),
            run_step("RUN pip install -r requirements.txt", {"/site-packages": 450})]


def show(label, steps, cache):
    image = build(steps, cache)
    rebuilt = [layer for layer in image.layers if not layer.cached]
    print(f"{label:<9} layers rebuilt: {len(rebuilt)} of {len(image.layers)}, "
          f"work: {sum(layer.size_mb for layer in rebuilt)} MB, image: {image.size_mb} MB")
    return image


for name, recipe in (("careful", careful), ("careless", careless)):
    cache = set()
    show(name + " 1st", recipe("v1"), cache)           # first build: nothing cached
    show(name + " 2nd", recipe("v1"), cache)           # nothing changed
    show(name + " edit", recipe("v2"), cache)          # one line of code changed
```

```text
careful 1st layers rebuilt: 4 of 4, work: 573 MB, image: 573 MB
careful 2nd layers rebuilt: 0 of 4, work: 0 MB, image: 573 MB
careful edit layers rebuilt: 1 of 4, work: 2 MB, image: 573 MB
careless 1st layers rebuilt: 3 of 3, work: 573 MB, image: 573 MB
careless 2nd layers rebuilt: 0 of 3, work: 0 MB, image: 573 MB
careless edit layers rebuilt: 2 of 3, work: 453 MB, image: 573 MB
```

With nothing changed, every layer comes from the cache. After a one-line edit, the careful recipe rebuilds only the last layer (2 MB of work) and the careless one rebuilds the dependency install too (453 MB), because the copy step that comes before it now has a different input. On a real pipeline that is the difference between seconds and many minutes, ten times a day. The rule of thumb is to copy the dependency list first, install, and copy the code last.

### Step 2: deleting in a later layer does not shrink the image

A very common attempt to keep an image small is to download something large, use it, and delete it in the next instruction. The layers tell you why that fails:

```python
download = run_step("RUN curl -o /tmp/data.tar.gz https://example.org/data.tar.gz", {"/tmp/data.tar.gz": 500})
delete = run_step("RUN rm /tmp/data.tar.gz", deletes=("/tmp/data.tar.gz",))
chained = run_step("RUN curl -o /tmp/data.tar.gz https://example.org/data.tar.gz && rm /tmp/data.tar.gz")

separate = build([BASE, download, delete], set())
one_step = build([BASE, chained], set())
print(f"separate RUNs: stored {separate.size_mb} MB, file system shows {separate.visible_size_mb} MB, "
      f"file still present in layer 2: {'/tmp/data.tar.gz' in dict(separate.layers[1].step.sizes)}")
print(f"chained RUN  : stored {one_step.size_mb} MB, file system shows {one_step.visible_size_mb} MB")
```

```text
separate RUNs: stored 620 MB, file system shows 120 MB, file still present in layer 2: True
chained RUN  : stored 120 MB, file system shows 120 MB
```

The separate version still ships 500 MB: the file system a running container sees is small, but the layer that wrote the file is part of the image and anyone can unpack it. The same holds for a **secret**: `COPY id_rsa /root/.ssh/` followed by `RUN rm /root/.ssh/id_rsa` leaves the key in the layer. The fixes are to do download-use-delete inside one `RUN`, and to use a **multi-stage build**: build in a first stage that has the compilers and caches, then `COPY --from=build` only the finished artifacts into a small final stage that never contained the rest.

### Step 3: digests, tags and rollback

A registry maps tags to digests. Moving a tag changes what the next deploy by tag gets; a digest never changes. The registry in `toy_image.py` is a dictionary, but the behaviour is the real one:

```python
registry = Registry()
v1, v2 = build(careful("v1"), set()), build(careful("v2"), set())
d1 = registry.push("fraud-model", "prod", v1)
print("tag prod now ->", d1[:19], "...")
pinned = f"fraud-model@{d1}"                           # what a careful pipeline records at test time
d2 = registry.push("fraud-model", "prod", v2)          # someone pushes a new build under the same tag
print("tag prod moved ->", d2[:19], "...")
print("deploy by tag gets the new image:", registry.resolve("fraud-model:prod") is v2)
print("deploy by digest still gets the tested one:", registry.resolve(pinned) is v1)
print("digests differ although the code differs by one line:", d1 != d2)
```

```text
tag prod now -> sha256:31d74aecb81f ...
tag prod moved -> sha256:f2e3c3fcccd3 ...
deploy by tag gets the new image: True
deploy by digest still gets the tested one: True
digests differ although the code differs by one line: True
```

(`sha256:` plus 12 hex characters are shown; real digests print 64.) The same reasoning applies to the **base image**: `FROM python:3.12-slim` follows a tag the publisher moves with each patch release. That is often what you want (you receive security fixes) but it is not reproducible; pin to a digest where reproducibility matters and rebuild on a schedule so you still get updates.

### Step 4: a real Dockerfile, and a linter for it

The recipe below is the careful one written as a real Dockerfile. It is shown as text because Docker is not available here.

```dockerfile
# no-run: needs Docker
FROM python:3.12-slim@sha256:<digest-recorded-at-test-time>
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
RUN useradd --system --no-create-home app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "src.serve"]
```

```bash
# no-run: needs Docker and a registry
docker build -t fraud-model:1.4.2 .
docker run --rm -p 8000:8000 --read-only --cap-drop ALL -e API_TOKEN_FILE=/run/secrets/api_token \
    -v ./secrets/api_token:/run/secrets/api_token:ro fraud-model:1.4.2
docker image inspect fraud-model:1.4.2 --format '{{.Id}}'     # the digest
```

`--read-only` makes the container's file system unwritable, `--cap-drop ALL` removes Linux privileges it does not need, and the token arrives as a mounted file (Step 6). Now the linter, on a Dockerfile that makes most of the mistakes of the list at once and on the one above (with the digest pin simplified):

```python
from toy_image import lint_dockerfile, parse_dockerfile

bad = """FROM python
COPY . .
ENV API_TOKEN=abc123
ADD data.tar.gz /data
RUN pip install -r requirements.txt
RUN apt-get update && apt-get install -y curl
CMD ["python", "app.py"]
"""
good = """FROM python:3.12-slim@sha256:0123456789abcdef
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
USER app
CMD ["python", "-m", "src.serve"]
"""
print("instructions parsed from the bad file:", [ins for _, ins, _ in parse_dockerfile(bad)])
for name, text in (("bad", bad), ("good", good)):
    findings = lint_dockerfile(text)
    print(f"{name}: {len(findings)} finding(s)")
    for line, rule, message in findings:
        print(f"  line {line} {rule}: {message}")
```

```text
instructions parsed from the bad file: ['FROM', 'COPY', 'ENV', 'ADD', 'RUN', 'RUN', 'CMD']
bad: 7 finding(s)
  line 1 D1: base image 'python' is not pinned to a version or digest
  line 2 D6: COPY . before installing dependencies: any code edit re-runs the install
  line 3 D3: a secret-looking name in ENV or ARG is stored in the image layers
  line 4 D2: ADD also unpacks archives and fetches URLs; use COPY unless you need that
  line 5 D4: pip install without --no-cache-dir keeps the download cache in the layer
  line 6 D5: apt-get install without removing /var/lib/apt/lists in the same RUN
  line 7 D7: no USER instruction: the process runs as root
good: 0 finding(s)
```

Each rule is a few lines over the parsed instructions. D6 is the cache rule of Step 1 and D3 is the secret rule of Step 2; D7 (no `USER`) matters because a process that escapes its container as root is far worse than one that escapes as an unprivileged user. The linter is a tiny relative of Hadolint, which checks many more rules; the rule ids here are this chapter's own.

### Step 5: scanning dependencies, with a gate

Pin every dependency to an exact version (`name==1.2.3`), so the scanner knows what is installed. The advisories below are **invented**; a real scanner downloads them. The scanner reports a package as affected when its version is below the version that fixed the issue, and the gate fails when anything reaches the chosen severity.

```python
from toy_image import TOY_ADVISORIES, gate, parse_requirements, scan

print("invented advisory list:")
for package, fixed, adv_id, severity in TOY_ADVISORIES:
    print(f"  {adv_id}: {package} below {'.'.join(map(str, fixed))} ({severity})")

requirements = """numpy==2.0.0
fastlib==2.4.0      # an internal helper library
imgkit==1.9.2
yamlish==5.4.1
"""
found = scan(parse_requirements(requirements))
print("\nfindings:")
for f in found:
    print(f"  {f['id']} {f['severity']:<8} {f['package']} {f['installed']} -> upgrade to {f['fixed_in']}")
for level in ("critical", "high", "low"):
    print(f"gate fail_on={level:<8} -> build {'proceeds' if gate(found, level) else 'is blocked'}")
```

```text
invented advisory list:
  TOY-0001: fastlib below 2.4.0 (critical)
  TOY-0002: fastlib below 2.1.0 (medium)
  TOY-0003: imgkit below 1.9.5 (high)
  TOY-0004: yamlish below 6.0.0 (low)

findings:
  TOY-0003 high     imgkit 1.9.2 -> upgrade to 1.9.5
  TOY-0004 low      yamlish 5.4.1 -> upgrade to 6.0.0
gate fail_on=critical -> build proceeds
gate fail_on=high     -> build is blocked
gate fail_on=low      -> build is blocked
```

`fastlib==2.4.0` is exactly the version that fixed both of its advisories, so it is clean; `imgkit==1.9.2` is below the fixed 1.9.5 (high); `yamlish==5.4.1` is below 6.0.0 (low). Failing on `critical` lets the build through although a high-severity issue is present; failing on `high` blocks it. Choosing the threshold is a policy: failing on `low` blocks the team daily, failing only on `critical` lets known high-severity issues ship. A common compromise is to fail on `high` and above for new findings, list the rest, and give every ignored finding an expiry date. Two limits to remember: a scanner only finds *known* issues in packages it can identify, and it says nothing about your own code or about misconfiguration, which is what the linter and the other checks of this chapter are for. In practice you would run a real scanner as a pipeline step (`# no-run: pip-audit -r requirements.txt` or `trivy image fraud-model:1.4.2`).

### Step 6: loading secrets safely

The rule is to supply a secret at run time and to fail fast when it is missing. `load_secret` reads the environment variable `NAME` or, for orchestrators that mount secrets as files, the file named by `NAME_FILE`. It returns a `Secret` object that prints as `Secret(****)` so an accidental `print` or log line does not leak it, and its errors name the setting, never a value. (The `env` is passed in as a dictionary so the demonstration touches no real environment.)

```python
import tempfile
from pathlib import Path

from secure_ops import Secret, SecretError, load_secret

token_file = Path(tempfile.mkdtemp()) / "api_token"
token_file.write_text("tok-9f3a1c77e0b2\n")

for label, env in (("from environment", {"API_TOKEN": "tok-from-env-77"}),
                   ("from a mounted file", {"API_TOKEN_FILE": str(token_file)}),
                   ("missing", {}),
                   ("unreadable file", {"API_TOKEN_FILE": "/no/such/file"})):
    try:
        secret = load_secret("API_TOKEN", env)
        print(f"{label:<20} -> {secret!r}, length {len(secret.reveal())}, in f-string: {f'{secret}'}")
    except SecretError as e:
        print(f"{label:<20} -> start-up fails: {e}")
```

```text
from environment     -> Secret(****), length 15, in f-string: Secret(****)
from a mounted file  -> Secret(****), length 16, in f-string: Secret(****)
missing              -> start-up fails: secret API_TOKEN is not set (set API_TOKEN or API_TOKEN_FILE)
unreadable file      -> start-up fails: API_TOKEN_FILE points to a file that cannot be read (FileNotFoundError)
```

Failing at start-up turns a missing secret into a failed deploy that a health check shows immediately, not a 500 error for the first customer at 3 a.m. The file form is preferable to the environment where you can have it: environment variables are inherited by child processes, appear in crash dumps and in `docker inspect`, while a file can have restricted permissions and be re-read after rotation.

Even careful code logs secrets by accident: a request line with a header, a configuration dump, an exception message. A **logging filter** is the last defence. It rewrites every record before any handler sees it, replacing the known secret values and common patterns (`Bearer ...`, `password=...`):

```python
import io
import logging

from secure_ops import RedactingFilter

stream = io.StringIO()
handler = logging.StreamHandler(stream)
handler.addFilter(RedactingFilter(["tok-9f3a1c77e0b2"]))
log = logging.getLogger("service")
log.handlers.clear()
log.addHandler(handler)
log.setLevel(logging.INFO)

log.info("starting with token %s", "tok-9f3a1c77e0b2")
log.info("calling upstream, header Authorization: Bearer eyJhbGciOi.payload.sig")
log.info("db config: host=db1 password=hunter2 pool=5")
log.info("model loaded, 3 layers")
print(stream.getvalue(), end="")
```

```text
starting with token [REDACTED]
calling upstream, header Authorization: Bearer [REDACTED]
db config: host=db1 password=[REDACTED] pool=5
model loaded, 3 layers
```

A filter by pattern is a safety net, not a design: the primary control is to not put secrets in log arguments at all (Step 7 shows how to detect that they were committed to code), and to keep `Secret` objects opaque.

### Step 7: finding secrets in code with patterns and entropy

Secrets also reach source control, often by accident in a configuration file or a notebook. A **secret scanner** reads text and reports lines that look like credentials, by two methods: **patterns** that recognise known shapes (a cloud access key's prefix, the header of a private key, `password = "..."`), and **entropy**, which measures how random a string looks. English words and identifiers use few distinct characters with a skewed distribution (low entropy); a randomly generated key uses many characters nearly evenly (high entropy). The entropy in bits per character is H = -sum p_c log2 p_c over the characters c of the string.

```python
from secure_ops import scan_text, shannon_entropy

samples = {"a repeated character": "a" * 32,
           "a word": "configuration_file_name_value",
           "a random-looking key": "q8Zr3Lw0Vb7Nc1XyT5pKd9Mh2Gs6Fa4J"}
for label, s in samples.items():
    print(f"{label:<22} entropy {shannon_entropy(s):.2f} bits/char over {len(s)} characters")

config = '''
DATABASE_HOST = "db.internal"
api_key = "live_9fK2mQ7xW4"
aws = "AKIAIOSFODNN7EXAMPLE"
session_id = "q8Zr3Lw0Vb7Nc1XyT5pKd9Mh2Gs6Fa4J"
commit = "3f786850e387550fdab836ed7e6dc881de23001b"
checksum = "q8Zr3Lw0Vb7Nc1XyT5pKd9Mh2Gs6Fa4K"  # allowlist secret
'''
print()
for line, rule, excerpt in scan_text(config):
    print(f"line {line}: {rule:<20} {excerpt}")
```

```text
a repeated character   entropy 0.00 bits/char over 32 characters
a word                 entropy 3.76 bits/char over 29 characters
a random-looking key   entropy 5.00 bits/char over 32 characters

line 3: password_assignment  api_ke...
line 4: aws_access_key       AKIAIO...
line 5: high_entropy         q8Zr3L...
```

Read the output critically. The pattern rules caught the API key assignment and the access key (the second is the documentation example for that format, a real-looking but inert string). The entropy rule flagged `session_id`, which might be a secret or might be a harmless random identifier: that is a **false positive** you cannot rule out without context. The git commit hash was *not* flagged because hexadecimal digits have at most 4 bits per character and the threshold is 4.0 on a 40-character string whose actual entropy is lower, which is the usual trade-off: lowering the threshold finds more secrets and more noise. Teams handle noise with an **allowlist** (the inline marker on the last line, or a list of known-safe strings) reviewed like any other change; the allowlisted line is skipped. When a real secret is found: remove it, and **rotate it** (issue a new one and revoke the old one), because it exists in the history and in every clone. Run the scanner as a pre-commit hook, so the secret never leaves the machine, and in CI as the second line.

### Step 8: an endpoint that needs a token

The server of [14.6](../06-model-serving/README.md) accepts any caller. `make_bearer_server` builds a subclass whose `/predict` requires `Authorization: Bearer <token>`. The status codes distinguish two situations, which is useful to the client: **401** means "I do not know who you are" (no credentials) and carries a `WWW-Authenticate` header naming the scheme; **403** means "you presented something and it is not accepted". (Many APIs return 401 for both; what matters is that you choose deliberately and document it.) `/health` stays open so the platform's probes work. The comparison uses `hmac.compare_digest`, which takes the same time however many leading characters match, so response timing does not help an attacker guess a token one character at a time.

```python
import json
import urllib.error
import urllib.request

from secure_ops import make_bearer_server
from serving import ModelServer

Secured = make_bearer_server(ModelServer)
server = Secured(lambda X: X[:, 0] * 3, 1, {"version": "demo"}, token="tok-9f3a1c77e0b2").start()


def call(path, token=None, header=None):
    body = json.dumps({"instances": [[2.0]]}).encode() if path == "/predict" else None
    req = urllib.request.Request(server.url + path, data=body, headers={"Content-Type": "application/json"})
    if token is not None:
        req.add_header("Authorization", f"Bearer {token}")
    if header is not None:
        req.add_header("Authorization", header)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read()), r.headers.get("WWW-Authenticate")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), e.headers.get("WWW-Authenticate")


for label, args in (("no header", {}), ("wrong scheme", {"header": "Basic abc"}), ("wrong token", {"token": "nope"}),
                    ("right token", {"token": "tok-9f3a1c77e0b2"})):
    print(f"{label:<13} -> {call('/predict', **args)}")
print("health, no token ->", call("/health"))
server.stop()
```

```text
no header     -> (401, {'error': 'authentication required'}, 'Bearer')
wrong scheme  -> (401, {'error': 'authentication required'}, 'Bearer')
wrong token   -> (403, {'error': 'token not accepted'}, None)
right token   -> (200, {'predictions': [6.0], 'model_version': 'demo'}, None)
health, no token -> (200, {'status': 'ok'}, None)
```

The mechanism is only half of authentication. The token travels in a header, so it must travel over **TLS** (HTTPS): on plain HTTP anyone on the path can read it. In production TLS is usually terminated by a load balancer or gateway in front of the service, which also handles rate limits and token rotation; the service itself should still reject unauthenticated calls, because a misconfigured gateway is a common cause of exposed endpoints. Tokens should be issued per client (so one can be revoked), have an expiry, and be rotated.

### Step 9: least privilege

The service that serves predictions needs to read the model file. If its credentials can also write to the data bucket, delete the model, or read every other bucket in the account, a leak of that one token costs far more than it should. Least privilege is a list comparison: what the job is allowed against what it uses. The audit below takes a toy permission policy (actions on resources) and the set of actions the job actually performs, and reports every grant that is a wildcard, applies to every resource, or is never used.

```python
from secure_ops import audit_policy

policy = {"statements": [
    {"effect": "allow", "actions": ["storage:read"], "resources": ["bucket/models"]},
    {"effect": "allow", "actions": ["storage:*"], "resources": ["bucket/training-data"]},
    {"effect": "allow", "actions": ["storage:write"], "resources": ["bucket/models"]},
    {"effect": "allow", "actions": ["logs:write"], "resources": ["*"]},
]}
used = {"bucket/models": {"storage:read"}, "bucket/training-data": {"storage:read"}}
for finding in audit_policy(policy, used):
    print("-", finding)
```

```text
- 'storage:write' on bucket/models is never used
- action 'logs:write' allowed on every resource
- wildcard action 'storage:*' on bucket/training-data
```

Three of the four statements have a problem and the first is clean. The remedy for each is narrow: read-only on the one data bucket the job reads, no write on the models bucket, and log writes limited to the service's own log group. Real policies come from your cloud's access-management language and its own policy analyser, and grow stale; the habit to build is to start with nothing, add what the job needs, and review the list when the job changes. The same logic applies to the container (non-root user, dropped capabilities, read-only file system) and to the Kubernetes service account it runs under.

## Use it

In a real pipeline these checks are existing tools: **Hadolint** for the Dockerfile; **Trivy**, **Grype** or `pip-audit` for vulnerabilities, with an SBOM from **Syft**; **gitleaks** or **detect-secrets** (which uses the same two methods as Step 7) as a pre-commit hook and in CI; **cosign** to sign an image and verify the signature before deploy; and your cloud's secret manager, mounted into the container, instead of environment variables you set by hand. A release pipeline strings them in order: lint the recipe, scan the secrets, build, scan the image, sign the digest, deploy the digest ([14.9](../09-mlops-pipelines-and-ci-cd/README.md) shows the deployment side and the CI shape).

```bash
# no-run: needs these tools installed and a registry
hadolint Dockerfile
gitleaks detect --source . --no-banner
docker build -t fraud-model:1.4.2 .
trivy image --severity HIGH,CRITICAL --exit-code 1 fraud-model:1.4.2
syft fraud-model:1.4.2 -o spdx-json > sbom.json
cosign sign registry.example.com/fraud-model@sha256:<digest>
```

`--exit-code 1` makes Trivy fail the job when it finds anything at the stated severities, which is the severity gate of Step 5 with the exit-code convention of [14.11](../11-command-line-tools-and-packaging/README.md).

## Common mistakes

- **Secrets in the image or in the repository.** Anything in a layer, an `ENV`, an `ARG` or a commit is readable by whoever gets the image or the clone, and deleting it later does not remove it. Supply secrets at run time and rotate any that leaked.
- **Deleting in a later layer to save space.** The layer that wrote the file is still shipped. Combine download-use-delete in one `RUN`, or use a multi-stage build.
- **Copying all the code before installing dependencies.** Every code edit re-runs the install. Copy the dependency list, install, then copy the code.
- **Deploying by a moving tag.** `latest` means something different tomorrow. Record and deploy the digest.
- **Running as root.** Add a `USER`, drop capabilities, and make the file system read-only where you can.
- **Treating one clean scan as permanent.** The advisory list changes daily; rescan images that are already deployed and rebuild on a schedule.
- **Comparing tokens with `==`.** The comparison can leak how many leading characters match through its timing. Use `hmac.compare_digest`.
- **Open endpoints "because it is internal".** Networks are not boundaries you can rely on. Authenticate every call, use TLS, and give each client its own revocable token.
- **Over-broad permissions "to make it work".** A wildcard grant is never revisited. Start from nothing and add what the job uses.
- **Ignoring scanner noise.** If every run shows 40 findings, nobody reads them. Gate on severity, allowlist with an expiry date and a reason, and fix the rest on a schedule.

## Summary

- An image is an ordered stack of layers, each named by a hash of its content and its parent; unchanged leading layers come from the cache and the first changed layer invalidates every later one, so copy dependencies first and code last.
- Layers only add: deleting a file in a later layer hides it without shrinking the image or removing a secret. Combine steps, or build in a first stage and copy only the results into a clean final stage.
- A tag is a movable label and a digest names one image forever: deploy by digest, pin the base image, and rebuild on a schedule to receive fixes.
- A Dockerfile linter catches unpinned bases, root users, secrets in `ENV`, wasteful installs and cache-busting copy order; a dependency scanner compares pinned versions with an advisory list, and a severity gate turns findings into a pass or fail. Results go stale because advisories change after you ship.
- Keep secrets out of code and images, load them at start-up from the environment or a mounted file, fail fast when missing, wrap them so printing does not leak them, and filter logs as a last defence; scan for committed secrets with patterns plus entropy, allowlist false positives, and rotate anything that leaked.
- Protect an endpoint with a bearer token compared in constant time (401 for no credentials, 403 for a wrong one, `/health` open) over TLS; give each job only the permissions it uses, and encrypt data in transit and at rest with the platform's tools.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Merkel, D. (2014). Docker: lightweight Linux containers for consistent development and deployment. *Linux Journal*, 2014(239), article 2.
- Saltzer, J. H., Schroeder, M. D. (1975). The protection of information in computer systems. *Proceedings of the IEEE*, 63(9), 1278-1308.
- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27, 379-423 and 623-656.
- Open Container Initiative. Image format specification (layers, digests and manifests). https://github.com/opencontainers/image-spec
- OWASP. Docker Security Cheat Sheet and Secrets Management Cheat Sheet. https://cheatsheetseries.owasp.org/
- Supply-chain Levels for Software Artifacts (SLSA). https://slsa.dev/
- Documentation of Hadolint, Trivy, Syft, gitleaks and cosign (the tools named in Use it; this book's environment does not install them).
- Gift, N., Deza, A. (2021). *Practical MLOps*. O'Reilly. The chapters on containers, microservices and securing a deployment (chapter numbers not checked against the printed book).
