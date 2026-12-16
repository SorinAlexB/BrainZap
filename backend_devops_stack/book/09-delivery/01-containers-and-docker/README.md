# 9.1 Containers and Docker

> Track: **Core** · Time: ~15 min · Prerequisites: [1.2 Linux for backend engineers](../../01-foundations/02-linux-for-backend-engineers/README.md), [3.1 Anatomy of a production service](../../03-backend-services/01-anatomy-of-a-production-service/README.md)
>
> You will be able to: explain images, layers and registries, write a small, cached, secure multi-stage Dockerfile, run containers with sensible limits, and use Compose for local development.

## Why this matters

Containers package a service with exactly the libraries it needs, so "works on my machine" becomes "works everywhere the image runs". They are the unit of deployment for Kubernetes, most PaaS offerings and serverless container platforms. A careless Dockerfile, though, produces 1.5 GB images that take minutes to pull, rebuild everything on every change, run as root, and contain hundreds of vulnerable packages and sometimes the developer's credentials.

## The essentials

### Images, layers, containers, registries

- An **image** is a read-only stack of filesystem **layers** plus metadata (entrypoint, environment, user), described by the OCI image specification. Each Dockerfile instruction that changes files adds a layer.
- A **container** is a running process started from an image, with a thin writable layer, isolated by namespaces and limited by cgroups (chapter 1.2). The writable layer is discarded when the container is removed.
- A **registry** (Docker Hub, GitHub Container Registry, ECR, Artifact Registry) stores images. A **tag** (`orders:1.4.2`) is a movable name; a **digest** (`orders@sha256:...`) names exact content. Deploy by digest or by immutable tags.

### Build cache: order matters

Docker reuses a layer if the instruction and its inputs are unchanged, and rebuilds every layer after the first change. Copy dependency manifests and install dependencies before copying source code, so a code change does not reinstall dependencies.

### Multi-stage builds

```mermaid
flowchart LR
  SRC[Source and lockfile]:::client -->|"COPY lockfile first:<br/>cached dependency layer"| B["Build stage<br/>compilers, dev deps"]:::service
  B -->|"compile, test"| ART[Built artifact]:::data
  ART -->|"COPY --from=build only the artifact"| R["Runtime stage<br/>slim or distroless base,<br/>non-root user"]:::service
  R -->|"push by digest"| REG[(Registry)]:::data
  B -.->|"never shipped:<br/>compilers, secrets, caches"| X[Left behind]:::note
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The build stage has every tool; the runtime image gets only the artifact, so it is smaller, faster to pull and has less to attack.*

Build in one stage with compilers and dev tools; copy only the result into a minimal runtime stage. The final image contains no compiler, no source, no package manager cache.

```dockerfile
# syntax=docker/dockerfile:1
FROM golang:1.25 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download                    # cached until dependencies change
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/orders ./cmd/orders

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/orders /orders
USER nonroot:nonroot
EXPOSE 8080
ENTRYPOINT ["/orders"]                 # exec form: the app is PID 1 and receives SIGTERM
```

The same shape works for any language: a full SDK image to build, a slim or distroless image to run (for Python, copy a virtual environment into a `python:3.x-slim` stage).

### Image hygiene

- **Small base images**: distroless, `-slim`, or Alpine (note Alpine uses musl libc, which occasionally causes compatibility or performance surprises). Fewer packages mean fewer vulnerabilities and faster pulls.
- **Non-root user** (`USER`), and a read-only root filesystem at runtime where possible.
- **`.dockerignore`** to keep `.git`, `node_modules`, local `.env` files and build output out of the build context.
- **No secrets** in `ENV`, `ARG` or copied files: they remain in layers and history. Use BuildKit secret mounts (`RUN --mount=type=secret`) for build-time secrets.
- **Pin base images** by digest (and update them with a bot), and **scan** images in CI (chapter 6.7).
- **Exec-form `ENTRYPOINT`/`CMD`** so signals reach your process; add `tini` (or `docker run --init`) if your app spawns children or does not handle signals as PID 1.
- **Labels** with source repository and commit (`org.opencontainers.image.source`, `org.opencontainers.image.revision`).

### Running containers

Set memory and CPU limits; know that exceeding the memory limit gets the container OOM-killed (exit 137). Containers are ephemeral: write state to volumes or, better, to external services. Log to stdout and stderr.

### Compose for local development

Docker Compose runs the service and its dependencies (PostgreSQL, Redis, a broker) with one command, giving dev/prod parity on a laptop.

```yaml
# compose.yaml
services:
  orders:
    build: .
    ports: ["8080:8080"]
    environment:
      DATABASE_URL: postgres://orders:orders@db:5432/orders
    depends_on:
      db: { condition: service_healthy }
  db:
    image: postgres:17
    environment: { POSTGRES_USER: orders, POSTGRES_PASSWORD: orders, POSTGRES_DB: orders }
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U orders"]
      interval: 2s
```

### Alternatives worth knowing

Podman (daemonless, rootless by default, Docker-compatible CLI), Buildah and BuildKit for builds, and language-native image builders (Jib for Java, `ko` for Go, Cloud Native Buildpacks) that produce good images without a Dockerfile.

## Production checklist

- [ ] Multi-stage build; the runtime image has no compilers, sources or package caches.
- [ ] Minimal base image, pinned by digest and updated automatically.
- [ ] Runs as non-root; read-only root filesystem where possible.
- [ ] `.dockerignore` excludes secrets, VCS data and build output.
- [ ] No secrets in layers; build secrets use secret mounts.
- [ ] Exec-form entrypoint; SIGTERM reaches the app and is handled.
- [ ] Images are scanned and signed in CI and deployed by digest.
- [ ] Image size and build time are tracked.

## Common mistakes

- **`COPY . .` before installing dependencies.** Every code change reinstalls everything.
- **Secrets in `ENV` or copied files.** Anyone who can pull the image can read them, even if a later layer deletes the file.
- **`latest` tags in production.** You cannot tell what is running or roll back reliably.
- **Shell-form `CMD`.** The shell may not forward SIGTERM; deploys kill requests.
- **Treating containers like VMs.** SSH-ing in to patch a running container; the fix vanishes on the next deploy.

## Summary

- Images are layered, content-addressed and stored in registries; deploy by digest or immutable tag.
- Order Dockerfile instructions for caching: dependencies before source.
- Multi-stage builds produce small runtime images; prefer distroless or slim bases.
- Non-root, no secrets in layers, exec-form entrypoint, scanned and signed images.
- Compose gives each developer production-like dependencies locally.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Nigel Poulton, *Docker Deep Dive* (self-published, updated regularly). A clear, current introduction.
- Liz Rice, *Container Security* (O'Reilly, 2020). What isolation really means and how to harden images and runtimes.
- Docker, [Building best practices](https://docs.docker.com/build/building/best-practices/).

### Watch

- TechWorld with Nana, [YouTube channel](https://www.youtube.com/@TechWorldwithNana): beginner-friendly Docker and Docker Compose courses.
- Liz Rice, "Containers From Scratch" (GOTO 2018), on the [GOTO Conferences YouTube channel](https://www.youtube.com/@GOTO-): builds a container in Go live from namespaces and cgroups.

### Reference

- [Dockerfile reference](https://docs.docker.com/reference/dockerfile/) and [Multi-stage builds](https://docs.docker.com/build/building/multi-stage/).
- [Docker Compose documentation](https://docs.docker.com/compose/).
- [OCI Image Format Specification](https://github.com/opencontainers/image-spec).
- Google, [distroless images](https://github.com/GoogleContainerTools/distroless).
