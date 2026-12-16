# 9.2 Docker Compose and local environments

> Track: **Core** · Time: ~15 min · Prerequisites: [9.1 Containers and Docker](../01-containers-and-docker/README.md)
>
> You will be able to: give every developer a one-command local environment with Docker Compose, using health checks, profiles, override files, seeded data and live reload; run integration tests against real dependencies with Testcontainers; and know where Compose stops and Kubernetes starts.

## Why this matters

"It works on my machine" usually means "my machine has a different PostgreSQL version, no Redis and a hand-made database". A reproducible local environment shortens onboarding from days to minutes, catches integration bugs before CI, and keeps development close to production (the twelve-factor "dev/prod parity" rule). Compose is the simplest tool for it.

## The essentials

### A Compose file is a small, local system

```mermaid
flowchart LR
  Dev[Developer laptop]:::client -->|"docker compose up --watch"| C
  subgraph C["Compose project: orders"]
    API["api<br/>build: . , watch: sync src"]:::service
    W["worker<br/>same image, other command"]:::service
    DB[("db<br/>postgres:17 + volume")]:::data
    R[("redis<br/>redis:7")]:::data
    Mail["mailpit<br/>profile: tools"]:::note
    Mig["migrate<br/>one-shot job"]:::infra
  end
  Mig -->|"runs migrations, exits 0"| DB
  API -->|"depends_on: healthy db,<br/>completed migrate"| DB
  API -->|"enqueue"| R
  R -->|"jobs"| W
  W -->|"SMTP"| Mail
  Dev -->|"localhost:8080"| API
  Dev -->|"localhost:8025 web UI"| Mail
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Services start in dependency order: the database must be healthy and migrations must finish before the API starts; optional tools sit behind a profile.*

The building blocks:

- **Services** run images or build them; containers reach each other by service name on a private network (`db:5432`).
- **Health checks and `depends_on` conditions** (`service_healthy`, `service_completed_successfully`) replace sleep loops.
- **Volumes** keep database data across restarts; `docker compose down -v` resets it.
- **Profiles** keep optional services (admin tools, a local mail catcher, observability stack) off by default: `docker compose --profile tools up`.
- **Override files**: `compose.yaml` holds the shared definition, `compose.override.yaml` (loaded automatically) holds local-only tweaks, and extra files can be layered with `-f`.
- **Environment**: `.env` sets variables for interpolation; never commit real secrets, commit a `.env.example`.
- **Watch** (`develop.watch`): sync changed source into the running container or rebuild on dependency changes, for fast feedback without bind-mount quirks.

### Same image, many roles

Build one image and run it as API, worker and migration job with different `command`s, as you will in production ([3.1](../../03-backend-services/01-anatomy-of-a-production-service/README.md)). Pin dependency images to the versions production uses.

### Real dependencies in tests: Testcontainers

For integration tests, Testcontainers libraries (Java, Go, .NET, Python, Node and more) start throwaway containers from test code, wait until they are ready, and remove them afterwards. Tests then run against the real PostgreSQL, not an in-memory imitation that behaves differently ([2.5](../../02-programming-craft/05-testing-strategy/README.md)). The same works in CI wherever Docker is available.

### Dev containers

A `devcontainer.json` describes the development toolchain itself as a container, so editors such as VS Code and cloud workspaces open the project with the right language version and tools. Combine it with Compose for the dependencies.

### Where Compose stops

Compose is excellent for development, CI and small single-host deployments. It has no multi-host scheduling, rolling updates across machines, or self-healing across nodes; that is what managed platforms and Kubernetes add ([11.1](../../11-kubernetes/01-kubernetes-essentials/README.md)).

## In practice

```yaml
# compose.yaml
services:
  api:
    build: .
    command: ["uvicorn", "orders.main:app", "--host", "0.0.0.0", "--port", "8080"]
    ports: ["8080:8080"]
    env_file: .env
    depends_on:
      db: { condition: service_healthy }
      migrate: { condition: service_completed_successfully }
    develop:
      watch:
        - { action: sync, path: ./src, target: /app/src }
        - { action: rebuild, path: ./pyproject.toml }
  worker:
    build: .
    command: ["python", "-m", "orders.worker"]
    env_file: .env
    depends_on: { redis: { condition: service_started } }
  migrate:
    build: .
    command: ["alembic", "upgrade", "head"]
    env_file: .env
    depends_on: { db: { condition: service_healthy } }
  db:
    image: postgres:17
    environment: { POSTGRES_USER: orders, POSTGRES_PASSWORD: orders, POSTGRES_DB: orders }
    volumes: ["pgdata:/var/lib/postgresql/data", "./dev/seed.sql:/docker-entrypoint-initdb.d/seed.sql:ro"]
    healthcheck: { test: ["CMD-SHELL", "pg_isready -U orders"], interval: 2s, retries: 30 }
  redis:
    image: redis:7
  mailpit:
    image: axllent/mailpit
    profiles: ["tools"]
    ports: ["8025:8025"]
volumes:
  pgdata:
```

A `Makefile` (or `justfile`) with `make up`, `make test`, `make reset-db` gives everyone the same commands.

## Production checklist

- [ ] `git clone` plus one command gives a working environment with seeded data.
- [ ] Dependency images are pinned to production versions.
- [ ] Health checks and dependency conditions replace sleeps.
- [ ] Secrets are not committed; `.env.example` documents the variables.
- [ ] Integration tests use real dependencies through Testcontainers or Compose, locally and in CI.

## Common mistakes

- **`latest` tags.** The database version changes under you and tests break mysteriously.
- **Sleep loops instead of health checks.** Slow machines fail; fast machines wait.
- **Bind-mounting everything.** Platform-specific file events and permissions cause slow, flaky reloads; prefer watch with sync.
- **Committing `.env` with real keys.** Use local-only dummy values and a secrets manager for real ones.
- **Using Compose files as production orchestration for a growing system.** You will rebuild scheduling, rollouts and recovery by hand.

## Summary

- Compose describes a local system: services, networks, volumes, health checks.
- Use dependency conditions, profiles, override files and watch for a fast, reliable loop.
- Run one image in several roles, pinned to production versions.
- Testcontainers brings real dependencies into tests; dev containers bring the toolchain.
- Compose is for development and small hosts; orchestration is for fleets.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Docker, [Compose documentation](https://docs.docker.com/compose/), including [Compose Watch](https://docs.docker.com/compose/how-tos/file-watch/) and [profiles](https://docs.docker.com/compose/how-tos/profiles/).
- Adam Wiggins, [The Twelve-Factor App: dev/prod parity](https://12factor.net/dev-prod-parity).

### Watch

- TechWorld with Nana, "Docker Compose Tutorial", on YouTube.

### Reference

- [Testcontainers](https://testcontainers.com/), [Development Containers](https://containers.dev/), [Mailpit](https://mailpit.axllent.org/).
