# 11.6 Helm and GitOps in depth: charts, overlays, Argo CD, Flux and promotion

> Track: **Deep** · Time: ~30 min · Prerequisites: [11.3 Helm, Kubernetes in production and GitOps](../03-kubernetes-in-production-and-gitops/README.md), [9.5 Continuous delivery and deployment strategies](../../09-delivery/05-continuous-delivery-and-deployment-strategies/README.md)
>
> You will be able to: write and test a Helm chart that others can safely configure, structure Kustomize bases, overlays and components, lay out GitOps repositories and promote a release through environments with pull requests, run Argo CD (Applications, ApplicationSets, projects, sync waves) or Flux (sources, Kustomizations, HelmReleases, image automation), keep secrets out of Git, and recognise the failure modes of reconciliation.

## Why this matters

Chapter 11.3 explained what Helm, Kustomize and GitOps are. The trouble starts on day thirty: a chart with 400 lines of conditionals that nobody dares to change, a values file typo that renders an empty Deployment, staging and production drifting apart because someone edited production's overlay by hand, an Argo CD application stuck "OutOfSync" forever because a webhook adds a field, a database migration Job that ran after the new pods started, and a secret committed in plain text "just for testing". This chapter covers the practices that keep a GitOps estate understandable when it reaches dozens of services and several clusters.

## The essentials

### Writing charts others can use

A chart is a directory: `Chart.yaml` (name, version, `appVersion`, dependencies), `values.yaml` (the defaults), `templates/` (Go templates that render Kubernetes YAML) and `templates/_helpers.tpl` (named snippets such as the standard labels). Helm 3 and Helm 4 (released in November 2025, with server-side apply and a new plugin system) both use chart `apiVersion: v2`, so a well-written chart works with either.

What separates a usable chart from a fragile one:

- **A small, documented values surface.** Expose what operators really change (image, replicas, resources, ingress host, environment variables) and set sane defaults for everything else. Every `if` in a template doubles the cases to test.
- **A values schema.** `values.schema.json` is a JSON Schema that `helm install`, `upgrade`, `lint` and `template` check before rendering. It turns `replicas: "three"` or a misspelt key into an error instead of a silently wrong manifest.
- **Fail loudly.** `{{ required "image.tag is required" .Values.image.tag }}` stops rendering when an essential value is missing.
- **Standard labels from one helper** (`app.kubernetes.io/name`, `instance`, `version`, `managed-by`), so selectors, dashboards and policies work across charts. Never change a Deployment's selector after release; it is immutable.
- **Version two things.** `version` is the chart's own SemVer and changes with every chart change; `appVersion` is the application it deploys. Publish charts to an OCI registry (`helm push mychart-1.4.0.tgz oci://registry.example.com/charts`) next to the images, and pin dependencies to exact versions.
- **Hooks sparingly.** `helm.sh/hook: pre-upgrade` runs a Job (a migration) before resources update, ordered by `helm.sh/hook-weight` and cleaned up by `helm.sh/hook-delete-policy`. Hooks are not tracked as release resources, and GitOps tools translate them only partly, so prefer migrations that run as a separate, backward-compatible step ([4.8](../../04-data/08-schema-evolution-and-cdc/README.md)).

**Test charts like code.** `helm lint` catches structure errors; `helm template` renders without a cluster, so CI can run schema validation (kubeconform) and policy checks ([10.5](../../10-cloud-and-infrastructure/05-iac-security-and-policy-as-code/README.md)) on the output; the helm-unittest plugin asserts on rendered fields; `ct` (chart-testing) lints changed charts and installs them into a throwaway kind cluster; and the helm-diff plugin shows what an upgrade would change before it happens.

### Kustomize: bases, overlays and components

Kustomize patches plain YAML instead of templating it. A **base** holds the resources common to all environments; each **overlay** (`overlays/staging`, `overlays/prod`) points at the base and changes what differs: replicas, resource limits, the image tag (`images:` transformer), config generated from files (`configMapGenerator`, which appends a content hash to the name so pods roll when config changes). **Components** (`kind: Component`) are optional features mixed into some overlays, such as "add a PodDisruptionBudget and a NetworkPolicy" or "enable debug logging", which avoids copying the same patch into five overlays.

Helm and Kustomize combine: Kustomize can inflate a Helm chart (`helmCharts:`) and patch the result, which is a common way to adjust a third-party chart without forking it.

### Repository layout and promotion

```mermaid
flowchart LR
  subgraph appRepo[Application repository]
    PR[Pull request merged]:::client --> CI[CI: test, build, scan, sign image]:::service
  end
  REG[(Registry: image by digest, chart in OCI)]:::data
  subgraph cfgRepo[Environment repository]
    DEV[envs/dev: image digest]:::data
    STG[envs/staging]:::data
    PRD[envs/prod]:::data
  end
  subgraph clusters[Clusters, each pulls its own path]
    ADEV[Argo CD or Flux: dev]:::infra
    ASTG[Argo CD or Flux: staging]:::infra
    APRD[Argo CD or Flux: prod]:::infra
  end
  CI -->|"push"| REG
  CI -->|"bot commits new digest"| DEV
  DEV -->|"promotion PR after tests pass"| STG
  STG -->|"promotion PR, approved, in change window"| PRD
  ADEV -->|"pull and reconcile"| DEV
  ASTG -->|"pull and reconcile"| STG
  APRD -->|"pull and reconcile"| PRD
  APRD -.->|"health degraded after sync"| RB[git revert the promotion commit]:::risk
  STG -.->|"hand edit in prod path only"| DRIFT[Environments drift: promote by copying, never by retyping]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*CI builds once and records the image digest in Git; promotion is a pull request that copies the same digest to the next environment, and rollback is reverting that commit.*

Decisions that matter more than the tool:

- **Separate application code from environment configuration.** CI writes to the environment repository (or directory) through a bot; people review promotions there. Mixing them means every config change triggers a build and every build risks a config change.
- **Environments are directories, not branches.** Long-lived branches per environment drift and make promotion a merge with conflicts. A directory per environment on one branch makes the difference between staging and production a reviewable diff.
- **Promote artefacts, not rebuilds.** The digest that passed staging is the one production runs. Automate the dev step (Argo CD Image Updater, Flux image automation, or the CI bot) and make later steps pull requests that tools such as Kargo can open and gate on checks.
- **Render before you review, if you can.** A one-line values change can alter fifty lines of manifests. The *rendered manifests* pattern has CI run `helm template` or `kustomize build` and commit the output (or post the diff on the pull request), so reviewers see exactly what will be applied and the cluster agent applies plain YAML.

### Argo CD

An `Application` says: take this path (or chart) at this revision from this repository and keep it applied to this cluster and namespace. Its **sync policy** decides how hard it tries: `automated` applies changes without a click, `prune: true` deletes resources removed from Git, and `selfHeal: true` reverts manual changes in the cluster. Health checks understand Deployments, StatefulSets, Ingresses and many CRDs, so "Synced" and "Healthy" are separate states; alert on both.

- **AppProjects** are the security boundary: which repositories an application may use, which clusters and namespaces it may deploy to, and which kinds it may create (no `ClusterRole` from a team project). Without them, anyone who can create an Application can deploy anything anywhere.
- **ApplicationSets** generate Applications from a template and a **generator**: a list, every registered cluster, every directory under `apps/` in Git, every open pull request (for preview environments), or a matrix of two of these. One ApplicationSet replaces fifty hand-written Applications and keeps them consistent.
- **Sync waves and hooks** order a sync: resources annotated `argocd.argoproj.io/sync-wave: "-1"` apply before wave 0, so a namespace, CRDs and a migration Job (`argocd.argoproj.io/hook: PreSync`) come before the Deployment that needs them.
- **App of apps**: one root Application points at a directory of Application manifests, so even Argo CD's own configuration is in Git and a new cluster bootstraps from one manifest.
- **ignoreDifferences** tells Argo CD to ignore fields another controller owns (a HorizontalPodAutoscaler's replicas, a `caBundle` that a webhook injects); without it the application never settles and self-heal fights the other controller.

```mermaid
sequenceDiagram
  autonumber
  participant G as Git (envs/prod/orders)
  participant A as Argo CD
  participant K as Kubernetes API
  A->>G: Poll or webhook: new commit with image digest
  A->>A: Render manifests, diff against live state
  A->>K: PreSync hook: run migration Job
  K-->>A: Job succeeded
  A->>K: Wave -1: namespace, CRDs, ConfigMaps
  A->>K: Wave 0: Deployment, Service
  K-->>A: Rollout healthy
  A->>K: PostSync hook: smoke test Job
  Note over A,K: If the migration or smoke test fails, the sync stops, the application shows Degraded, and the previous ReplicaSet keeps serving
  A->>A: Self-heal: revert a manual kubectl edit on the next comparison
```

*One sync runs hooks and waves in order and stops at the first failure, so a failed migration never meets the new pods.*

### Flux

Flux is a set of controllers with smaller, composable resources and no central UI. A `GitRepository` (or `OCIRepository`, `HelmRepository`) **source** fetches content on an interval; a `Kustomization` applies a path from a source with `prune` and health checks and can depend on another (`dependsOn`, the equivalent of sync waves); a `HelmRelease` installs and upgrades a chart with values, and can roll back automatically on failed tests. **Image automation** (`ImageRepository`, `ImagePolicy`, `ImageUpdateAutomation`) scans a registry and commits new tags that match a policy back to Git. Flux decrypts SOPS-encrypted files natively during apply. Choose Argo CD when a UI, many teams and ApplicationSets matter; Flux when you want Git-native, controller-per-concern automation that fits in a platform you build ([14.2](../../14-specialisations/02-platform-engineering/README.md)). Red Hat OpenShift ships Argo CD as OpenShift GitOps.

### Secrets in a GitOps world

Plain Secrets cannot go in Git (base64 is encoding, not encryption). Three patterns, in rising order of preference for most teams:

| Pattern | How it works | Trade-off |
| --- | --- | --- |
| Sealed Secrets | Encrypt with the cluster controller's public key; only that controller can decrypt | Simple; secrets are tied to one cluster's key, and rotating means resealing |
| SOPS (with age or a cloud KMS) | Encrypt values in YAML files; Flux decrypts natively, Argo CD through a plugin | Works across clusters; key management and plugin setup are yours |
| External Secrets Operator | Git holds a reference (`ExternalSecret`); the operator fetches the value from Vault, AWS Secrets Manager or similar | The secret never touches Git; needs a secret manager and workload identity ([6.5](../../06-security/05-secrets-and-identity/README.md)) |

### Failure modes to expect

Reconciliation is relentless, which is its value and its danger. A selfHeal loop against a mutating webhook burns API server capacity. A `prune` with a wrong path deletes a namespace's worth of resources (protect critical resources with `argocd.argoproj.io/sync-options: Prune=false` or Flux's `kustomize.toolkit.fluxcd.io/prune: disabled`). An Argo CD outage freezes deploys but not running workloads, so treat the GitOps controller as production infrastructure with its own monitoring and backups. And because the cluster's desired state is all in Git, disaster recovery for stateless workloads becomes "create a cluster, install the agent, point it at the repository", which you should rehearse.

## In practice

A chart template that fails fast and a schema that rejects bad values:

```yaml
# templates/deployment.yaml (excerpt)
spec:
  replicas: {{ .Values.replicas }}
  template:
    spec:
      containers:
        - name: app
          image: "{{ .Values.image.repository }}@{{ required "image.digest is required" .Values.image.digest }}"
          resources: {{- toYaml .Values.resources | nindent 12 }}
```

```json
{
  "$schema": "https://json-schema.org/draft-07/schema#",
  "type": "object",
  "required": ["image", "replicas"],
  "properties": {
    "replicas": { "type": "integer", "minimum": 1 },
    "image": {
      "type": "object",
      "required": ["repository", "digest"],
      "properties": { "digest": { "type": "string", "pattern": "^sha256:[a-f0-9]{64}$" } }
    }
  }
}
```

An ApplicationSet that gives every service directory one Application per cluster, restricted by a project:

```yaml
apiVersion: argoproj.io/v1alpha1
kind: ApplicationSet
metadata:
  name: orders-team
  namespace: argocd
spec:
  generators:
    - matrix:
        generators:
          - git:
              repoURL: https://github.com/acme/environments.git
              revision: main
              directories:
                - path: envs/prod/orders/*
          - clusters:
              selector:
                matchLabels: { env: prod }
  template:
    metadata:
      name: "{{path.basename}}-{{name}}"
    spec:
      project: orders                      # AppProject limits repos, namespaces and kinds
      source:
        repoURL: https://github.com/acme/environments.git
        targetRevision: main
        path: "{{path}}"
      destination:
        server: "{{server}}"
        namespace: orders
      syncPolicy:
        automated: { prune: true, selfHeal: true }
        syncOptions: [CreateNamespace=true, ServerSideApply=true]
```

The same idea in Flux, with a dependency and a Helm release:

```yaml
apiVersion: kustomize.toolkit.fluxcd.io/v1
kind: Kustomization
metadata: { name: orders, namespace: flux-system }
spec:
  interval: 5m
  sourceRef: { kind: GitRepository, name: environments }
  path: ./envs/prod/orders
  prune: true
  dependsOn: [{ name: platform-crds }]
  decryption: { provider: sops, secretRef: { name: sops-age } }
---
apiVersion: helm.toolkit.fluxcd.io/v2
kind: HelmRelease
metadata: { name: redis, namespace: orders }
spec:
  interval: 10m
  chart:
    spec:
      chart: redis
      version: "20.x"
      sourceRef: { kind: HelmRepository, name: bitnami, namespace: flux-system }
  upgrade: { remediation: { retries: 2, remediateLastFailure: true } }
  values: { architecture: replication }
```

CI checks that make a chart change safe:

```bash
helm lint charts/orders --strict
helm template orders charts/orders -f envs/prod/orders/values.yaml > rendered.yaml
kubeconform -strict -summary rendered.yaml            # schema validation against Kubernetes APIs
helm unittest charts/orders                           # assertions on rendered fields
ct lint --charts charts/orders && ct install --charts charts/orders   # install into a kind cluster
helm diff upgrade orders charts/orders -f envs/prod/orders/values.yaml   # what will change
```

## Production checklist

- [ ] Charts expose a small, documented values surface, validate it with `values.schema.json`, and use `required` for essentials.
- [ ] Chart versions follow SemVer, charts are published to an OCI registry, and dependencies are pinned.
- [ ] CI lints, renders, schema-validates, policy-checks and unit-tests charts and overlays, and shows the rendered diff on pull requests.
- [ ] Environment configuration lives in directories on one branch, separate from application code.
- [ ] Promotion copies an image digest from one environment to the next through a reviewed pull request; production never builds anything.
- [ ] Argo CD applications belong to AppProjects that restrict repositories, destinations and resource kinds; ApplicationSets generate repetitive Applications.
- [ ] Ordering is explicit: sync waves or `dependsOn` for CRDs, namespaces and migrations.
- [ ] Fields owned by other controllers are ignored, so applications settle; "OutOfSync" and "Degraded" both alert.
- [ ] No plain Secret is in Git; secrets come from Sealed Secrets, SOPS or, preferably, External Secrets Operator.
- [ ] The GitOps controller is monitored and backed up, and rebuilding a cluster from Git has been rehearsed.

## Common mistakes

- **A chart that templates everything.** Hundreds of options nobody tests. Expose what changes and fix the rest.
- **No values schema.** A typo renders a wrong manifest without an error.
- **Branches per environment.** Merges between them drift and conflict. Use directories.
- **Rebuilding per environment.** Production runs an image that was never tested. Promote the digest.
- **Mutable tags in Git (`:latest`, `:main`).** The cluster and Git disagree about what is running. Record digests.
- **Applications without projects.** Any team can deploy cluster-wide resources through Argo CD.
- **Ignoring controllers that edit your resources.** Self-heal and an HPA or webhook fight forever. Use `ignoreDifferences` or server-side apply field ownership.
- **Relying on Helm hooks under GitOps.** Ordering differs between tools. Use sync waves, `dependsOn`, or migrations that do not need ordering.
- **Committing "temporary" plain secrets.** Git history keeps them forever. Rotate them, and use one of the secret patterns.

## Summary

- Good charts have a small values surface, a JSON Schema, `required` checks, standard labels, SemVer and OCI publishing; test them with lint, template plus schema and policy checks, unit tests, chart-testing and diff.
- Kustomize: a base, overlays per environment, components for optional features; it can patch a Helm chart without forking it.
- GitOps layout: app code separate from environment config, directories not branches, promote digests by pull request, render manifests so reviews show what will apply.
- Argo CD: Applications with automated sync, prune and self-heal; AppProjects as the boundary; ApplicationSets with generators; sync waves; ignoreDifferences.
- Flux: sources, Kustomizations with `dependsOn`, HelmReleases with remediation, image automation, native SOPS.
- Secrets: Sealed Secrets, SOPS or External Secrets Operator, never plain Secrets in Git.
- Treat the reconciler as production infrastructure and rehearse rebuilding a cluster from Git.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Matt Butcher, Matt Farina and Josh Dolitsky, *Learning Helm* (O'Reilly, 2021). Chart structure, templates, dependencies, testing and repositories from Helm's maintainers.
- Billy Yuen, Alexander Matyushentsev, Todd Ekenstam and Jesse Suen, *GitOps and Kubernetes* (Manning, 2021). Repository strategies, environment promotion, secrets and the tools, by people behind Argo CD.
- OpenGitOps, [*GitOps Principles v1.0.0*](https://opengitops.dev/), the four principles in their agreed wording.

### Watch

- CNCF, Argo CD and Flux talks from KubeCon + CloudNativeCon on the [CNCF YouTube channel](https://www.youtube.com/@cncf); search "ApplicationSet", "Flux" or "GitOps at scale" for case studies of large estates.

### Reference

- [Helm documentation](https://helm.sh/docs/): [chart best practices](https://helm.sh/docs/chart_best_practices/), [schema files](https://helm.sh/docs/topics/charts/#schema-files), [chart hooks](https://helm.sh/docs/topics/charts_hooks/).
- [Kustomize documentation](https://kubectl.docs.kubernetes.io/references/kustomize/), including components.
- [Argo CD documentation](https://argo-cd.readthedocs.io/en/stable/): [ApplicationSet](https://argo-cd.readthedocs.io/en/stable/operator-manual/applicationset/), [sync waves](https://argo-cd.readthedocs.io/en/stable/user-guide/sync-waves/), [projects](https://argo-cd.readthedocs.io/en/stable/user-guide/projects/).
- [Flux documentation](https://fluxcd.io/flux/), including [image automation](https://fluxcd.io/flux/guides/image-update/) and [SOPS](https://fluxcd.io/flux/guides/mozilla-sops/).
- [chart-testing](https://github.com/helm/chart-testing), [helm-unittest](https://github.com/helm-unittest/helm-unittest), [kubeconform](https://github.com/yannh/kubeconform).
- [External Secrets Operator](https://external-secrets.io/), [Sealed Secrets](https://github.com/bitnami-labs/sealed-secrets), [SOPS](https://getsops.io/), [Kargo](https://docs.kargo.io/).
