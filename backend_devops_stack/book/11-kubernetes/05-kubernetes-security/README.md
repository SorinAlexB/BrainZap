# 11.5 Kubernetes and container security

> Track: **Core** · Time: ~20 min · Prerequisites: [11.2 Kubernetes networking, ingress and service mesh](../02-networking-ingress-and-service-mesh/README.md), [6.5 Secrets and identity](../../06-security/05-secrets-and-identity/README.md)
>
> You will be able to: secure a cluster in layers (API access and RBAC, workload hardening with Pod Security Standards, network isolation, secrets, image policy and runtime detection), check it against the CIS benchmark, and avoid the misconfigurations attackers look for first.

## Why this matters

A Kubernetes cluster is a powerful API that can run any code on any node. One over-privileged service account, one privileged pod or one exposed dashboard can turn a bug in a single application into control of the whole cluster and the cloud account behind it. Security here is mostly configuration, which means it can be done right from the start and checked automatically.

## The essentials

### Think in layers

```mermaid
flowchart TB
  Att[Attacker with RCE in one app pod]:::risk
  Att -->|"1. reads mounted SA token"| API{"API server:<br/>RBAC allows?"}:::service
  API -->|"least privilege: no"| Stop1[Blocked]:::note
  Att -->|"2. tries privileged escape"| PSA{"Pod Security:<br/>restricted?"}:::service
  PSA -->|"non-root, no privilege,<br/>dropped capabilities"| Stop2[Blocked]:::note
  Att -->|"3. scans other services"| NP{"NetworkPolicy<br/>default deny?"}:::service
  NP -->|"no path allowed"| Stop3[Blocked]:::note
  Att -->|"4. calls cloud metadata API"| IMDS{"Metadata blocked,<br/>workload identity scoped?"}:::service
  IMDS -->|"only this pod's role"| Stop4[Limited blast radius]:::note
  Att -->|"5. runs a miner or shell"| RT["Runtime detection:<br/>Falco or Tetragon alert"]:::infra
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Assume one pod will be compromised; each layer limits what the attacker can do next, and runtime detection tells you it happened.*

### 1. The API server and RBAC

- Use the provider's managed control plane where possible, with a private or IP-restricted API endpoint and SSO for humans.
- **RBAC** least privilege: Roles bound per namespace, no `cluster-admin` for people day to day, none for applications. Watch for dangerous verbs: `create pods`, `get secrets`, `escalate`, `bind`, `impersonate`, wildcards.
- Every workload gets its own **ServiceAccount**; set `automountServiceAccountToken: false` unless the pod talks to the API.
- Turn on audit logging and ship it to your SIEM.

### 2. Workload hardening: Pod Security Standards

Kubernetes defines three profiles (privileged, baseline, restricted), enforced by the built-in Pod Security Admission per namespace label. Aim for **restricted** for applications: run as non-root, no privilege escalation, drop all capabilities, a seccomp profile (`RuntimeDefault`), no host namespaces or host paths, and a read-only root filesystem where possible. Add resource limits so one pod cannot starve a node.

### 3. Network isolation

Default-deny NetworkPolicies per namespace with explicit allows ([11.2](../02-networking-ingress-and-service-mesh/README.md)); block pod access to the cloud metadata endpoint unless needed; mTLS between services if you run a mesh.

### 4. Secrets and cloud identity

Kubernetes Secrets are only base64-encoded. Enable encryption at rest (with a KMS provider), restrict `get`/`list` on secrets in RBAC, and prefer syncing from a secrets manager (External Secrets Operator, the Secrets Store CSI driver). For cloud access, use **workload identity** (EKS Pod Identity or IRSA, GKE Workload Identity, Azure Workload Identity) so each service account maps to a narrowly scoped cloud role and no keys are stored ([6.5](../../06-security/05-secrets-and-identity/README.md)).

### 5. Supply chain and admission

Only allow images from your registry, by digest, signed by your pipeline, and scanned. Enforce it with an admission policy (Kyverno, Gatekeeper or ValidatingAdmissionPolicy) ([10.5](../../10-cloud-and-infrastructure/05-iac-security-and-policy-as-code/README.md), [6.7](../../06-security/07-software-supply-chain/README.md)).

### 6. Nodes, runtime and upgrades

Use minimal, managed node images and keep Kubernetes within supported versions. Runtime security tools (Falco, Tetragon) detect shells in containers, unexpected processes and sensitive file access. Check the cluster against the **CIS Kubernetes Benchmark** with kube-bench and scan running workloads and RBAC with tools such as Kubescape or Trivy's Kubernetes mode.

## In practice

A restricted namespace and a hardened deployment:

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: shop
  labels:
    pod-security.kubernetes.io/enforce: restricted
    pod-security.kubernetes.io/warn: restricted
---
apiVersion: v1
kind: ServiceAccount
metadata: { name: orders, namespace: shop }
automountServiceAccountToken: false
---
apiVersion: apps/v1
kind: Deployment
metadata: { name: orders, namespace: shop }
spec:
  replicas: 3
  selector: { matchLabels: { app: orders } }
  template:
    metadata: { labels: { app: orders } }
    spec:
      serviceAccountName: orders
      securityContext:
        runAsNonRoot: true
        seccompProfile: { type: RuntimeDefault }
      containers:
        - name: orders
          image: registry.example.com/orders@sha256:3f1c...   # pinned digest, signed in CI
          ports: [{ containerPort: 8080 }]
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities: { drop: ["ALL"] }
          resources:
            requests: { cpu: 100m, memory: 256Mi }
            limits: { memory: 256Mi }
          volumeMounts: [{ name: tmp, mountPath: /tmp }]
      volumes: [{ name: tmp, emptyDir: {} }]
```

Check what an identity can do: `kubectl auth can-i --list --as=system:serviceaccount:shop:orders -n shop`.

## Production checklist

- [ ] API endpoint is private or IP-restricted; humans use SSO; audit logs are shipped.
- [ ] RBAC is least privilege; no application has cluster-admin, `create pods` or broad secret access.
- [ ] Application namespaces enforce the restricted Pod Security Standard.
- [ ] Default-deny NetworkPolicies and blocked metadata access.
- [ ] Secrets are encrypted at rest and synced from a secrets manager; cloud access uses workload identity.
- [ ] Admission policy allows only signed images from your registry.
- [ ] kube-bench and a workload scanner run regularly; runtime detection alerts go to on-call.

## Common mistakes

- **Privileged or root containers "to make it work".** One bug becomes node takeover.
- **The default service account with a mounted token everywhere.** Any compromise can query the API.
- **Granting `create pods` lightly.** Whoever can create pods can mount any secret in the namespace and, without pod security, the node.
- **Treating Secrets as encrypted.** Base64 is encoding, not encryption.
- **Exposed dashboards and kubelets.** Unauthenticated management interfaces are among the first things scanners find.

## Summary

- Assume a pod will be compromised and limit each next step: RBAC, pod security, network, identity.
- Enforce the restricted Pod Security Standard and give each workload its own minimal service account.
- Encrypt and externalise secrets; use workload identity for cloud access.
- Admit only signed, scanned images; detect runtime anomalies; benchmark regularly.

For RBAC escalation paths, audit policies, CEL admission policies, runtime incident response and tenant isolation, read the Deep chapter [11.7 Kubernetes security in depth](../07-kubernetes-security-in-depth/README.md) when you own a platform's cluster security.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Andrew Martin and Michael Hausenblas, *Hacking Kubernetes* (O'Reilly, 2021).
- NSA and CISA, [Kubernetes Hardening Guide](https://media.defense.gov/2022/Aug/29/2003066362/-1/-1/0/CTR_KUBERNETES_HARDENING_GUIDANCE_1.2_20220829.PDF) (version 1.2, 2022).
- Kubernetes documentation, [Security](https://kubernetes.io/docs/concepts/security/) and [Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/).

### Watch

- Brad Geesaman, Jimmy Mesta, Tabitha Sable and Peter Benjamin, "Attacking and Defending Kubernetes Clusters: A Guided Tour" (KubeCon North America 2019 tutorial), on the CNCF YouTube channel.
- Kubernetes Podcast from Google, [Attacking and Defending Kubernetes, with Ian Coldwater](https://kubernetespodcast.com/episode/065-attacking-and-defending-kubernetes/) (episode 65, 2019).

### Reference

- [CIS Kubernetes Benchmark](https://www.cisecurity.org/benchmark/kubernetes), [kube-bench](https://github.com/aquasecurity/kube-bench), [Kubescape](https://kubescape.io/), [Falco](https://falco.org/), [Tetragon](https://tetragon.io/).
