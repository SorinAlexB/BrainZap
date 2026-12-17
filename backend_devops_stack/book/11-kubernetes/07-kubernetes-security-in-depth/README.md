# 11.7 Kubernetes security in depth: RBAC escalation, admission policy, runtime detection and multi-tenancy

> Track: **Deep** · Time: ~35 min · Prerequisites: [11.5 Kubernetes and container security](../05-kubernetes-security/README.md), [11.4 Operating clusters](../04-operating-clusters/README.md)
>
> You will be able to: trace the attack paths from one compromised pod to the cluster and the cloud, find RBAC permissions that are admin in disguise, harden the API server, kubelet, etcd and audit logging, write admission policies in CEL and roll them out safely, detect and respond to attacks at runtime with eBPF tools, and choose an isolation level for tenants from namespaces to sandboxed runtimes and separate clusters.

## Why this matters

Chapter [11.5](../05-kubernetes-security/README.md) set up the layers: RBAC, Pod Security, network policy, identity, signed images and runtime detection. This chapter is for the person who owns those layers for a platform: who has to answer "could this service account take over the cluster?", write the policies every team inherits, investigate the alert at 3 a.m., and decide whether two customers can share nodes. Real Kubernetes incidents rarely need a kernel exploit. They chain ordinary permissions (a token that can create pods, a node that can reach the metadata service, a webhook that fails open) into control of the cluster, and then of the cloud account behind it.

## The essentials

### How one pod becomes the cluster

```mermaid
flowchart LR
  rce["RCE in one app pod"]:::risk
  token["Mounted service-account token"]:::risk
  createpod["RBAC: create pods<br/>in the namespace"]:::risk
  anysa["New pod runs as any<br/>service account, mounts any secret"]:::risk
  priv["Privileged pod or hostPath /<br/>(no Pod Security)"]:::risk
  node["Root on the node:<br/>kubelet credentials, other pods"]:::risk
  imds["Cloud metadata API<br/>from the node"]:::risk
  cloud["Node's cloud role:<br/>registry push, other clusters"]:::risk
  rbac["Least-privilege RBAC,<br/>no token automount"]:::infra
  psa["Restricted Pod Security<br/>+ admission policy"]:::infra
  imdsblock["Metadata blocked or hop limit 1,<br/>workload identity"]:::infra
  detect["Runtime detection:<br/>shell, token read, host mount"]:::service
  rce -->|"read /var/run/secrets"| token
  token -->|"kubectl auth can-i"| createpod
  createpod -->|"spec.serviceAccountName"| anysa
  createpod -->|"privileged: true"| priv
  priv -->|"chroot /host"| node
  node -->|"169.254.169.254"| imds
  imds -->|"temporary credentials"| cloud
  rbac -.->|"breaks"| createpod
  psa -.->|"rejects"| priv
  imdsblock -.->|"refuses"| imds
  detect -.->|"alerts on each step"| node
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*The chain uses only configuration, never an exploit; each purple control breaks one link, and detection watches the whole chain.*

Microsoft's Threat Matrix for Kubernetes and the MITRE ATT&CK containers matrix catalogue these steps (initial access, execution, persistence, privilege escalation, credential access, lateral movement); they are a good checklist for detections and for red-team exercises.

### RBAC permissions that are admin in disguise

RBAC is additive and has no deny, so least privilege means not granting. Some grants look harmless and are not:

| Permission | Why it is dangerous |
| --- | --- |
| `create` on `pods` (or on Deployments, Jobs, CronJobs, DaemonSets) | The new pod can run as any service account in the namespace and mount any secret; without Pod Security it can be privileged and own the node. |
| `get` / `list` / `watch` on `secrets` | Every token and password in the namespace; `list` returns the values too. |
| `escalate`, `bind` on roles | Grant yourself permissions you do not have. |
| `impersonate` on users, groups or service accounts | Act as anyone, including `system:masters`. |
| `create` on `serviceaccounts/token` | Mint tokens for other service accounts. |
| `update` / `patch` on `nodes`, `get` on `nodes/proxy` | Taint nodes to attract workloads, or call the kubelet API to run commands in pods. |
| `create` / `update` on `mutatingwebhookconfigurations` or `validatingadmissionpolicies` | Rewrite or silently allow every object in the cluster. |
| `approve` on `certificatesigningrequests` with a `signer` | Issue client certificates for any identity. |
| Wildcards (`*` verbs or resources) | Include everything above, and every resource added later. |

Audit them regularly: `kubectl auth can-i --list --as=system:serviceaccount:<ns>:<sa>`, `kubectl who-can create pods -n prod` (the krew plugin), and tools such as rbac-tool and Kubescape that flag risky bindings. Treat a change to any binding that grants these as an admin change in review.

### Hardening the control plane and nodes

Managed services (EKS, GKE, AKS) run the control plane for you, but several settings remain yours, and on self-managed clusters all of them are:

- **API server**: anonymous authentication off (or limited to health endpoints), a private or IP-restricted endpoint, OIDC from your identity provider for people, no static token or basic-auth files, admission plugins including `NodeRestriction` (a kubelet can only modify its own node and pods).
- **Audit logging** with a policy that records what matters without drowning you: metadata for most requests, request bodies for changes to RBAC, webhooks and workloads, and never the contents of secrets (see In practice). Ship the log off the cluster.
- **etcd**: reachable only from the API server, with client-certificate authentication, and **encryption at rest** for Secrets through a KMS provider (KMS v2 has been stable since Kubernetes 1.29), so a stolen etcd backup or disk does not reveal them.
- **Kubelet**: anonymous auth off, webhook authorisation on (the API server decides what callers may do), read-only port 10255 disabled, and certificate rotation on.
- **Nodes**: a minimal, immutable OS image, no SSH by default, the cloud metadata service limited to the node (IMDSv2 with a hop limit of 1 on AWS, metadata concealment or Workload Identity on GKE), and pods reaching the cloud only through workload identity.

The CIS Kubernetes Benchmark lists these controls with checks, and kube-bench runs them; for managed services use the provider-specific benchmark, since many checks do not apply.

### Admission policy in depth

Admission is the last point where a bad object can be stopped before it exists. Three engines are common:

| | ValidatingAdmissionPolicy | Kyverno | OPA Gatekeeper |
| --- | --- | --- | --- |
| Where it runs | In the API server, no webhook | Webhook (and CLI, background scans) | Webhook (and audit) |
| Language | CEL expressions | YAML patterns, CEL, JMESPath | Rego |
| Validate / mutate / generate | Validate (CEL mutation is maturing, as of 2026) | All three, plus image verification | Validate, mutate |
| Availability risk | None beyond the API server | Webhook must be up; failure policy matters | Same |
| Best for | Simple, high-volume rules with no external data | Teams that want YAML policies, image signatures, generated defaults | Organisations already using OPA elsewhere |

`ValidatingAdmissionPolicy` is stable since Kubernetes 1.30 and needs no extra component, which makes it a good default for rules such as "no privileged containers" or "images only from our registry". Webhook engines add mutation, generation of default objects (a NetworkPolicy for every new namespace) and signature verification ([14.11](../../14-specialisations/11-appsec-and-supply-chain-depth/README.md)).

Roll out every policy in stages: **audit** (record violations in policy reports, change nothing), **warn** (users see a warning in `kubectl` output), then **deny**, namespace by namespace. Exempt system namespaces explicitly, and keep exceptions as reviewed objects with an owner and an expiry, not as wildcards in the policy. For webhooks, choose the failure policy deliberately: `Fail` (closed) is safer but makes the webhook a dependency of every deploy, so run it highly available with a short timeout; `Ignore` (open) keeps deploys working during an outage and silently lets everything through.

### Runtime detection and response

Prevention will miss something. Runtime security tools watch system calls and kernel events with eBPF: **Falco** (CNCF graduated) matches events against rules and raises alerts; **Tetragon** (part of Cilium) can also enforce, for example by killing a process that opens a sensitive file. Useful detections are specific: a shell spawned in a container that never runs one, reads of the service-account token or `/etc/shadow`, writes below `/usr/bin` in a running container, outbound connections to the metadata address or to mining pools, `kubectl exec` into production pods, a new privileged pod or host mount, and package managers running in containers.

```mermaid
sequenceDiagram
  autonumber
  participant F as Falco / Tetragon
  participant OC as On-call
  participant K as Kubernetes API
  participant N as Node
  participant E as Evidence store
  F->>OC: Alert: shell in prod/orders-7d9f, then read of SA token
  OC->>K: Label pod quarantine=true (policy isolates it: deny all egress and ingress)
  OC->>K: Remove the pod from its Service (relabel), scale a clean replica
  OC->>N: Cordon the node so nothing new lands there
  OC->>N: Checkpoint the container and capture its filesystem diff and process list
  N-->>E: Checkpoint archive, logs, audit events for the SA
  OC->>K: Revoke what the token could reach: rotate secrets, review audit log for its API calls
  OC->>K: Delete the pod and drain or replace the node once evidence is safe
  Note over OC,E: Deleting the pod first destroys the evidence. Isolate, preserve, then remove
```

*Contain without destroying evidence: isolate the pod with a quarantine network policy, preserve its state, scope what its identity did, and only then remove it.*

Kubernetes can checkpoint a running container through the kubelet (forensic container checkpointing, beta since 1.30), which keeps memory and filesystem state for offline analysis. Rehearse this once: it is the part of incident response that cannot be improvised.

### Multi-tenancy: how much isolation is enough

Sharing a cluster between teams or customers is a spectrum:

- **Soft multi-tenancy** (trusted teams in one company): a namespace per team with RBAC, ResourceQuota and LimitRange, default-deny NetworkPolicies, restricted Pod Security, and admission policies that stop one team from affecting another (no cluster-scoped objects, no host ports). The kernel is still shared.
- **Virtual control planes** (vCluster, Kamaji and similar): each tenant gets its own API server and can install CRDs and operators, while workloads still run on shared nodes. Good for platform teams offering "a cluster" per team without the cost.
- **Sandboxed runtimes**: gVisor (a user-space kernel) or Kata Containers (a lightweight VM per pod), selected per pod with a RuntimeClass. They put a second boundary between an untrusted workload and the host kernel at some cost in performance and compatibility. Use them for code you did not write: customer plugins, CI jobs, notebook servers.
- **Dedicated nodes** per tenant with taints, tolerations and node affinity, so a container escape lands on the tenant's own nodes.
- **Separate clusters** (or separate cloud accounts) for hostile tenants and for regulatory separation. The control plane and its CRDs are shared state; no namespace setting isolates them.

The deciding question is what happens after a container escape: if one tenant reaching another tenant's data is unacceptable, the boundary must be a VM or a cluster, not a namespace.

## In practice

An audit policy that keeps volume low and catches what matters (rules match in order, first match wins):

```yaml
apiVersion: audit.k8s.io/v1
kind: Policy
omitStages: ["RequestReceived"]
rules:
  - level: None                                # high-volume, low-value noise
    users: ["system:kube-proxy"]
    verbs: ["watch"]
  - level: None
    resources: [{ group: "", resources: ["events"] }]
  - level: Metadata                            # who touched secrets, never their contents
    resources: [{ group: "", resources: ["secrets", "configmaps", "serviceaccounts/token"] }]
  - level: RequestResponse                     # full detail for privilege changes
    resources:
      - { group: "rbac.authorization.k8s.io" }
      - { group: "admissionregistration.k8s.io" }
      - { group: "certificates.k8s.io" }
  - level: Request                             # exec, attach and port-forward into pods
    resources: [{ group: "", resources: ["pods/exec", "pods/attach", "pods/portforward"] }]
  - level: Request                             # workload changes
    verbs: ["create", "update", "patch", "delete"]
    resources:
      - { group: "", resources: ["pods"] }
      - { group: "apps" }
      - { group: "batch" }
  - level: Metadata                            # everything else
```

A ValidatingAdmissionPolicy, in CEL, that denies privileged containers and host namespaces in every namespace labelled `tenant`, plus its binding, starting in audit-and-warn mode:

```yaml
apiVersion: admissionregistration.k8s.io/v1
kind: ValidatingAdmissionPolicy
metadata:
  name: no-privileged-workloads
spec:
  failurePolicy: Fail
  matchConstraints:
    resourceRules:
      - apiGroups: [""]
        apiVersions: ["v1"]
        operations: ["CREATE", "UPDATE"]
        resources: ["pods"]
  validations:
    - expression: >-
        object.spec.containers.all(c, !has(c.securityContext) ||
          !has(c.securityContext.privileged) || c.securityContext.privileged == false)
      message: "Privileged containers are not allowed."
    - expression: >-
        !(has(object.spec.hostNetwork) && object.spec.hostNetwork) &&
        !(has(object.spec.hostPID) && object.spec.hostPID) &&
        !(has(object.spec.hostIPC) && object.spec.hostIPC)
      message: "Host namespaces are not allowed."
---
apiVersion: admissionregistration.k8s.io/v1
kind: ValidatingAdmissionPolicyBinding
metadata:
  name: no-privileged-workloads-tenants
spec:
  policyName: no-privileged-workloads
  validationActions: ["Audit", "Warn"]         # switch to ["Deny"] after a clean week of audit events
  matchResources:
    namespaceSelector:
      matchExpressions:
        - { key: tenant, operator: Exists }
```

A Falco rule for an interactive shell in a production container, using Falco's built-in macros:

```yaml
- rule: Shell in production container
  desc: An interactive shell started in a container in a prod namespace
  condition: >
    spawned_process and container and shell_procs and proc.tty != 0
    and k8s.ns.name startswith "prod"
  output: >
    Shell in container (user=%user.name ns=%k8s.ns.name pod=%k8s.pod.name
    container=%container.name image=%container.image.repository cmd=%proc.cmdline)
  priority: WARNING
  tags: [container, shell, mitre_execution]
```

Untrusted code on a sandboxed runtime: define the RuntimeClass once (the handler must be installed on the nodes), then opt pods in:

```yaml
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: gvisor
handler: runsc
scheduling:
  nodeSelector: { sandbox: gvisor }           # only nodes with gVisor installed
---
apiVersion: v1
kind: Pod
metadata: { name: customer-plugin-42, namespace: plugins }
spec:
  runtimeClassName: gvisor
  automountServiceAccountToken: false
  containers:
    - name: plugin
      image: registry.example.com/plugins/customer-42@sha256:9b2e...
      securityContext:
        runAsNonRoot: true
        allowPrivilegeEscalation: false
        capabilities: { drop: ["ALL"] }
```

## Production checklist

- [ ] RBAC is reviewed for the disguised-admin permissions (create pods, secrets, escalate, bind, impersonate, tokens, nodes/proxy, webhooks, CSR approval, wildcards).
- [ ] Anonymous access is off on the API server and kubelets; `NodeRestriction` is enabled; the API endpoint is private or restricted.
- [ ] An audit policy records RBAC, webhook and exec activity in detail, metadata for secrets, and ships logs off the cluster.
- [ ] Secrets are encrypted at rest with a KMS provider; etcd is reachable only from the API server.
- [ ] Pods cannot reach the cloud metadata service except through workload identity.
- [ ] Admission policies roll out audit, then warn, then deny; exceptions have owners and expiry dates; webhook failure policies are chosen deliberately.
- [ ] Runtime detection covers shells, token reads, host mounts, metadata access and exec into production, and alerts reach on-call.
- [ ] A container-incident runbook (quarantine, cordon, checkpoint, scope, remove) has been rehearsed.
- [ ] The tenancy model is written down, and untrusted code runs on sandboxed runtimes, dedicated nodes or separate clusters.

## Common mistakes

- **Reviewing only ClusterRoles named admin.** A namespaced Role with `create pods` and access to a privileged service account is just as strong.
- **Deleting the compromised pod first.** The evidence goes with it; isolate and preserve before removing.
- **A webhook that fails open without anyone knowing.** During its outage every policy is off; alert on webhook errors and timeouts.
- **Policies enforced cluster-wide on day one.** System components break; roll out with audit and warn, namespace by namespace.
- **Logging secret contents in the audit log.** `Request` level on secrets writes their values to your log pipeline; use `Metadata`.
- **Treating namespaces as a security boundary between hostile tenants.** They share a kernel and a control plane; use VMs or separate clusters.

## Summary

- Attackers chain ordinary permissions: token, create pods, privileged pod, node, metadata, cloud. Break each link and detect every step.
- Several RBAC grants are admin in disguise; audit them with `can-i`, who-can and scanners, and review binding changes as admin changes.
- Harden the API server, kubelet and etcd, encrypt secrets with KMS, block metadata access, and keep a focused audit log off the cluster.
- Use ValidatingAdmissionPolicy for simple CEL rules and Kyverno or Gatekeeper for mutation, generation and signatures; roll out audit, warn, deny.
- Detect at runtime with Falco or Tetragon, and respond by isolating, preserving evidence (checkpoints), scoping, then removing.
- Pick tenant isolation by the cost of an escape: namespaces for trusted teams, virtual control planes, sandboxed runtimes, dedicated nodes, or separate clusters.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Andrew Martin and Michael Hausenblas, *Hacking Kubernetes* (O'Reilly, 2021): threat-model-driven attacks and defences.
- Liz Rice, *Container Security*, 2nd edition (O'Reilly): namespaces, cgroups, capabilities and sandboxing from first principles.
- Kubernetes documentation, [RBAC good practices](https://kubernetes.io/docs/concepts/security/rbac-good-practices/), [Auditing](https://kubernetes.io/docs/tasks/debug/debug-cluster/audit/), [Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/).

### Watch

- Ian Coldwater and Duffie Cooley, "The Path Less Traveled: Abusing Kubernetes Defaults" (Black Hat USA 2019), on the Black Hat YouTube channel.

### Reference

- [ValidatingAdmissionPolicy](https://kubernetes.io/docs/reference/access-authn-authz/validating-admission-policy/), [Encrypting Secret data at rest with KMS](https://kubernetes.io/docs/tasks/administer-cluster/kms-provider/), [Forensic container checkpointing](https://kubernetes.io/blog/2022/12/05/forensic-container-checkpointing-alpha/).
- Bishop Fox, [Bad Pods: Kubernetes pod privilege escalation](https://bishopfox.com/blog/kubernetes-pod-privilege-escalation): what each dangerous pod setting gives an attacker.
- [Microsoft Threat Matrix for Kubernetes](https://microsoft.github.io/Threat-Matrix-for-Kubernetes/), [Falco rules](https://falco.org/docs/concepts/rules/), [Tetragon](https://tetragon.io/docs/), [gVisor](https://gvisor.dev/docs/), [Kata Containers](https://katacontainers.io/docs/), [vCluster](https://www.vcluster.com/docs).
