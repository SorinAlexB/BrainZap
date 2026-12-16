# Exercises: 11.5 Kubernetes and container security

1. **Easy: restricted namespace.** Label the `shop` namespace to enforce the restricted profile, deploy the orders service, and fix every violation it reports.
2. **Medium: RBAC review.** List what each service account can do with `kubectl auth can-i --list`, remove anything not needed, and disable token automounting where the API is unused.
3. **Medium: benchmark.** Run kube-bench and Kubescape (or Trivy) against a kind cluster. Fix three findings and explain why the rest are accepted or not applicable.
4. **Hard: attack and defend.** From a deliberately weakened pod (privileged, cluster-admin token), show how you could read secrets in other namespaces. Then apply this chapter's controls and show each step failing, with Falco or Tetragon alerting on the attempt.
