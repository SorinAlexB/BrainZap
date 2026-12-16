# Exercises: 11.3 Helm, Kubernetes in production and GitOps

1. **Easy: overlays.** Convert the orders manifests into a Kustomize base with `staging` and `prod` overlays (different replicas, resources and config).
2. **Medium: GitOps.** Install Argo CD or Flux in kind, point it at a git repository with your overlays, and deploy by committing. Then `kubectl edit` the deployment and watch it revert. Roll back a bad release with `git revert`.
3. **Medium: resilience objects.** Add an HPA (CPU, with correct requests), a PDB and zone topology spread (label kind nodes with fake zones). Drain a node during a load test and show no errors.
4. **Hard: lock it down.** Add default-deny NetworkPolicies so that only the gateway can reach orders and only orders can reach PostgreSQL, enforce the `restricted` Pod Security Standard on the namespace, and add a Kyverno policy rejecting images from other registries. Prove each with a failing attempt.
