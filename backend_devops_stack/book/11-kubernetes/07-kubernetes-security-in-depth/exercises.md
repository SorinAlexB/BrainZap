# Exercises: 11.7 Kubernetes security in depth

Use a local kind or k3d cluster.

1. **Easy: find the disguised admins.** Create three service accounts with Roles granting `create pods`, `list secrets` and `impersonate` respectively. For each, run `kubectl auth can-i --list --as=...` and write down, in one sentence, how an attacker holding its token would reach cluster-admin or the secrets of another workload.
2. **Medium: a focused audit log.** Enable auditing on a kind cluster with the chapter's policy, then perform: a secret read, a RoleBinding change, a `kubectl exec` and a Deployment update. Show which level each produced, and prove the secret value does not appear in the log.
3. **Medium: an admission policy rolled out safely.** Apply the chapter's ValidatingAdmissionPolicy with `Audit` and `Warn`, create a privileged pod in a `tenant` namespace and find the audit annotation and the warning. Switch to `Deny`, confirm the pod is rejected, and confirm `kube-system` is unaffected.
4. **Hard: detect and respond.** Install Falco with the chapter's rule, open a shell in a pod in a `prod-orders` namespace and read its service-account token. Then run the response: quarantine the pod with a NetworkPolicy, cordon its node, collect logs and the audit events for its service account, and write a one-page timeline.
5. **Hard: sandbox untrusted code.** Install gVisor on one node (or use a managed option), create the RuntimeClass and run the same container with and without it. Compare `dmesg`, `uname -a` and a simple benchmark inside both, and write when the overhead is worth it.
