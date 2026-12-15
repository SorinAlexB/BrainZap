# Exercises: 14.6 Kubernetes internals: control plane, operators, eBPF

1. **Easy: trace an apply.** Apply a Deployment in kind with `kubectl get events --watch` and API server audit logging, and annotate each step against the sequence diagram.
2. **Medium: etcd.** Take an etcd snapshot of a kind cluster, check its size, compact and defragment, and restore it to a new cluster.
3. **Medium: operator.** Build the Tenant operator with Kubebuilder: namespace, quota, role bindings and network policy, with status conditions and tests using envtest.
4. **Hard: eBPF.** Install Cilium with Hubble and Tetragon in kind, observe service flows, and write a Tetragon policy that alerts when a container in the orders namespace runs a shell.
