# Exercises: 14.6 Kubernetes internals: control plane, operators, eBPF

1. **Easy: trace an apply.** Apply a Deployment in kind with `kubectl get events --watch` and API server audit logging, and annotate each step against the sequence diagram.
2. **Medium: etcd.** Take an etcd snapshot of a kind cluster, check its size, compact and defragment, and restore it to a new cluster.
3. **Medium: operator.** Build the Tenant operator with Kubebuilder: namespace, quota, role bindings and network policy, with status conditions and tests using envtest.
4. **Hard: eBPF.** Install Cilium with Hubble and Tetragon in kind, observe service flows, and write a Tetragon policy that alerts when a container in the orders namespace runs a shell.
5. **Medium: requests, limits and eviction.** In a kind cluster with one small worker node, run three copies of a memory-hungry pod, one in each QoS class. Push the node into memory pressure with a fourth pod and record the eviction order and the events. Then remove the CPU limit from a latency-sensitive test service and compare its p99 latency under load with the limit in place.
6. **Hard: protect the API server.** Write a deliberately bad controller that lists all pods every second. Watch API server latency and `apiserver_flowcontrol_*` metrics, then give it its own FlowSchema and low priority level and show that kubectl and the kubelets stay responsive. Replace one of your admission webhooks with a ValidatingAdmissionPolicy and compare write latency.
