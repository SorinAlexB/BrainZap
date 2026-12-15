# Exercises: 12.4 Kubernetes essentials

1. **Easy: deploy.** Deploy the orders service and PostgreSQL (for local practice only) to kind with the manifests from the chapter. Reach it with `kubectl port-forward` and create an order.
2. **Medium: break it five ways.** Cause and diagnose each status: Pending (huge request), ImagePullBackOff (bad tag), CrashLoopBackOff (missing secret), OOMKilled (low limit), and a Service with no endpoints (wrong selector). Write down the command that revealed each.
3. **Medium: lossless rollouts.** Run a load test while rolling out a new image. Count errors. Add a preStop delay and correct SIGTERM handling, and repeat until there are none.
4. **Hard: requests from data.** Load-test the service and record CPU and memory per pod at your target traffic. Set requests and limits from the data, then show what happens with a CPU limit set to half your measured peak (look at throttling metrics and latency).
