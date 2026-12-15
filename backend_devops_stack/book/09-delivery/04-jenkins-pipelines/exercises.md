# Exercises: 9.4 Jenkins pipelines

1. **Easy: run Jenkins as code.** Start Jenkins in a container with a `plugins.txt` and a `jenkins.yaml` (JCasC) that sets up an admin from an environment variable and zero controller executors.
2. **Medium: Jenkinsfile.** Port your GitHub Actions or GitLab pipeline for the orders service to a declarative Jenkinsfile with parallel checks, JUnit reports and a timeout.
3. **Medium: ephemeral agents.** Run builds on Kubernetes pod agents (kind or minikube is fine) and prove two builds do not share workspace state.
4. **Hard: shared library.** Extract build, scan and push into a versioned shared library, use it from two services, and add a production deploy stage gated by an input approval from a named group.
