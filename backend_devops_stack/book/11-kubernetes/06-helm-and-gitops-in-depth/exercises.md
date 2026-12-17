# Exercises: 11.6 Helm and GitOps in depth

Use a local kind or k3d cluster.

1. **Easy: a chart that refuses bad input.** Write a chart for the orders service with a `values.schema.json` that requires `image.repository`, an `image.digest` matching `sha256:` plus 64 hex characters, and an integer `replicas` of at least 1. Show `helm template` failing for three different mistakes and succeeding for a correct file.
2. **Easy: base, overlays and a component.** Turn the chart's rendered output into a Kustomize base with `staging` and `prod` overlays (different replicas and resources) and a `hardening` component that adds a PodDisruptionBudget and a default-deny NetworkPolicy, used only by `prod`. Show the `kustomize build` diff between the two overlays.
3. **Medium: GitOps with promotion.** Install Argo CD or Flux, create an environment repository with `envs/dev`, `envs/staging` and `envs/prod`, and connect each to its own namespace. Write a script (or a CI job) that updates the dev digest automatically and opens a pull request to copy it to staging. Roll a bad release back with `git revert` and time how long the cluster takes to follow.
4. **Medium: order and ownership.** Add a migration Job that must finish before the Deployment, and an HPA that scales the Deployment. Make the sync order explicit (sync waves or `dependsOn`) and make the application settle despite the HPA. Show the before and after in the tool's status.
5. **Hard: secrets three ways.** Deliver the same database password to the orders service with Sealed Secrets, with SOPS and age, and with External Secrets Operator reading from a local Vault in dev mode. Rotate the password in each and write down what had to change in Git, in the cluster and in the secret store.
