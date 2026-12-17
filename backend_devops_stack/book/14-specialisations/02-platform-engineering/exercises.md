# Exercises: 14.2 Platform engineering: golden paths and developer portals

1. **Easy: user research.** Interview two developers (or yourself) about the steps to ship a new service today, and list the three slowest or most error-prone steps.
2. **Medium: template.** Build a repository template for a Go or Node.js service with Dockerfile, CI workflow, Helm chart, catalogue file and default dashboards.
3. **Medium: portal.** Run Backstage locally, import the orders services from catalogue files, and add a software template that scaffolds the repository from exercise 2.
4. **Hard: measure.** Define a scorecard and the platform metrics you would report monthly, and automate collecting time to first deploy for new services.
5. **Hard: a platform API.** Install Crossplane in a local cluster, define a namespaced `Bucket` API with two sizes, write a Composition for a local or cloud provider, and add a Kyverno or Gatekeeper policy that rejects untagged buckets. Show the status a team sees when the request is rejected and when it succeeds.
