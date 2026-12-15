# 9.4 Jenkins pipelines

> Track: **Core** · Time: ~20 min · Prerequisites: [9.3 Continuous integration with GitHub Actions and GitLab CI](../03-continuous-integration-with-github-actions/README.md)
>
> You will be able to: write a declarative Jenkinsfile with stages, parallel steps, credentials and post actions; run builds on ephemeral agents in Kubernetes; share pipeline code with shared libraries; and run Jenkins itself as code with Configuration as Code and a small, maintained plugin set.

## Why this matters

Jenkins is still one of the most widely deployed CI/CD servers, especially in enterprises, regulated industries and on-premises estates. Many backend and DevOps engineers inherit a Jenkins installation, and the difference between a pleasant one and a fragile one is almost entirely in how it is run: pipelines as code, ephemeral agents, few plugins, configuration in Git, and a hardened controller. The same CI principles from [9.3](../03-continuous-integration-with-github-actions/README.md) apply; this chapter is how to express them in Jenkins.

## The essentials

### Controller and agents

```mermaid
flowchart LR
  Git[(Git server)]:::data -->|"webhook: push or PR"| Ctl
  subgraph JC["Jenkins controller (no builds run here)"]
    Ctl[Scheduler and UI]:::service
    CasC["jenkins.yaml<br/>Configuration as Code"]:::note
    Lib["Shared library<br/>vars/*.groovy"]:::note
  end
  Ctl -->|"launch pod per build"| K8s
  subgraph K8s["Kubernetes cluster"]
    A1["Agent pod: jnlp + build container"]:::infra
    A2["Agent pod: jnlp + docker build tool"]:::infra
  end
  A1 -->|"test results, artifacts"| Ctl
  A2 -->|"push image by digest"| Reg[(Container registry)]:::data
  Ctl -->|"credentials bound per step"| A2
  A1 -.->|"pod deleted after build"| Gone[Clean slate next time]:::note
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The controller schedules and stores results; builds run on short-lived agent pods, so no build can poison the next one or the controller.*

- The **controller** hosts the UI, job configuration, credentials and build history. Set its own executors to zero so no build code runs on it.
- **Agents** run builds. Prefer ephemeral agents: Kubernetes pods (Kubernetes plugin), cloud VMs or containers created per build, over long-lived machines that accumulate state.

### Pipeline as code

A `Jenkinsfile` in the repository defines the pipeline. **Declarative pipeline** syntax (`pipeline { ... }`) is structured and validated; **scripted pipeline** is free-form Groovy. Use declarative, and put complex logic in shared libraries rather than inline Groovy.

**Multibranch pipelines** (or organisation folders) discover branches and pull requests automatically and run each one's Jenkinsfile.

### Shared libraries

A shared library is a Git repository of reusable steps (`vars/buildAndPush.groovy`) and classes, loaded with `@Library('platform@v3') _`. It is how a platform team gives fifty services the same build, scan and deploy steps. Pin library versions as you would any dependency, and review changes, because the library runs in every pipeline.

### Credentials

Store secrets in Jenkins credentials (or, better, fetch them from a vault through a plugin) and bind them only to the steps that need them with `withCredentials` or the `credentials()` helper. Jenkins masks bound values in logs, but masking is not perfect: never `echo` a secret. Where the cloud supports it, use OIDC-style short-lived identity instead of stored keys ([6.5](../../06-security/05-secrets-and-identity/README.md)).

### Running Jenkins as code

- **Configuration as Code (JCasC)**: the controller's whole configuration (security realm, clouds, credentials references, tools) in a `jenkins.yaml` in Git. Rebuild a controller from scratch in minutes.
- **Plugins**: each plugin is code with its own vulnerabilities and upgrade risk. Keep the list short, pinned in a `plugins.txt`, and update on a schedule after reading Jenkins security advisories.
- **Job DSL or organisation folders** create jobs from code, so nothing is clicked into existence by hand.
- **Backups** of `JENKINS_HOME` (or rebuildability from code plus build history in object storage).

## In practice

A declarative Jenkinsfile with a Kubernetes agent, parallel checks, a gated deploy and cleanup:

```groovy
pipeline {
  agent {
    kubernetes {
      yamlFile 'ci/agent-pod.yaml'      // python + buildkit containers, resource limits set
      defaultContainer 'python'
    }
  }
  options {
    timeout(time: 30, unit: 'MINUTES')
    disableConcurrentBuilds(abortPrevious: true)
    buildDiscarder(logRotator(numToKeepStr: '50'))
  }
  environment {
    IMAGE = "registry.example.com/orders:${env.GIT_COMMIT}"
  }
  stages {
    stage('Checks') {
      parallel {
        stage('Lint')  { steps { sh 'make lint' } }
        stage('Tests') { steps { sh 'make test'; junit 'reports/junit.xml' } }
        stage('Deps')  { steps { sh 'make audit' } }
      }
    }
    stage('Build image') {
      steps {
        container('buildkit') {
          withCredentials([usernamePassword(credentialsId: 'registry-push',
                           usernameVariable: 'REG_USER', passwordVariable: 'REG_PASS')]) {
            sh 'ci/build-and-push.sh "$IMAGE"'
          }
        }
      }
    }
    stage('Deploy to staging') {
      when { branch 'main' }
      steps { sh 'ci/deploy.sh staging "$IMAGE"' }
    }
    stage('Deploy to production') {
      when { branch 'main' }
      input { message 'Promote to production?'; submitter 'release-managers' }
      steps { sh 'ci/deploy.sh production "$IMAGE"' }
    }
  }
  post {
    failure { echo "Build failed: ${env.BUILD_URL}" }   // or notify chat
  }
}
```

Note the single quotes around shell commands that use secrets: Groovy string interpolation (`"${REG_PASS}"`) would leak the value into the command line, and Jenkins warns about it.

## Production checklist

- [ ] Every pipeline is a Jenkinsfile in Git; no hand-configured jobs.
- [ ] The controller has zero executors; builds run on ephemeral agents.
- [ ] Controller configuration lives in JCasC; plugins are few, pinned and updated on a schedule.
- [ ] Credentials are bound per step, never interpolated in Groovy strings, and come from a vault where possible.
- [ ] Shared libraries are versioned and reviewed.
- [ ] Authentication goes through SSO with role-based authorisation; anonymous access is off.

## Common mistakes

- **Builds on the controller.** A malicious or buggy build can read every credential and job.
- **Snowflake agents.** Long-lived agents drift, fill disks and leak state between builds.
- **Plugin sprawl.** Hundreds of plugins make upgrades risky, so nobody upgrades, so vulnerabilities pile up.
- **Clicking jobs together in the UI.** Nobody can review, reproduce or restore them.
- **Groovy interpolation of secrets.** The secret appears in process listings and possibly logs.

## Summary

- The controller schedules; ephemeral agents (often Kubernetes pods) build.
- Declarative Jenkinsfiles in Git, multibranch discovery, and shared libraries for reuse.
- Bind credentials narrowly and keep them out of Groovy strings.
- Run Jenkins itself as code: JCasC, pinned plugins, Job DSL, backups.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Brent Laster, *Jenkins 2: Up and Running* (O'Reilly, 2018). Still the most thorough book on pipeline as code.
- Jenkins, [Pipeline handbook](https://www.jenkins.io/doc/book/pipeline/) and [Pipeline syntax](https://www.jenkins.io/doc/book/pipeline/syntax/).
- Jenkins, [Securing Jenkins](https://www.jenkins.io/doc/book/security/).

### Watch

- freeCodeCamp, [Learn Jenkins by building a CI/CD pipeline](https://www.freecodecamp.org/news/learn-jenkins-by-building-a-ci-cd-pipeline/) (article and full video course).

### Reference

- [Configuration as Code plugin](https://plugins.jenkins.io/configuration-as-code/), [Kubernetes plugin](https://plugins.jenkins.io/kubernetes/), [Jenkins security advisories](https://www.jenkins.io/security/advisories/).
