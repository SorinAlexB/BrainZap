# Exercises: 11.2 Containers and Docker

1. **Easy: measure.** Build the orders service with a naive single-stage Dockerfile. Record image size, build time for a clean build, and build time after a one-line code change.
2. **Medium: optimise.** Rewrite it as a multi-stage build on a distroless or slim base, with correct layer ordering, a non-root user, `.dockerignore` and exec-form entrypoint. Record the same three numbers and the vulnerability count from Trivy, before and after.
3. **Medium: local stack.** Write a `compose.yaml` that runs the service, PostgreSQL and Redis with health checks. One command should bring up a working environment from a clean clone.
4. **Hard: find the secret.** Build an image that copies a `.env` file in one layer and deletes it in the next. Recover the secret from the image with `docker save` and `tar`. Then fix the build with a secret mount and prove the secret is gone.
