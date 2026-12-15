# Exercises: 12.2 Infrastructure as code with Terraform and OpenTofu

1. **Easy: first plan.** With OpenTofu (or Terraform) and the Docker or kind provider, define a PostgreSQL container and a network locally. Run plan and apply, change one attribute, and read the plan to see whether it updates in place or replaces.
2. **Medium: modules and environments.** Turn the definition into a module and call it from `envs/dev` and `envs/staging` with different variables and separate state.
3. **Medium: CI for infrastructure.** Add a pipeline that runs `fmt -check`, `validate`, tflint and Checkov on pull requests and posts the plan as a comment.
4. **Hard: drift.** Change a resource by hand, then write a scheduled job that runs `plan -detailed-exitcode` and fails (alerts) when drift exists. Decide how you would handle a legitimate emergency change.
