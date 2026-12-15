# Exercises: 10.1 Cloud fundamentals

1. **Easy: map the names.** Make a table of the equivalents in AWS, Google Cloud and Azure for: VPC, subnet, security group, managed PostgreSQL, managed containers, object storage, secrets manager, audit log.
2. **Medium: design on paper.** Draw the production network for the orders service: VPC, three AZs, public and private subnets, load balancer, app instances, managed PostgreSQL with standby, Redis, NAT, and the security group rules between them.
3. **Medium: least privilege.** Write an IAM policy (in any provider's format) that lets the orders service read and write only `orders-uploads/*` in one bucket and read one secret. Explain each statement.
4. **Hard: deploy for real (optional, free tier).** Deploy the orders container to a managed container platform (Cloud Run, Fargate or Container Apps) with a managed PostgreSQL in a private network, using a role instead of keys. Set a budget alert first. Tear it all down at the end and confirm nothing is left running.
