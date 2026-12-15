# Exercises: 7.2 Architecture styles

1. **Easy: rate the styles.** For the orders SaaS, rate layered, modular monolith, microservices and serverless against your five characteristics from 7.1, and pick one.
2. **Medium: go hexagonal.** Take one use case (place order) and refactor it so the domain depends only on an `OrderRepository` and a `PaymentGateway` interface. Write a unit test using in-memory fakes.
3. **Medium: enforce modules.** Split the code into `orders` and `billing` modules and add a boundary rule (import-linter, ArchUnit or dependency-cruiser) that fails CI on cross-module imports outside the public API.
4. **Hard: one flow, two topologies.** Draw the order-to-shipping flow as broker choreography and as mediator orchestration. For each, describe what happens when shipping fails and how support finds a stuck order.
