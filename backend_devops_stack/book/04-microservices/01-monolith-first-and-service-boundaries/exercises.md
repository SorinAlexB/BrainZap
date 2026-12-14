# Exercises: 4.1 Monolith first, and finding service boundaries

1. **Easy: costs and benefits.** For the orders service in your current state, write down which benefits of microservices you would gain by splitting out payments, and which costs you would pay. Decide.
2. **Medium: bounded contexts.** Run a solo event-storming session for an online shop: list domain events ("Order placed", "Payment captured", "Parcel shipped"), group them, and name the bounded contexts. Note which terms mean different things in different contexts.
3. **Medium: enforce module boundaries.** Restructure the orders service into modules (orders, catalogue, payments). Add a test or linter rule that fails when one module imports another's internals or touches its tables.
4. **Hard: strangle a capability.** Put a reverse proxy in front of the service. Extract "catalogue" into a separate service with its own database, route `/products/*` to it, and keep the rest in the monolith. Describe how catalogue data reaches the order flow now.
