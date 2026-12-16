# Exercises: 2.2 Design principles: SOLID, coupling and cohesion

1. **Easy: map the dependencies.** Draw the import graph of the orders service's main modules. Mark every arrow from business logic to a framework, ORM or vendor SDK.
2. **Medium: invert one dependency.** Introduce a `PaymentGateway` (or `Notifier`) interface owned by the domain, move the vendor code into an adapter, and write a use-case test with an in-memory fake that runs without a network.
3. **Medium: open/closed.** Replace an `if/elif` chain over providers or file formats with a registry of strategy objects. Add a new case without editing existing code.
4. **Hard: critique.** Find a place in a real codebase where a principle has been overapplied (needless interfaces, premature generalisation). Write a short note arguing for simplifying it, with the change you would make.
