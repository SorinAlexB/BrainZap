# Exercises: 7.4 Domain-driven design

1. **Easy: glossary.** Write a ten-term ubiquitous language glossary for the orders SaaS, and find one term the code names differently. Rename it.
2. **Medium: event storm.** Run a 60-minute event storming session (alone or with a colleague) for quote-to-delivery. Mark hot spots and draw the bounded contexts you find.
3. **Medium: context map.** Draw the context map with relationship patterns, and classify each subdomain as core, supporting or generic.
4. **Hard: aggregate.** Implement the `Order` aggregate with value objects for `Money` and `OrderLine`, invariants enforced in the root, and a domain event saved through an outbox. Write tests for each invariant.
