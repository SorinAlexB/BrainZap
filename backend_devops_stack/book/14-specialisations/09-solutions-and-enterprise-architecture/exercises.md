# Exercises: 14.9 Solutions and enterprise architecture

1. **Easy: capability map.** Draw a two-level capability map for a company running the orders SaaS, in Mermaid.
2. **Medium: portfolio.** Create a portfolio file for eight applications (real or invented), score them, and assign dispositions with reasons.
3. **Medium: radar.** Build a small technology radar for your team with at least three items in each ring and a rationale for each.
4. **Hard: solution design.** Write a solution architecture for adding EU VAT invoicing: options including buy and build, three-year costs, integration flows, migration plan, risks and an ADR.
5. **Medium: options analysis with sensitivity.** Take the three EU VAT options from the chapter, agree five criteria and weights with a colleague *before* scoring, score them, and compute the weighted result in a small script. Then find the smallest change to one weight that changes the winner, and write two sentences on whether that weight is really uncertain.
6. **Hard: wave plan.** For twelve applications with these facts (invent the rest): A and B share a database; C calls A synchronously on every request; D, E and F are standalone; G is used by nobody in the last 90 days; H is the ERP with a 3 TB database; the rest call H through its API. Assign a 7R disposition to each, form move groups, and schedule three waves with a reason for the order, a data-replication plan for H, and a rollback step for each cutover.
