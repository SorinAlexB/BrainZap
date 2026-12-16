# 2.1 Clean code and refactoring

> Track: **Core** · Time: ~20 min · Prerequisites: [1.5 Git workflows and code review](../../01-foundations/05-git-workflows-and-code-review/README.md)
>
> You will be able to: write code whose names and structure explain it, spot the code smells that slow a team down, refactor in small behaviour-preserving steps under tests, and change legacy code safely.

## Why this matters

Code is read far more often than it is written, and most of a service's cost comes after the first release. A function named `process` that takes six booleans, a 900-line controller, a copy-pasted validation in four places: none of these break production today, but each makes the next change slower and riskier. Refactoring is how teams keep the speed they had in the first month.

## The essentials

### Readable code in five habits

1. **Names say what, not how.** `overdue_invoices` beats `list2`; `calculate_shipping(order)` beats `calc(o, True, False)`. If a name needs a comment, rename it.
2. **Small functions that do one thing** at one level of abstraction. A function that validates, queries, formats and sends email is four functions.
3. **No flag arguments.** `render(page, True)` hides two functions in one; write `render_draft` and `render_published`.
4. **Make illegal states unrepresentable.** An enum `OrderStatus` instead of strings; a `Money` type instead of a float.
5. **Comments explain why, not what.** "Retry twice: the payment provider returns 502 during failover" is worth keeping; "increment i" is not.

### Code smells worth acting on

| Smell | What it looks like | Usual refactoring |
| --- | --- | --- |
| Long function | Scrolls off the screen, has section comments | Extract function |
| Duplicated logic | Same rule in several places, drifting apart | Extract and reuse |
| Large class or module | Many unrelated reasons to change | Split by responsibility |
| Long parameter list | Five or more arguments, often passed together | Introduce a parameter object |
| Feature envy | A method that mostly uses another object's data | Move the method |
| Primitive obsession | Strings and ints for ids, money, emails | Introduce a small type |
| Shotgun surgery | One change touches ten files | Move related code together |

### Refactoring: change structure, never behaviour

```mermaid
flowchart LR
  G[Tests green]:::service --> S[One small refactoring step]:::service
  S --> R{"Run tests"}:::service
  R -->|"green"| C[Commit]:::data
  C --> S
  R -->|"red"| U[Undo the step, take a smaller one]:::risk
  U --> S
  N[No tests?]:::note -.->|"write characterisation tests first"| G
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Refactoring is a loop of tiny steps, each kept green and committed; when a step breaks a test, undo it rather than debug it.*

Keep refactoring commits separate from behaviour changes, so reviewers can check each quickly. Your IDE's automated refactorings (rename, extract, inline, move) are safer than editing by hand. "Make the change easy, then make the easy change" (Kent Beck): refactor first so the feature becomes a small diff.

### Legacy code: get it under test first

Michael Feathers defines legacy code as code without tests. To change it safely:

1. Find a **seam**: a place where you can change behaviour without editing the code there (a parameter, an interface, a function you can wrap).
2. Write **characterisation tests** that pin down what the code does today, right or wrong.
3. Refactor under those tests, then make the change.

For large rewrites prefer the **strangler fig**: route one feature at a time to new code behind the old interface, until the old code has nothing left to do ([7.3](../../07-architecture/03-monolith-first-and-service-boundaries/README.md)).

## In practice

Before and after an extract-function and introduce-type refactoring:

```python
# Before: three jobs in one function, money as float, a flag argument
def checkout(cart, user, express):
    total = 0.0
    for item in cart:
        total += item["price"] * item["qty"]
    if express:
        total += 9.99
    if user["country"] == "DE":
        total *= 1.19
    db.save_order(user["id"], cart, total)
    return total

# After: each rule has a name and can be tested alone
from decimal import Decimal

def subtotal(cart) -> Decimal:
    return sum((Decimal(i["price"]) * i["qty"] for i in cart), Decimal("0"))

def shipping(express: bool) -> Decimal:
    return Decimal("9.99") if express else Decimal("0")

def with_vat(amount: Decimal, country: str) -> Decimal:
    return amount * VAT_RATES.get(country, Decimal("1"))

def checkout(cart, user, express: bool) -> Decimal:
    total = with_vat(subtotal(cart) + shipping(express), user["country"])
    db.save_order(user["id"], cart, total)
    return total
```

The behaviour is the same except one deliberate fix (decimal money instead of floats), which belongs in its own commit with its own test.

## Production checklist

- [ ] New code has names a reviewer understands without asking.
- [ ] Refactoring commits are separate from behaviour changes.
- [ ] Code without tests gets characterisation tests before it is changed.
- [ ] Money, ids and statuses use types, not bare floats and strings.
- [ ] A linter and formatter run in CI so reviews discuss design, not spacing.

## Common mistakes

- **The big-bang rewrite.** Months without shipping, and the old system keeps changing. Strangle it piece by piece.
- **Refactoring without tests.** It is then just editing, and the bugs show up in production.
- **Mixing refactoring and features in one pull request.** Reviewers cannot tell which line changed behaviour.
- **Clean code as dogma.** Splitting a clear 30-line function into ten 3-line ones makes it harder to read. Optimise for the reader.

## Summary

- Names, small functions, no flag arguments, types for domain values, comments that explain why.
- Learn the common smells and the refactoring that fixes each.
- Refactor in tiny green steps and commit each one.
- Legacy code: find a seam, write characterisation tests, then change it.
- Replace big systems gradually with the strangler fig.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Fowler, *Refactoring: Improving the Design of Existing Code*, 2nd edition (Addison-Wesley, 2018). The catalogue of smells and refactorings.
- Michael Feathers, *Working Effectively with Legacy Code* (Prentice Hall, 2004). Seams and characterisation tests.
- John Ousterhout, *A Philosophy of Software Design*, 2nd edition (Yaknyam Press, 2021). Deep modules and complexity.
- Robert C. Martin, *Clean Code* (Prentice Hall, 2008). Useful habits; read it critically.

### Watch

- Sandi Metz, "All the Little Things" (RailsConf 2014), on refactoring a gnarly function step by step.

### Reference

- Martin Fowler, [refactoring.com catalog](https://refactoring.com/catalog/).
- [Refactoring Guru: code smells](https://refactoring.guru/refactoring/smells).
