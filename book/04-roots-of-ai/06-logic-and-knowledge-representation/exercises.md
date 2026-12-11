# Exercises: 4.6 Logic and knowledge representation

Solutions are in [`solutions/logic_solutions.py`](solutions/logic_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: CNF by hand.** Convert `(P & Q) => R` and `P <=> (Q | R)` to conjunctive normal form on paper, then confirm with `to_cnf` from `src/propositional_logic.py`.
2. **Easy: equivalence.** Write `equivalent(f, g)` that decides whether two formulas have the same truth value in every model. Use it to show that `P => Q` is equivalent to its contrapositive `~Q => ~P` but not to its converse `Q => P`.
3. **Medium: DPLL.** Write `dpll(clauses)` that returns a satisfying model (a dict from symbol to bool) or `None`. Use unit propagation (a clause with one unassigned literal forces it), then branch on a symbol. Check it against `is_satisfiable` on random clause sets.
4. **Medium: three islanders.** On the knights-and-knaves island, A says "B and C are the same kind", B says "A is a knave", C says "B is a knave". Write `knights_and_knaves(statements)` that returns every consistent assignment, and use it to decide who is who.
5. **Hard: unification.** Write `unify(x, y)` for first-order terms (variables are strings starting with `?`, compound terms are tuples such as `("Parent", "?x", "bob")`). Return the most general substitution or `None`. Include the occurs check, so that `?x` and `("f", "?x")` fail to unify.
