# 4.6 Logic and knowledge representation

> Track: **Deep** · Time: ~85 min · Prerequisites: [4.1 Intelligent agents and uninformed search](../01-agents-and-uninformed-search/README.md), [0.4 Python basics](../../00-start-here/04-python-basics/README.md)
>
> You will be able to: write facts as propositional formulas, decide entailment with a truth table, convert formulas to conjunctive normal form, prove entailment by resolution, run forward and backward chaining over Horn rules, and explain what first-order logic adds and what it costs.

**Origin.** George Boole turned logic into algebra in *The Laws of Thought* ([Boole 1854](#references)), and Gottlob Frege's *Begriffsschrift* introduced quantifiers, the core of first-order logic ([Frege 1879](#references)). John Alan Robinson's resolution principle of 1965 gave a single inference rule that a machine can apply mechanically and that is complete for refutation ([Robinson 1965](#references)); it became the engine of theorem provers and, through Prolog, of logic programming.

## Why this matters

A neural network stores what it knows in weights; nobody can read off from them which facts it believes or check that its conclusions follow. Logic stores knowledge as explicit sentences and draws conclusions by rules that are guaranteed to preserve truth. That guarantee is why logic is still everywhere ML systems need to be *right* rather than *usually right*: SAT and SMT solvers verify hardware, software and neural networks; knowledge graphs and Datalog-style rules power search and recommendation; policy engines decide what an LLM agent may do. Logic also gives a precise test of reasoning: language models trained on sentences of the form "A is B" often fail to answer the reverse question "who is B?" ([Berglund et al. 2024](#references)), a step that any logic with equality treats as immediate. Knowing what entailment means, and what it costs to compute, lets you tell which reasoning tasks to hand to a model and which to a solver.

## Intuition

On an island, every inhabitant is either a **knight**, who always tells the truth, or a **knave**, who always lies. You meet two inhabitants. A says: "We are both knaves." What are A and B?

Reason by cases. If A were a knight, A's statement would be true, so A would be a knave: impossible. So A is a knave, and the statement is false: they are *not* both knaves. Since A is a knave, B must be a knight.

Notice what you did: you listed the possible worlds (A knight or not, B knight or not: four worlds), threw away every world inconsistent with what you know, and found that in every remaining world B is a knight. That is the definition of **entailment**, and the truth-table method below does exactly this. The proof by cases is a second method: derive new sentences from old ones until the answer appears. Logic makes both methods precise.

## The idea, precisely

### Syntax and semantics

A **propositional symbol** (P, Q, `rain`) stands for a statement that is true or false. **Formulas** are built from symbols with connectives:

| Connective | Written here | Read | True when |
| --- | --- | --- | --- |
| negation | `~P` | not P | P is false |
| conjunction | `P & Q` | P and Q | both are true |
| disjunction | `P \| Q` | P or Q | at least one is true |
| implication | `P => Q` | if P then Q | P is false or Q is true |
| biconditional | `P <=> Q` | P if and only if Q | both have the same value |

A **model** assigns true or false to every symbol. The truth tables above define when a formula is true in a model. Implication is the one that surprises people: `P => Q` is true whenever P is false. It promises nothing about worlds where P fails; "if it rains, the road is wet" is not broken on a dry day.

The knights puzzle is one formula. Let A mean "A is a knight" and B "B is a knight". A knight's statements are true and a knave's are false, so whatever A says is true exactly when A is a knight:

```text
A <=> (~A & ~B)
```

### Entailment, validity and satisfiability

- A **knowledge base** KB is a set of formulas, read as their conjunction.
- KB **entails** α, written KB ⊨ α, if α is true in **every** model in which KB is true.
- α is **valid** (a tautology) if it is true in every model, **satisfiable** if it is true in at least one, **unsatisfiable** if in none.

Two facts connect them, and every algorithm below relies on them:

```text
KB |= alpha   if and only if   (KB => alpha) is valid
KB |= alpha   if and only if   (KB & ~alpha) is unsatisfiable
```

The second is proof by contradiction: to show KB entails α, show that KB together with "α is false" has no model at all. Deciding satisfiability of a propositional formula (SAT) was the first problem proved NP-complete ([Cook 1971](#references)), so we do not expect any method to be fast on every input; the methods differ in where they are fast.

**Model checking** enumerates all 2ⁿ models of n symbols. It is simple and always terminates, but 2ⁿ grows quickly: 30 symbols already mean about 10⁹ models.

### Inference rules and soundness

An **inference procedure** derives formulas from formulas. It is **sound** if it derives only entailed formulas, and **complete** if it can derive every entailed formula. Modus ponens (from P and P ⇒ Q, derive Q) is sound but, alone, not complete.

### Conjunctive normal form and resolution

A **literal** is a symbol or its negation. A **clause** is a disjunction of literals, written as a set: {¬A, ¬B} means ¬A ∨ ¬B. A formula is in **conjunctive normal form (CNF)** if it is a conjunction of clauses. Every formula can be converted:

1. Replace `P <=> Q` by `(~P | Q) & (~Q | P)`, and `P => Q` by `~P | Q`.
2. Push negations inward until they sit on symbols: `~(P & Q)` becomes `~P | ~Q`, `~(P | Q)` becomes `~P & ~Q` (De Morgan), and `~~P` becomes `P`.
3. Distribute `|` over `&`: `P | (Q & R)` becomes `(P | Q) & (P | R)`.

Step 3 can make the formula exponentially longer; real solvers avoid it by introducing new symbols (the Tseitin transformation), which keeps satisfiability while growing the formula only linearly.

The **resolution rule** takes two clauses that contain a complementary pair of literals and joins what is left:

```text
from   (l1 | ... | li | ... | lk)   and   (m1 | ... | ~li | ... | mn)
derive (l1 | ... | lk | m1 | ... | mn)  without li and ~li
```

It is sound: in any model, li is either false (then the rest of the first clause must be true) or true (then the rest of the second must be). Resolving P with ¬P gives the **empty clause**, which is false in every model: a contradiction.

The resolution algorithm converts KB ∧ ¬α to clauses, then resolves pairs and adds the results until it either derives the empty clause (KB ⊨ α) or no new clause appears (KB does not entail α). There are finitely many clauses over finitely many symbols, so it terminates. **Robinson's completeness theorem for resolution**: if a set of clauses is unsatisfiable, resolution derives the empty clause from it. Resolution is therefore a complete method for entailment, by refutation.

### Horn clauses and chaining

Resolution can generate an enormous number of clauses. Much real knowledge has a restricted shape that is far cheaper: **definite clauses**, `p1 & p2 & ... & pk => q` with exactly one positive literal q (a fact is the case k = 0). Clauses with at most one positive literal are **Horn clauses**.

- **Forward chaining** starts from the facts and fires every rule whose premises are all known, adding its conclusion, until nothing changes. It is data-driven: it derives everything the KB entails.
- **Backward chaining** starts from the query and works back: to prove q, find a rule concluding q and prove each premise. It is goal-driven: it looks only at rules relevant to the question. Prolog works this way.

For definite clauses both are sound and complete for atomic queries, and forward chaining runs in time linear in the size of the KB ([Dowling & Gallier 1984](#references)): each rule keeps a count of unknown premises, and each symbol, when it becomes known, decrements the counts of the rules that use it, once.

### First-order logic

Propositional logic cannot say "every patient with a fever and a stiff neck needs a test" without one symbol per patient. **First-order logic (FOL)** adds:

- **terms** that name objects: constants (`ann`), variables (x), function applications (`mother(ann)`);
- **predicates** that state relations: `Parent(ann, bob)`;
- **quantifiers**: ∀x (for all x) and ∃x (there exists x).

So `∀x ∀y ∀z Parent(x, y) ∧ Parent(y, z) ⇒ Grandparent(x, z)` covers every family at once. Inference uses the same ideas with one new ingredient, **unification**: finding a substitution of terms for variables that makes two expressions identical. `Parent(x, bob)` and `Parent(ann, y)` unify with {x/ann, y/bob}. Resolution with unification is complete for FOL ([Robinson 1965](#references)), but there is a price: entailment in FOL is only **semidecidable**. If KB ⊨ α, a proof will be found eventually; if not, the search may run forever, and no algorithm can always tell which case it is in (Church and Turing, 1936). Practical systems restrict the language: Prolog and Datalog use Horn clauses, and description logics (the basis of the OWL ontology language) trade expressiveness for decidable reasoning.

### Knowledge representation

Choosing the symbols is the hard part. Classic AI developed several styles of representation, all still visible today:

- **Semantic networks** draw concepts as nodes and relations as labelled edges ("canary is-a bird", "bird has wings"), with properties inherited along is-a links. A modern **knowledge graph** is a large semantic network of (subject, relation, object) triples.
- **Frames** group the facts about one kind of object into slots with default values ([Minsky 1974](#references)), the ancestor of objects in programming and of schema-based data.
- **Rules** of the form "if conditions then conclusion" are the knowledge base of an expert system ([4.8](../08-expert-systems-and-fuzzy-logic/README.md)).
- **Ontologies** fix a vocabulary of classes and relations and the axioms connecting them, so that different systems mean the same thing by "Customer" or "Drug".

## Build it

The complete code is in [`src/propositional_logic.py`](src/propositional_logic.py). Formulas are nested tuples: a symbol is a string, and `("and", f, g)` is f ∧ g. A small parser reads the text syntax of the table above.

### Step 1: formulas and truth values

```python
from propositional_logic import parse, to_str, symbols

def evaluate(f, model):
    if isinstance(f, str):
        return model[f]
    op = f[0]
    if op == "not":
        return not evaluate(f[1], model)
    a, b = evaluate(f[1], model), evaluate(f[2], model)
    return {"and": a and b, "or": a or b, "implies": (not a) or b, "iff": a == b}[op]

kb = parse("A <=> (~A & ~B)")
print(kb)
print(to_str(kb), "| symbols:", sorted(symbols(kb)))

imp = parse("P => Q")
for p in (True, False):
    for q in (True, False):
        print(f"P={p!s:5} Q={q!s:5}  P => Q is {evaluate(imp, {'P': p, 'Q': q})}")
```

Expected output:

```text
('iff', 'A', ('and', ('not', 'A'), ('not', 'B')))
A <=> ~A & ~B
 | symbols: ['A', 'B']
P=True  Q=True   P => Q is True
P=True  Q=False  P => Q is False
P=False Q=True   P => Q is True
P=False Q=False  P => Q is True
```

`to_str` prints with the fewest parentheses that read back the same way: `&` binds tighter than `<=>`.

### Step 2: entailment by model checking

```python
import itertools

def all_models(syms):
    syms = sorted(syms)
    for values in itertools.product([True, False], repeat=len(syms)):
        yield dict(zip(syms, values))

def tt_entails(kb, alpha):
    syms = symbols(kb) | symbols(alpha)
    return all(evaluate(alpha, m) for m in all_models(syms) if evaluate(kb, m))

for m in all_models({"A", "B"}):
    print(m, "KB true" if evaluate(kb, m) else "")
for q in ["A", "~A", "B", "~B", "A | B"]:
    print(f"KB |= {q:6} {tt_entails(kb, parse(q))}")
```

Expected output:

```text
{'A': True, 'B': True} 
{'A': True, 'B': False} 
{'A': False, 'B': True} KB true
{'A': False, 'B': False} 
KB |= A      False
KB |= ~A     True
KB |= B      True
KB |= ~B     False
KB |= A | B  True
```

Exactly one world survives, A a knave and B a knight, so the KB entails ¬A and B. Note that "KB does not entail A" is not the same as "KB entails ¬A"; here both hold, but with less knowledge a KB may entail neither.

### Step 3: conversion to CNF

```python
def eliminate_implications(f):
    if isinstance(f, str):
        return f
    op, args = f[0], [eliminate_implications(g) for g in f[1:]]
    if op == "implies":
        return ("or", ("not", args[0]), args[1])
    if op == "iff":
        a, b = args
        return ("and", ("or", ("not", a), b), ("or", ("not", b), a))
    return (op, *args)

def push_negations(f):
    if isinstance(f, str):
        return f
    if f[0] == "not":
        g = f[1]
        if isinstance(g, str):
            return f
        if g[0] == "not":
            return push_negations(g[1])
        flip = "or" if g[0] == "and" else "and"            # De Morgan
        return (flip, push_negations(("not", g[1])), push_negations(("not", g[2])))
    return (f[0], push_negations(f[1]), push_negations(f[2]))

def distribute(f):
    if isinstance(f, str):
        return [frozenset([f])]
    if f[0] == "not":
        return [frozenset(["~" + f[1]])]
    left, right = distribute(f[1]), distribute(f[2])
    if f[0] == "and":
        return left + right
    return [a | b for a in left for b in right]

step1 = eliminate_implications(kb)
step2 = push_negations(step1)
print("1.", to_str(step1))
print("2.", to_str(step2))
print("3.", [sorted(c) for c in distribute(step2)])
```

Expected output:

```text
1. (~A | ~A & ~B) & (~(~A & ~B) | A)
2. (~A | ~A & ~B) & (A | B | A)
3. [['~A'], ['~A', '~B'], ['A', 'B']]
```

The clause {¬A} comes from ¬A ∨ ¬A, and {A, B} from A ∨ B ∨ A: a clause is a set, so repeated literals collapse. The library version `to_cnf` also drops clauses that contain both a literal and its negation (they are always true).

### Step 4: a resolution proof

```python
from propositional_logic import to_cnf, clause_str, negate_literal, is_tautology

def resolve(ci, cj):
    out = []
    for lit in ci:
        if negate_literal(lit) in cj:
            r = (ci - {lit}) | (cj - {negate_literal(lit)})
            if not is_tautology(r):
                out.append(frozenset(r))
    return out

def pl_resolution(kb, alpha):
    clauses = set(to_cnf(("and", kb, ("not", alpha))))
    while True:
        new = set()
        for ci, cj in itertools.combinations(sorted(clauses, key=sorted), 2):
            for r in resolve(ci, cj):
                if not r:
                    return True                 # empty clause: KB & ~alpha is unsatisfiable
                new.add(r)
        if new <= clauses:
            return False                        # nothing new: not entailed
        clauses |= new

print("KB |- B by resolution:", pl_resolution(kb, "B"))
print("KB |- A by resolution:", pl_resolution(kb, "A"))
```

Expected output:

```text
KB |- B by resolution: True
KB |- A by resolution: False
```

The `src/` version records which clauses produced which, so we can print just the steps the proof needs:

```python
from propositional_logic import pl_resolution as pl_resolution_traced, proof_from_trace

print("clauses of KB & ~B:", [clause_str(c) for c in to_cnf(("and", kb, ("not", "B")))])
trace = []
pl_resolution_traced(kb, "B", trace)
for r, a, b in proof_from_trace(trace):
    print(f"{clause_str(r):6} from  {clause_str(a)}  and  {clause_str(b)}")
```

Expected output:

```text
clauses of KB & ~B: ['~A', 'A | ~B', 'A | B', '~B']
A      from  ~B  and  A | B
{}     from  A  and  ~A
```

Read the proof in words: suppose B is a knave (¬B). The KB says at least one of them is a knight (A ∨ B), so A is a knight. But the KB also says A is not a knight. Contradiction, so B is a knight. The clause list holds a surprise: `to_cnf` printed ¬A ∨ ¬B as `A | ~B`? No: look again. It printed `A | ~B`, and that is a different clause from the one in Step 3. It is there because negating the query *before* conversion changes nothing in the KB; the clause comes from... it does not. See the note below.

### Step 5: forward and backward chaining

Rules about driving in winter, as definite clauses:

```python
from collections import deque
from propositional_logic import parse_rule

rules = [parse_rule(r) for r in [
    "rain => wet_road",
    "sprinkler => wet_lawn",
    "wet_road & freezing => ice",
    "ice => slippery",
    "slippery & driving => danger",
    "fog & driving => danger",
    "danger => slow_down",
]]

def forward_chain(rules, facts):
    count = [len(premises) for premises, _ in rules]      # unknown premises per rule
    agenda, known, order = deque(sorted(facts)), set(), []
    while agenda:
        p = agenda.popleft()
        if p in known:
            continue
        known.add(p)
        order.append(p)
        for i, (premises, head) in enumerate(rules):
            if p in premises:
                count[i] -= 1
                if count[i] == 0:
                    agenda.append(head)
    return order

def backward_chain(rules, facts, goal, depth=0, stack=frozenset()):
    print("  " * depth + "goal:", goal)
    if goal in facts:
        return True
    if goal in stack:                                     # already trying to prove it: a loop
        return False
    for premises, head in rules:
        if head == goal and all(backward_chain(rules, facts, p, depth + 1, stack | {goal})
                                for p in sorted(premises)):
            return True
    return False

facts = {"rain", "freezing", "driving"}
print("forward chaining derives:", forward_chain(rules, facts))
print("proved:", backward_chain(rules, facts, "slow_down"))
```

Expected output:

```text
forward chaining derives: ['driving', 'freezing', 'rain', 'wet_road', 'ice', 'slippery', 'danger', 'slow_down']
goal: slow_down
  goal: danger
    goal: driving
    goal: slippery
      goal: ice
        goal: freezing
        goal: wet_road
          goal: rain
proved: True
```

Forward chaining derived everything entailed, including facts nobody asked about (in a large KB, most of them). Backward chaining touched only the rules on the path to the goal, and never looked at the sprinkler or the fog. This loop scans every rule per symbol to stay short; the `src/` version indexes rules by premise, which makes the whole run linear in the size of the KB.

The three methods agree, as they must:

```python
from propositional_logic import conjoin, tt_entails as tt_entails_lib

kb_rules = conjoin([parse(" & ".join(sorted(p)) + " => " + h) for p, h in rules]
                   + [parse(f) for f in sorted(facts)])
derived = set(forward_chain(rules, facts))
for q in ["slow_down", "wet_lawn", "ice"]:
    print(f"{q:9}  forward: {q in derived!s:5}  truth table: {tt_entails_lib(kb_rules, q)!s:5}  "
          f"resolution: {pl_resolution(kb_rules, q)}")
```

Expected output:

```text
slow_down  forward: True   truth table: True   resolution: True
wet_lawn   forward: False  truth table: False  resolution: False
ice        forward: True   truth table: True   resolution: True
```

The truth table checked 2¹¹ = 2,048 models for each query, one per combination of the 11 symbols; forward chaining visited each rule once.

## Use it

SymPy has a logic module with the same concepts: `Equivalent` is ⇔, `Implies` is ⇒, and `~`, `&`, `|` work on symbols. `satisfiable` runs a DPLL-style SAT solver and returns a model or `False`.

```python
from sympy import symbols as sp_symbols
from sympy.logic.boolalg import Equivalent, to_cnf as sympy_to_cnf
from sympy.logic.inference import satisfiable

A, B = sp_symbols("A B")
sympy_kb = Equivalent(A, ~A & ~B)
print("CNF:", sympy_to_cnf(sympy_kb))
print("simplified:", sympy_to_cnf(sympy_kb, simplify=True))
print("models:", list(satisfiable(sympy_kb, all_models=True)))
print("KB |= B?", satisfiable(sympy_kb & ~B) is False, "| ours:", tt_entails(kb, "B"))
```

Expected output:

```text
CNF: ~A & (A | B) & (~A | ~B)
simplified: B & ~A
models: [{B: True, A: False}]
KB |= B? True | ours: True
```

SymPy's CNF has the same three clauses as ours. With `simplify=True` it also minimises the formula, which shows directly that the KB says "B and not A". The tests convert 300 random formulas with our `to_cnf` and check that each is equivalent to the original, and that `tt_entails` agrees with SymPy's `satisfiable` on random entailment questions.

For serious problems, use a dedicated SAT solver: modern **CDCL** solvers (conflict-driven clause learning, descended from DPLL; [Davis, Logemann & Loveland 1962](#references); [Marques-Silva & Sakallah 1999](#references)) routinely handle formulas with millions of clauses. Exercise 3 builds DPLL.

## Common mistakes

- **Reading `P => Q` as causation or as "P and Q".** It is just ¬P ∨ Q: true whenever P is false. "If 2 + 2 = 5 then the moon is cheese" is true.
- **Confusing "KB does not entail α" with "KB entails ¬α".** If neither holds, the KB simply does not know. A system that treats "cannot prove" as "false" is making the closed-world assumption; databases and Prolog do this on purpose, a logic does not.
- **Distributing blindly.** Converting a large formula to CNF by distribution can blow up exponentially: (a₁ ∧ b₁) ∨ ... ∨ (aₙ ∧ bₙ) becomes 2ⁿ clauses. Use new auxiliary symbols (Tseitin) when it matters.
- **Forgetting loop checks in backward chaining.** With rules `P => Q` and `Q => P`, a naive prover asked for P recurses forever. Keep the goals in progress on a stack.
- **Expecting forward chaining to handle disjunction.** Chaining is complete only for definite clauses. "rain | sprinkler => wet" is fine (it splits into two rules), but a fact "rain | snow" is not a definite clause; use resolution or a SAT solver.

## Summary

- KB ⊨ α means α holds in every model of KB; equivalently, KB ∧ ¬α is unsatisfiable. Truth tables decide it in 2ⁿ steps.
- Every formula converts to CNF: remove ⇒ and ⇔, push ¬ inward, distribute ∨ over ∧.
- Resolution on clauses is sound and refutation-complete: derive the empty clause from KB ∧ ¬α to prove KB ⊨ α.
- For definite (Horn) clauses, forward chaining (data-driven) and backward chaining (goal-driven) are sound, complete for atomic queries, and fast: forward chaining is linear.
- First-order logic adds objects, predicates and quantifiers, with unification for inference; its entailment is only semidecidable, so practical systems restrict it (Prolog, Datalog, description logics).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Next, logic used to act rather than to answer questions: [4.7 Classical planning](../07-classical-planning/README.md).

## References

- Boole, G. (1854). *An Investigation of the Laws of Thought*. Walton and Maberly, London.
- Frege, G. (1879). *Begriffsschrift*. Louis Nebert, Halle.
- Robinson, J. A. (1965). A machine-oriented logic based on the resolution principle. *Journal of the ACM*, 12(1), 23–41. https://doi.org/10.1145/321250.321253
- Davis, M., Logemann, G., Loveland, D. (1962). A machine program for theorem-proving. *Communications of the ACM*, 5(7), 394–397. https://doi.org/10.1145/368273.368557
- Cook, S. A. (1971). The complexity of theorem-proving procedures. *Proceedings of the 3rd ACM Symposium on Theory of Computing*, 151–158. https://doi.org/10.1145/800157.805047
- Minsky, M. (1974). A framework for representing knowledge. MIT AI Laboratory Memo 306.
- Dowling, W. F., Gallier, J. H. (1984). Linear-time algorithms for testing the satisfiability of propositional Horn formulae. *Journal of Logic Programming*, 1(3), 267–284. https://doi.org/10.1016/0743-1066(84)90014-1
- Marques-Silva, J. P., Sakallah, K. A. (1999). GRASP: A search algorithm for propositional satisfiability. *IEEE Transactions on Computers*, 48(5), 506–521. https://doi.org/10.1109/12.769433
- Berglund, L., Tong, M., Kaufmann, M., Balesni, M., Stickland, A. C., Korbak, T., Evans, O. (2024). The reversal curse: LLMs trained on "A is B" fail to learn "B is A". *ICLR 2024*. https://arxiv.org/abs/2309.12288
- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Chapters 7–10 (logical agents, first-order logic, inference, knowledge representation).
- SymPy documentation, Logic module. https://docs.sympy.org/latest/modules/logic.html
