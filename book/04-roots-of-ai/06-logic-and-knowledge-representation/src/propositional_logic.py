"""Propositional logic from scratch: parsing, truth tables, CNF, resolution, Horn chaining.

Formulas are nested tuples:
    "P"                      a propositional symbol (any identifier)
    ("not", f)
    ("and", f, g)   ("or", f, g)   ("implies", f, g)   ("iff", f, g)

Text syntax for `parse`: ~ (not), & (and), | (or), => (implies), <=> (iff),
parentheses. Precedence from tightest: ~, &, |, =>, <=>. `=>` groups to the
right (P => Q => R means P => (Q => R)); & and | group to the left.

Clauses (for CNF and resolution) are frozensets of literals; a literal is a
string "P" or "~P".
"""
from __future__ import annotations

import itertools
import re
from collections import deque

Formula = str | tuple

# ---------------------------------------------------------------------------
# Parsing and printing
# ---------------------------------------------------------------------------

TOKEN = re.compile(r"\s*(<=>|=>|[~&|()]|[A-Za-z_][A-Za-z0-9_]*)")
BINARY = [("iff", "<=>"), ("implies", "=>"), ("or", "|"), ("and", "&")]   # loosest first


def tokenize(text: str) -> list[str]:
    tokens, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"cannot parse at: {text[pos:]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


def parse(text: str) -> Formula:
    """Parse a formula such as "(P & Q) => ~R"."""
    tokens = tokenize(text)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take(expected=None):
        nonlocal pos
        tok = peek()
        if tok is None or (expected is not None and tok != expected):
            raise ValueError(f"expected {expected or 'more input'}, got {tok!r}")
        pos += 1
        return tok

    def level(i):
        if i == len(BINARY):
            return unary()
        op, sym = BINARY[i]
        left = level(i + 1)
        if op in ("iff", "implies"):            # right-associative
            if peek() == sym:
                take()
                return (op, left, level(i))
            return left
        while peek() == sym:                    # left-associative
            take()
            left = (op, left, level(i + 1))
        return left

    def unary():
        tok = peek()
        if tok == "~":
            take()
            return ("not", unary())
        if tok == "(":
            take()
            f = level(0)
            take(")")
            return f
        if tok is None or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok):
            raise ValueError(f"expected a symbol, got {tok!r}")
        return take()

    f = level(0)
    if pos != len(tokens):
        raise ValueError(f"unexpected {tokens[pos]!r}")
    return f


SYMBOL_OF = {"and": "&", "or": "|", "implies": "=>", "iff": "<=>"}
PRECEDENCE = {"iff": 1, "implies": 2, "or": 3, "and": 4, "not": 5}


def to_str(f: Formula, parent: int = 0) -> str:
    """Print with the fewest parentheses that `parse` reads back the same way."""
    if isinstance(f, str):
        return f
    op = f[0]
    if op == "not":
        return "~" + to_str(f[1], PRECEDENCE["not"])
    p = PRECEDENCE[op]
    right_assoc = op in ("implies", "iff")
    left = to_str(f[1], p + 1 if right_assoc else p)
    right = to_str(f[2], p if right_assoc else p + 1)
    s = f"{left} {SYMBOL_OF[op]} {right}"
    return f"({s})" if p < parent else s


def conjoin(formulas: list) -> Formula:
    """f1 & f2 & ... as one formula (a knowledge base)."""
    out = formulas[0]
    for g in formulas[1:]:
        out = ("and", out, g)
    return out


# ---------------------------------------------------------------------------
# Semantics: models and truth tables
# ---------------------------------------------------------------------------

def symbols(f: Formula) -> set[str]:
    if isinstance(f, str):
        return {f}
    return set().union(*(symbols(g) for g in f[1:]))


def evaluate(f: Formula, model: dict) -> bool:
    """Truth value of f in a model {symbol: bool}."""
    if isinstance(f, str):
        return model[f]
    op = f[0]
    if op == "not":
        return not evaluate(f[1], model)
    a, b = evaluate(f[1], model), evaluate(f[2], model)
    if op == "and":
        return a and b
    if op == "or":
        return a or b
    if op == "implies":
        return (not a) or b
    if op == "iff":
        return a == b
    raise ValueError(f"unknown operator {op!r}")


def all_models(syms):
    syms = sorted(syms)
    for values in itertools.product([True, False], repeat=len(syms)):
        yield dict(zip(syms, values))


def models_of(f: Formula) -> list[dict]:
    return [m for m in all_models(symbols(f)) if evaluate(f, m)]


def tt_entails(kb: Formula, alpha: Formula) -> bool:
    """KB |= alpha: alpha is true in every model of KB (truth-table enumeration)."""
    syms = symbols(kb) | symbols(alpha)
    return all(evaluate(alpha, m) for m in all_models(syms) if evaluate(kb, m))


def is_satisfiable(f: Formula) -> bool:
    return any(evaluate(f, m) for m in all_models(symbols(f)))


def is_valid(f: Formula) -> bool:
    return all(evaluate(f, m) for m in all_models(symbols(f)))


# ---------------------------------------------------------------------------
# Conjunctive normal form
# ---------------------------------------------------------------------------

def eliminate_implications(f: Formula) -> Formula:
    if isinstance(f, str):
        return f
    op, args = f[0], [eliminate_implications(g) for g in f[1:]]
    if op == "implies":
        return ("or", ("not", args[0]), args[1])
    if op == "iff":
        a, b = args
        return ("and", ("or", ("not", a), b), ("or", ("not", b), a))
    return (op, *args)


def push_negations(f: Formula) -> Formula:
    """Negation normal form: ~ only in front of symbols (De Morgan, double negation)."""
    if isinstance(f, str):
        return f
    op = f[0]
    if op == "not":
        g = f[1]
        if isinstance(g, str):
            return f
        if g[0] == "not":
            return push_negations(g[1])
        if g[0] == "and":
            return ("or", push_negations(("not", g[1])), push_negations(("not", g[2])))
        if g[0] == "or":
            return ("and", push_negations(("not", g[1])), push_negations(("not", g[2])))
        raise ValueError("eliminate implications first")
    return (op, push_negations(f[1]), push_negations(f[2]))


def distribute(f: Formula) -> list[frozenset]:
    """Clauses of an NNF formula, by distributing | over &."""
    if isinstance(f, str):
        return [frozenset([f])]
    op = f[0]
    if op == "not":
        return [frozenset(["~" + f[1]])]
    left, right = distribute(f[1]), distribute(f[2])
    if op == "and":
        return left + right
    return [a | b for a in left for b in right]      # (A1 & A2) | (B1 & B2) -> four clauses


def negate_literal(lit: str) -> str:
    return lit[1:] if lit.startswith("~") else "~" + lit


def is_tautology(clause: frozenset) -> bool:
    return any(negate_literal(lit) in clause for lit in clause)


def to_cnf(f: Formula) -> list[frozenset]:
    """Clauses equivalent to f, tautologies and duplicates removed, in a stable order."""
    clauses = distribute(push_negations(eliminate_implications(f)))
    out, seen = [], set()
    for c in clauses:
        if not is_tautology(c) and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def clause_str(c: frozenset) -> str:
    if not c:
        return "{}"
    return " | ".join(sorted(c, key=lambda lit: (lit.lstrip("~"), lit.startswith("~"))))


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def resolve(ci: frozenset, cj: frozenset) -> list[frozenset]:
    """All non-tautological resolvents of two clauses."""
    out = []
    for lit in ci:
        if negate_literal(lit) in cj:
            r = (ci - {lit}) | (cj - {negate_literal(lit)})
            if not is_tautology(r):
                out.append(frozenset(r))
    return out


def pl_resolution(kb: Formula, alpha: Formula, trace: list | None = None) -> bool:
    """KB |= alpha, proved by refutation: derive the empty clause from KB & ~alpha.

    If `trace` is a list, each new clause is appended as (clause, parent1, parent2).
    """
    clauses = set(to_cnf(("and", kb, ("not", alpha))))
    if frozenset() in clauses:
        return True
    while True:
        new = set()
        ordered = sorted(clauses, key=lambda c: (len(c), sorted(c)))
        for ci, cj in itertools.combinations(ordered, 2):
            for r in resolve(ci, cj):
                if r not in clauses and r not in new:
                    new.add(r)
                    if trace is not None:
                        trace.append((r, ci, cj))
                if not r:
                    return True
        if not new:
            return False          # saturated without the empty clause: not entailed
        clauses |= new


# ---------------------------------------------------------------------------
# Horn clauses: forward and backward chaining
# ---------------------------------------------------------------------------

def parse_rule(text: str) -> tuple[frozenset, str]:
    """'A & B => C' -> (frozenset({'A', 'B'}), 'C'); a fact 'C' -> (frozenset(), 'C')."""
    if "=>" in text:
        body, head = text.split("=>")
        premises = frozenset(p.strip() for p in body.split("&"))
    else:
        premises, head = frozenset(), text
    return premises, head.strip()


def forward_chain(rules: list, facts: set) -> list[str]:
    """Everything the definite clauses entail, in the order derived.

    Each rule keeps a count of premises not yet known; when it reaches zero the
    conclusion is added. Every symbol enters the agenda once, so the run time is
    linear in the size of the knowledge base.
    """
    count = [len(p) for p, _ in rules]
    uses: dict[str, list[int]] = {}
    for i, (premises, _) in enumerate(rules):
        for p in premises:
            uses.setdefault(p, []).append(i)
    agenda = deque(sorted(facts))
    for i, (premises, head) in enumerate(rules):
        if not premises:
            agenda.append(head)
    known, order = set(), []
    while agenda:
        p = agenda.popleft()
        if p in known:
            continue
        known.add(p)
        order.append(p)
        for i in uses.get(p, []):
            count[i] -= 1
            if count[i] == 0:
                agenda.append(rules[i][1])
    return order


def fc_entails(rules: list, facts: set, query: str) -> bool:
    return query in forward_chain(rules, facts)


def backward_chain(rules: list, facts: set, query: str, _stack: frozenset = frozenset()) -> bool:
    """Prove `query` goal-first: it is a fact, or some rule concludes it and all its
    premises can be proved. `_stack` holds the goals being proved, to avoid loops."""
    if query in facts:
        return True
    if query in _stack:
        return False
    stack = _stack | {query}
    return any(head == query and all(backward_chain(rules, facts, p, stack) for p in premises)
               for premises, head in rules)


def proof_from_trace(trace: list) -> list[tuple]:
    """The steps of a resolution trace that the empty clause actually depends on."""
    parents = {r: (a, b) for r, a, b in trace}
    needed, stack = [], [frozenset()]
    seen = set()
    while stack:
        c = stack.pop()
        if c in seen or c not in parents:
            continue          # an input clause, or already listed
        seen.add(c)
        needed.append((c, *parents[c]))
        stack.extend(parents[c])
    order = {r: i for i, (r, _, _) in enumerate(trace)}
    return sorted(needed, key=lambda step: order[step[0]])
