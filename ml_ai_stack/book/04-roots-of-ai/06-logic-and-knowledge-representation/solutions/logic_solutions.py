"""Reference solutions for the chapter 4.6 exercises.

Exercise 1 (CNF by hand). (P & Q) => R becomes ~(P & Q) | R = ~P | ~Q | R, one
clause {~P, ~Q, R}. P <=> (Q | R) becomes (~P | Q | R) & (~Q | P) & (~R | P): the
two directions of the biconditional, with Q | R => P split into two clauses
because ~(Q | R) | P = (~Q & ~R) | P distributes to (~Q | P) & (~R | P).

Exercise 2 (contrapositive and converse). P => Q is equivalent to ~Q => ~P (both
say "not (P and not Q)"), but not to its converse Q => P: take P false, Q true.
"""
from __future__ import annotations

import itertools

from propositional_logic import (all_models, evaluate, negate_literal, parse,
                                 symbols)


def equivalent(f, g) -> bool:
    """True if f and g have the same truth value in every model."""
    syms = symbols(f) | symbols(g)
    return all(evaluate(f, m) == evaluate(g, m) for m in all_models(syms))


def dpll(clauses: list[frozenset], model: dict | None = None) -> dict | None:
    """Davis-Putnam-Logemann-Loveland: a satisfying model {symbol: bool} or None.

    Unit propagation: a clause with one literal left forces that literal.
    Then branch on a symbol: try it true, then false.
    """
    model = dict(model or {})
    clauses = list(clauses)
    while True:
        simplified = []
        for c in clauses:
            if any(model.get(l.lstrip("~")) == (not l.startswith("~")) for l in c
                   if l.lstrip("~") in model):
                continue                                    # clause already satisfied
            rest = frozenset(l for l in c if l.lstrip("~") not in model)
            if not rest:
                return None                                 # every literal is false
            simplified.append(rest)
        clauses = simplified
        units = [next(iter(c)) for c in clauses if len(c) == 1]
        if not units:
            break
        lit = units[0]
        model[lit.lstrip("~")] = not lit.startswith("~")
    if not clauses:
        return model
    sym = min(l.lstrip("~") for l in clauses[0])
    for value in (True, False):
        result = dpll(clauses, {**model, sym: value})
        if result is not None:
            return result
    return None


def knights_and_knaves(statements: dict[str, str]) -> list[dict]:
    """All assignments (True = knight) consistent with the statements.

    `statements` maps each speaker to the text of a formula over the inhabitants;
    a speaker is a knight exactly when the statement is true.
    """
    formulas = {who: parse(f"{who} <=> ({text})") for who, text in statements.items()}
    syms = set(formulas)
    for f in formulas.values():
        syms |= symbols(f)
    return [m for m in all_models(syms) if all(evaluate(f, m) for f in formulas.values())]


def is_variable(t) -> bool:
    return isinstance(t, str) and t.startswith("?")


def unify(x, y, subst: dict | None = None) -> dict | None:
    """Most general unifier of two terms, or None.

    A variable is a string starting with "?"; a constant is any other string; a
    compound term is a tuple (functor, arg1, arg2, ...).
    """
    subst = {} if subst is None else subst
    x, y = _walk(x, subst), _walk(y, subst)
    if x == y:
        return subst
    if is_variable(x):
        return _bind(x, y, subst)
    if is_variable(y):
        return _bind(y, x, subst)
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y) and x[0] == y[0]:
        for a, b in zip(x[1:], y[1:]):
            subst = unify(a, b, subst)
            if subst is None:
                return None
        return subst
    return None


def _walk(t, subst):
    while is_variable(t) and t in subst:
        t = subst[t]
    return t


def _occurs(var, t, subst) -> bool:
    t = _walk(t, subst)
    if t == var:
        return True
    return isinstance(t, tuple) and any(_occurs(var, a, subst) for a in t[1:])


def _bind(var, t, subst):
    if _occurs(var, t, subst):
        return None                                         # ?x = f(?x) has no finite solution
    return {**subst, var: t}
