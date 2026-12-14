import random

import pytest
from sympy import symbols as sp_symbols
from sympy.logic.boolalg import And, Equivalent, Implies, Not, Or
from sympy.logic.inference import satisfiable

from logic_solutions import dpll, equivalent, knights_and_knaves, unify
from propositional_logic import (all_models, backward_chain, conjoin, evaluate,
                                 forward_chain, is_satisfiable, is_valid,
                                 parse, parse_rule, pl_resolution,
                                 proof_from_trace, symbols, to_cnf, to_str,
                                 tt_entails)

NAMES = ["A", "B", "C", "D"]


def random_formula(rng, depth=3):
    if depth == 0 or rng.random() < 0.2:
        return rng.choice(NAMES)
    op = rng.choice(["not", "and", "or", "implies", "iff"])
    if op == "not":
        return ("not", random_formula(rng, depth - 1))
    return (op, random_formula(rng, depth - 1), random_formula(rng, depth - 1))


def clauses_to_formula(clauses):
    def lit(l):
        return ("not", l[1:]) if l.startswith("~") else l
    out = []
    for c in clauses:
        f = None
        for l in sorted(c):
            f = lit(l) if f is None else ("or", f, lit(l))
        out.append(f)
    return conjoin(out)


def to_sympy(f):
    if isinstance(f, str):
        return sp_symbols(f)
    op = f[0]
    args = [to_sympy(g) for g in f[1:]]
    return {"not": Not, "and": And, "or": Or, "implies": Implies, "iff": Equivalent}[op](*args)


def test_truth_table_of_implication():
    f = parse("P => Q")
    assert [evaluate(f, m) for m in all_models({"P", "Q"})] == [True, False, True, True]


def test_parse_precedence_and_roundtrip():
    assert parse("A | B & C") == ("or", "A", ("and", "B", "C"))
    assert parse("A => B => C") == ("implies", "A", ("implies", "B", "C"))
    rng = random.Random(1)
    for _ in range(200):
        f = random_formula(rng)
        assert parse(to_str(f)) == f


def test_parse_errors():
    for bad in ["A &", "(A", "A B", "=> A", "A $ B"]:
        with pytest.raises(ValueError):
            parse(bad)


def test_knights_puzzle():
    kb = parse("A <=> (~A & ~B)")
    assert tt_entails(kb, "B") and tt_entails(kb, parse("~A"))
    assert not tt_entails(kb, "A")


def test_cnf_is_equivalent_on_random_formulas():
    rng = random.Random(0)
    for _ in range(300):
        f = random_formula(rng)
        cnf = to_cnf(f)
        g = clauses_to_formula(cnf) if cnf else ("or", "A", ("not", "A"))
        assert equivalent(f, g)


def test_entailment_matches_sympy():
    rng = random.Random(2)
    for _ in range(100):
        kb, alpha = random_formula(rng, 2), random_formula(rng, 2)
        ours = tt_entails(kb, alpha)
        theirs = satisfiable(And(to_sympy(kb), Not(to_sympy(alpha)))) is False
        assert ours == theirs


def test_resolution_agrees_with_truth_table():
    rng = random.Random(3)
    for _ in range(60):
        kb, alpha = random_formula(rng, 2), random_formula(rng, 2)
        assert pl_resolution(kb, alpha) == tt_entails(kb, alpha)


def test_resolution_proof_ends_in_empty_clause():
    kb = parse("A <=> (~A & ~B)")
    trace = []
    assert pl_resolution(kb, "B", trace)
    proof = proof_from_trace(trace)
    assert proof[-1][0] == frozenset()
    assert len(proof) == 2


RULES = [parse_rule(r) for r in [
    "rain => wet_road", "sprinkler => wet_lawn", "wet_road & freezing => ice",
    "ice => slippery", "slippery & driving => danger", "fog & driving => danger",
    "danger => slow_down"]]


def test_chaining_agrees_with_truth_table():
    facts = {"rain", "freezing", "driving"}
    kb = conjoin([parse(" & ".join(sorted(p)) + " => " + h) for p, h in RULES]
                 + [parse(f) for f in sorted(facts)])
    derived = set(forward_chain(RULES, facts))
    for q in ["slow_down", "wet_lawn", "ice", "danger", "fog"]:
        assert (q in derived) == tt_entails(kb, q) == backward_chain(RULES, facts, q)


def test_forward_chaining_handles_facts_as_rules_and_each_symbol_once():
    order = forward_chain([parse_rule("a"), parse_rule("a => b")], set())
    assert order == ["a", "b"]
    assert len(order) == len(set(order))


def test_backward_chaining_survives_cycles():
    rules = [parse_rule("P => Q"), parse_rule("Q => P")]
    assert backward_chain(rules, set(), "P") is False
    assert backward_chain(rules, {"Q"}, "P") is True


def test_validity_and_satisfiability():
    assert is_valid(parse("P | ~P"))
    assert not is_satisfiable(parse("P & ~P"))
    assert is_satisfiable(parse("P => Q"))


# ---- exercise solutions ----

def test_equivalent_contrapositive_not_converse():
    assert equivalent(parse("P => Q"), parse("~Q => ~P"))
    assert not equivalent(parse("P => Q"), parse("Q => P"))


def test_exercise_1_cnf():
    assert to_cnf(parse("(P & Q) => R")) == [frozenset({"~P", "~Q", "R"})]
    assert set(to_cnf(parse("P <=> (Q | R)"))) == {
        frozenset({"~P", "Q", "R"}), frozenset({"~Q", "P"}), frozenset({"~R", "P"})}


def test_dpll_matches_brute_force():
    rng = random.Random(4)
    for _ in range(200):
        n = rng.randint(1, 5)
        clauses = []
        for _ in range(rng.randint(1, 10)):
            k = rng.randint(1, 3)
            lits = {("~" if rng.random() < 0.5 else "") + rng.choice(NAMES[:n]) for _ in range(k)}
            clauses.append(frozenset(lits))
        model = dpll(clauses)
        f = clauses_to_formula(clauses)
        assert (model is not None) == is_satisfiable(f)
        if model is not None:
            full = {s: model.get(s, False) for s in symbols(f)}
            assert evaluate(f, full)


def test_dpll_edge_cases():
    assert dpll([]) == {}
    assert dpll([frozenset()]) is None
    assert dpll([frozenset({"A"}), frozenset({"~A"})]) is None


def test_three_islanders():
    sols = knights_and_knaves({"A": "B <=> C", "B": "~A", "C": "~B"})
    assert sols == [{"A": False, "B": True, "C": False}]


def test_unify():
    assert unify(("Parent", "?x", "bob"), ("Parent", "ann", "?y")) == {"?x": "ann", "?y": "bob"}
    assert unify("?x", ("f", "?x")) is None
    assert unify(("f", "?x", "?x"), ("f", "a", "b")) is None
    assert unify(("f", "?x", "?y"), ("f", "?y", "a")) == {"?x": "?y", "?y": "a"}
    assert unify("a", "b") is None
    assert unify(("f", "a"), ("g", "a")) is None
