"""A small discrete Bayesian network: exact inference two ways, sampling, d-separation.

Each variable has a number of states (0, 1, ..., card - 1), a list of parents,
and a conditional probability table (CPT) of shape
    [card(parent_1), ..., card(parent_k), card(variable)],
so cpt[pa_1, ..., pa_k, :] is the distribution of the variable given its parents.
Variables must be added parents first (in a topological order).
"""
from __future__ import annotations

import itertools
import string
from collections import deque

import numpy as np


class Factor:
    """A non-negative table over named discrete variables (axes in `vars` order)."""

    def __init__(self, vars: list[str], table: np.ndarray):
        self.vars = list(vars)
        self.table = np.asarray(table, dtype=float)
        if self.table.ndim != len(self.vars):
            raise ValueError("table must have one axis per variable")

    def __mul__(self, other: "Factor") -> "Factor":
        out_vars = self.vars + [v for v in other.vars if v not in self.vars]
        letter = {v: string.ascii_letters[i] for i, v in enumerate(out_vars)}
        spec = (''.join(letter[v] for v in self.vars) + ',' + ''.join(letter[v] for v in other.vars)
                + '->' + ''.join(letter[v] for v in out_vars))
        return Factor(out_vars, np.einsum(spec, self.table, other.table))

    def sum_out(self, var: str) -> "Factor":
        i = self.vars.index(var)
        return Factor(self.vars[:i] + self.vars[i + 1:], self.table.sum(axis=i))

    def reduce(self, evidence: dict[str, int]) -> "Factor":
        """Fix observed variables to their values and drop those axes."""
        idx = tuple(evidence[v] if v in evidence else slice(None) for v in self.vars)
        return Factor([v for v in self.vars if v not in evidence], self.table[idx])


class BayesNet:
    def __init__(self):
        self.card: dict[str, int] = {}
        self.parents: dict[str, list[str]] = {}
        self.cpt: dict[str, np.ndarray] = {}

    @property
    def variables(self) -> list[str]:
        return list(self.card)

    def add(self, name: str, card: int, parents: list[str], cpt) -> "BayesNet":
        """Add a variable after all of its parents; rows of the CPT must sum to 1."""
        if name in self.card:
            raise ValueError(f"{name} already defined")
        for p in parents:
            if p not in self.card:
                raise ValueError(f"parent {p} of {name} must be added first")
        cpt = np.asarray(cpt, dtype=float)
        expected = tuple(self.card[p] for p in parents) + (card,)
        if cpt.shape != expected:
            raise ValueError(f"CPT of {name} has shape {cpt.shape}, expected {expected}")
        if np.any(cpt < 0) or not np.allclose(cpt.sum(axis=-1), 1.0):
            raise ValueError(f"CPT rows of {name} must be distributions")
        self.card[name], self.parents[name], self.cpt[name] = card, list(parents), cpt
        return self

    def children(self, name: str) -> list[str]:
        return [v for v in self.card if name in self.parents[v]]

    # ---------- probabilities ----------
    def joint_prob(self, assignment: dict[str, int]) -> float:
        """p(x_1, ..., x_n) = prod_i p(x_i | parents(x_i)) for a full assignment."""
        p = 1.0
        for v in self.card:
            idx = tuple(assignment[q] for q in self.parents[v]) + (assignment[v],)
            p *= self.cpt[v][idx]
        return p

    def query_enumeration(self, query: list[str], evidence: dict[str, int]) -> np.ndarray:
        """P(query | evidence) by summing the joint over every hidden assignment.

        Returns an array of shape [card(q) for q in query]. Cost: product of the
        cardinalities of all non-evidence variables.
        """
        hidden = [v for v in self.card if v not in query and v not in evidence]
        out = np.zeros([self.card[q] for q in query])
        for qvals in itertools.product(*(range(self.card[q]) for q in query)):
            total = 0.0
            for hvals in itertools.product(*(range(self.card[h]) for h in hidden)):
                a = dict(evidence)
                a.update(zip(query, qvals))
                a.update(zip(hidden, hvals))
                total += self.joint_prob(a)
            out[qvals] = total
        z = out.sum()
        if z == 0:
            raise ValueError("evidence has probability zero")
        return out / z

    def factors(self) -> list[Factor]:
        return [Factor(self.parents[v] + [v], self.cpt[v]) for v in self.card]

    def variable_elimination(self, query: list[str], evidence: dict[str, int],
                             order: list[str] | None = None) -> np.ndarray:
        """P(query | evidence) by summing out hidden variables one at a time."""
        fs = [f.reduce(evidence) for f in self.factors()]
        hidden = [v for v in self.card if v not in query and v not in evidence]
        for h in order if order is not None else hidden:
            touching = [f for f in fs if h in f.vars]
            fs = [f for f in fs if h not in f.vars]
            prod = touching[0]
            for f in touching[1:]:
                prod = prod * f
            fs.append(prod.sum_out(h))
        result = fs[0]
        for f in fs[1:]:
            result = result * f
        table = np.transpose(result.table, [result.vars.index(q) for q in query])
        return table / table.sum()

    def joint_table(self) -> np.ndarray:
        """The full joint distribution as an array with one axis per variable (small nets only)."""
        result = self.factors()[0]
        for f in self.factors()[1:]:
            result = result * f
        return np.transpose(result.table, [result.vars.index(v) for v in self.card])

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Ancestral sampling: draw each variable given its already-drawn parents."""
        out: dict[str, np.ndarray] = {}
        for v in self.card:
            probs = self.cpt[v][tuple(out[p] for p in self.parents[v])]   # shape (n, card) or (card,)
            probs = np.broadcast_to(probs, (n, self.card[v]))
            u = rng.random(n)[:, None]
            out[v] = np.minimum((u > np.cumsum(probs, axis=1)).sum(axis=1), self.card[v] - 1)
        return out

    # ---------- structure ----------
    def ancestors(self, nodes: set[str]) -> set[str]:
        """The nodes and all their ancestors."""
        seen, stack = set(nodes), list(nodes)
        while stack:
            for p in self.parents[stack.pop()]:
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def d_separated(self, X: set[str], Y: set[str], Z: set[str]) -> bool:
        """X and Y are d-separated by Z (Lauritzen et al. 1990 moral-graph criterion).

        Keep only X, Y, Z and their ancestors, marry every pair of parents of a
        common child, drop directions, delete Z: d-separated iff no path joins X and Y.
        """
        keep = self.ancestors(set(X) | set(Y) | set(Z))
        nbrs: dict[str, set[str]] = {v: set() for v in keep}
        for v in keep:
            ps = self.parents[v]
            for p in ps:
                nbrs[v].add(p)
                nbrs[p].add(v)
            for a, b in itertools.combinations(ps, 2):
                nbrs[a].add(b)
                nbrs[b].add(a)
        seen = set(X) - set(Z)
        queue = deque(seen)
        while queue:
            u = queue.popleft()
            if u in Y:
                return False
            for w in nbrs[u]:
                if w not in seen and w not in Z:
                    seen.add(w)
                    queue.append(w)
        return True


def sprinkler_network() -> BayesNet:
    """Cloudy -> Sprinkler, Cloudy -> Rain, {Sprinkler, Rain} -> WetGrass. State 1 = true.

    The numbers are illustrative, chosen for this book.
    """
    bn = BayesNet()
    bn.add("Cloudy", 2, [], [0.6, 0.4])
    bn.add("Sprinkler", 2, ["Cloudy"], [[0.5, 0.5], [0.9, 0.1]])
    bn.add("Rain", 2, ["Cloudy"], [[0.8, 0.2], [0.3, 0.7]])
    bn.add("WetGrass", 2, ["Sprinkler", "Rain"],
           [[[0.95, 0.05], [0.15, 0.85]],
            [[0.10, 0.90], [0.02, 0.98]]])
    return bn


def random_network(n_vars: int, max_parents: int, rng: np.random.Generator,
                   max_card: int = 3) -> BayesNet:
    """A random DAG (parents drawn from earlier variables) with random Dirichlet CPTs."""
    bn = BayesNet()
    for i in range(n_vars):
        name = f"X{i}"
        k = int(rng.integers(0, min(i, max_parents) + 1))
        parents = [f"X{j}" for j in sorted(rng.choice(i, size=k, replace=False))] if k else []
        card = int(rng.integers(2, max_card + 1))
        shape = tuple(bn.card[p] for p in parents) + (card,)
        cpt = rng.dirichlet(np.ones(card), size=int(np.prod(shape[:-1]))).reshape(shape)
        bn.add(name, card, parents, cpt)
    return bn
