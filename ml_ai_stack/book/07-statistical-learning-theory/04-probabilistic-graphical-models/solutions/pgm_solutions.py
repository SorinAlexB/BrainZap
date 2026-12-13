"""Reference solutions for the chapter 7.4 exercises.

Exercise 1. Naive Bayes with a binary class and 20 binary features:
1 (class prior) + 20 * 2 (one number per feature per class) = 41 parameters;
the full joint over 21 binary variables has 2^21 - 1 = 2,097,151.

Exercise 2. Talent -> Admitted <- Athletic is a collider. Talent and Athletic
are independent marginally, but conditioning on Admitted (the collider) makes
them dependent: an athletic admitted student no longer needs talent to explain
the admission (explaining away). P(T=1) = 0.3, P(T=1 | Adm=1) = 0.558, P(T=1 | Adm=1, Ath=1) = 0.300: once
athletics explains the admission, talent falls back to its prior.

Exercise 3. In p(x) = prod_i p(x_i | pa_i), the factors that do not mention v
cancel between numerator and denominator of p(v | x_rest) = p(x) / sum_v p(x).
The remaining factors are p(v | pa(v)) and p(c | pa(c)) for each child c,
which mention exactly the parents, the children and the children's parents.

Exercise 4. Eliminating the hub first multiplies p(h) and all 12 p(c_i | h)
into one product over the hub and the 12 children, 2^13 = 8192 entries
(4096 after the hub is summed out). Eliminating the
other children first creates only factors over the hub (2 entries), and the
largest factor is a CPT p(c | h) with 4 entries.

Exercise 5. Enumeration sums 2^(rows * cols) terms: 2^25 = 3.4e7 at 5 x 5 is
slow in Python and 2^100 at 10 x 10 is impossible. Exact methods for grids
(transfer matrices) cost about 2^cols per row; general MRFs need approximations.
"""
from __future__ import annotations

import itertools

import numpy as np

from bayes_net import BayesNet


def n_parameters(bn: BayesNet) -> int:
    """Sum over variables of (number of parent configurations) * (card - 1)."""
    return sum(int(np.prod(bn.cpt[v].shape[:-1])) * (bn.card[v] - 1) for v in bn.variables)


def berkson_network() -> BayesNet:
    bn = BayesNet()
    bn.add("Talent", 2, [], [0.7, 0.3])
    bn.add("Athletic", 2, [], [0.7, 0.3])
    bn.add("Admitted", 2, ["Talent", "Athletic"],
           [[[0.95, 0.05], [0.1, 0.9]], [[0.1, 0.9], [0.1, 0.9]]])
    return bn


def talent_given(bn: BayesNet, evidence: dict[str, int]) -> float:
    """P(Talent = 1 | evidence)."""
    return float(bn.query_enumeration(["Talent"], evidence)[1])


def markov_blanket(bn: BayesNet, v: str) -> set[str]:
    """Parents, children and the children's other parents of v."""
    kids = bn.children(v)
    blanket = set(bn.parents[v]) | set(kids)
    for c in kids:
        blanket |= set(bn.parents[c])
    blanket.discard(v)
    return blanket


def max_factor_size(bn: BayesNet, order: list[str], evidence: dict[str, int] | None = None) -> int:
    """Entries in the largest factor (initial or created) during elimination in `order`."""
    evidence = evidence or {}
    scopes = [set(bn.parents[v] + [v]) - set(evidence) for v in bn.variables]

    def size(scope):
        return int(np.prod([bn.card[u] for u in scope])) if scope else 1

    biggest = max(size(s) for s in scopes)
    for h in order:
        touching = [s for s in scopes if h in s]
        scopes = [s for s in scopes if h not in s]
        merged = set().union(*touching)
        biggest = max(biggest, size(merged))
        scopes.append(merged - {h})
    return biggest


def star_network(n_children: int) -> BayesNet:
    bn = BayesNet()
    bn.add("Hub", 2, [], [0.5, 0.5])
    for i in range(n_children):
        bn.add(f"C{i}", 2, ["Hub"], [[0.8, 0.2], [0.3, 0.7]])
    return bn


def _ising_terms(rows: int, cols: int, J: float, h: float):
    """Yield (spins, unnormalized weight) for every configuration."""
    edges = [(r * cols + c, r * cols + c + 1) for r in range(rows) for c in range(cols - 1)]
    edges += [(r * cols + c, (r + 1) * cols + c) for r in range(rows - 1) for c in range(cols)]
    for spins in itertools.product((-1, 1), repeat=rows * cols):
        s = np.array(spins)
        energy = J * sum(s[i] * s[j] for i, j in edges) + h * s.sum()
        yield s, np.exp(energy)


def ising_partition(rows: int, cols: int, J: float, h: float) -> float:
    """Z = sum over all spin configurations of exp(J sum_edges s_i s_j + h sum_i s_i)."""
    return float(sum(w for _, w in _ising_terms(rows, cols, J, h)))


def ising_prob_first_up(rows: int, cols: int, J: float, h: float) -> float:
    """P(s_0 = +1) by enumeration."""
    num = sum(w for s, w in _ising_terms(rows, cols, J, h) if s[0] == 1)
    return float(num / ising_partition(rows, cols, J, h))
