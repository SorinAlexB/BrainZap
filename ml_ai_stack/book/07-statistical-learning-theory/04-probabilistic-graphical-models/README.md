# 7.4 Probabilistic graphical models

> Track: **Deep** · Time: ~80 min · Prerequisites: [3.2 Conditional probability and Bayes' rule](../../03-probability-and-statistics/02-conditional-probability-and-bayes/README.md), [3.3 Random variables and distributions](../../03-probability-and-statistics/03-random-variables/README.md), [1.4 Graphs, BFS, DFS, and shortest paths](../../01-cs-foundations/04-graphs-and-search/README.md)
>
> You will be able to: write the factorization a Bayesian network encodes, read conditional independences off the graph with d-separation, compute exact posteriors by enumeration and by variable elimination, sample from a network, and explain what Markov random fields add.

**Origin.** Judea Pearl developed Bayesian networks and belief propagation in the 1980s and gathered the theory in [Pearl 1988](#references). The graphical criterion for reading independences, d-separation, was shown sound and complete by [Geiger, Verma and Pearl 1990](#references); the equivalent moral-graph test used in this chapter is from [Lauritzen, Dawid, Larsen and Leimer 1990](#references). Undirected models go back to the Ising model of statistical physics; their factorization theorem is due to Hammersley and Clifford (1971, unpublished) and was published with a proof by [Besag 1974](#references).

## Why this matters

A joint distribution over 30 binary variables has 2³⁰ − 1 ≈ 10⁹ free numbers. Nobody can estimate, store or reason with that. Yet most real systems have structure: a symptom depends on a few diseases, a word on a few previous words, a pixel on its neighbours. Graphical models write that structure down as a graph, which cuts the number of parameters from exponential to roughly linear, tells you which variables are irrelevant to a query, and turns inference into a sequence of small sums. Hidden Markov models ([7.6](../06-hidden-markov-models/README.md)), Gaussian mixtures ([7.5](../05-em-and-gaussian-mixtures/README.md)), naive Bayes ([6.9](../../06-classical-ml/09-naive-bayes/README.md)), Kalman filters, topic models and VAEs ([9.7](../../09-architectures/07-autoencoders-and-vaes/README.md)) are all graphical models; knowing the general picture makes each of them a special case instead of a new trick. Causal inference ([3.15](../../03-probability-and-statistics/15-causal-inference/README.md)) builds directly on the same graphs.

## Intuition

Four binary variables describe a garden: is it **C**loudy, is the **S**prinkler on, did it **R**ain, is the grass **W**et. Their causal story is a graph:

```mermaid
flowchart TD
    C[Cloudy] --> S[Sprinkler]
    C --> R[Rain]
    S --> W[WetGrass]
    R --> W
```

Each node gets a small table: the probability of its values given its parents. Cloudy needs 1 number, Sprinkler and Rain 2 each (one per value of Cloudy), WetGrass 4 (one per combination of Sprinkler and Rain): 9 numbers instead of 2⁴ − 1 = 15. The graph also says things without numbers. Once you know whether it is cloudy, the sprinkler tells you nothing more about rain. But if you see wet grass and then learn it rained, the sprinkler becomes *less* likely: rain already explains the wet grass. That last effect, **explaining away**, is the one people find surprising, and the graph predicts it.

## The idea, precisely

### Bayesian networks

A **Bayesian network** is a directed acyclic graph (DAG) G over random variables X₁, ..., X_n together with a conditional distribution p(xᵢ | pa(xᵢ)) for each node, where pa(xᵢ) are the values of its parents. It defines the joint distribution

```text
p(x_1, ..., x_n) = prod_{i=1}^{n} p(x_i | pa(x_i)).
```

This is a valid distribution (non-negative, sums to 1): sum out the variables in reverse topological order, and each sum over xᵢ removes one factor that sums to 1. For discrete variables each p(xᵢ | pa(xᵢ)) is a **conditional probability table (CPT)**. If every variable has k states and at most q parents, the network has at most n·k^q·(k − 1) free parameters instead of k^n − 1.

The factorization is just the chain rule p(x₁, ..., x_n) = Πᵢ p(xᵢ | x₁, ..., x_{i−1}) (in a topological order) with the assumption that each variable, given its parents, is independent of its other predecessors. Every DAG therefore encodes a set of **conditional independences** (written A ⊥ B | C: p(a, b | c) = p(a | c) p(b | c)).

### Reading independences: three building blocks

Every path in a DAG is made of three kinds of junctions at its middle node B:

| Junction | Shape | A ⊥ C marginally? | A ⊥ C given B? |
| --- | --- | --- | --- |
| chain | A → B → C | no | yes |
| fork | A ← B → C | no | yes |
| collider | A → B ← C | **yes** | **no** |

Proof for the collider: p(a, b, c) = p(a) p(c) p(b | a, c). Summing over b gives p(a, c) = p(a) p(c), so A ⊥ C. Conditioning on b leaves p(a, c | b) ∝ p(a) p(c) p(b | a, c), which in general does not factor into a function of a times a function of c. For the fork, p(a, c | b) = p(b) p(a | b) p(c | b)/p(b) = p(a | b) p(c | b). For the chain, p(a, c | b) = p(a) p(b | a) p(c | b)/p(b) = p(a | b) p(c | b).

**d-separation.** A path between X and Y is *blocked* by a set Z if it contains a chain or fork whose middle node is in Z, or a collider whose middle node is not in Z and has no descendant in Z. X and Y are **d-separated** by Z if every path between them is blocked. The theorem ([Geiger, Verma and Pearl 1990](#references)): if X and Y are d-separated by Z, then X ⊥ Y | Z in **every** distribution that factorizes over G; and if they are not d-separated, there is **some** distribution that factorizes over G in which they are dependent.

An equivalent test that is easier to code ([Lauritzen et al. 1990](#references)): keep only X, Y, Z and their ancestors; "marry" every pair of parents that share a child by adding an undirected edge; drop all directions (this is the *moral graph*); delete Z. X and Y are d-separated by Z exactly when no path connects them in what remains.

### Plate notation

Models for data sets repeat the same small structure N times, once per data point. Drawing N copies of every node is unreadable, so graphical models draw one copy inside a rectangle called a **plate**, labelled with the repeat count: whatever is inside the plate is replicated N times, with a separate copy of each variable, while nodes outside are shared by all copies. By convention a **shaded** node is observed and a **clear** node is latent (or a parameter being inferred); fixed hyperparameters are written as plain symbols with no circle.

```mermaid
flowchart LR
    H["hyperparameters (a, b)"] --> T(("θ"))
    T --> X
    subgraph plate["n = 1, ..., N"]
        X(("x_n"))
    end
    classDef obs fill:#bbb,stroke:#333;
    class X obs;
```

This is the model for i.i.d. data: a parameter θ (latent, outside the plate, drawn once) generates N observations xₙ (shaded). Unrolled, it is the network with edges θ → x₁, …, θ → x_N. The factorization it encodes is p(θ) ∏ₙ p(xₙ | θ), and d-separation reads off the key fact: the observations are independent **given θ**, but not marginally, because the path x₁ ← θ → x₂ is a fork that is only blocked when θ is observed. This is why data from the same source are exchangeable but not independent, and why learning from x₁ changes what we expect from x₂.

Other models of this book in plate form (the models themselves are developed in their own chapters):

- **Bayesian linear regression** ([7.10](../10-bayesian-linear-regression/README.md)): w outside the plate, with inputs and noise variance as fixed parameters; inside the plate xₙ (fixed) and yₙ (shaded) with w → yₙ.
- **Gaussian mixture** ([7.5](../05-em-and-gaussian-mixtures/README.md)): mixing weights π and the component parameters (μₖ, Σₖ) outside the plate; inside it, the latent assignment zₙ (clear) with π → zₙ, and the shaded observation xₙ with zₙ → xₙ and (μₖ, Σₖ) → xₙ.

### Inference

The basic task is a posterior p(Q | E = e) for query variables Q given observed evidence E = e. Every other variable H is hidden and must be summed out:

```text
p(q | e) = p(q, e) / p(e) = sum_h p(q, e, h)  /  sum_{q', h} p(q', e, h).
```

**Enumeration** evaluates this literally, one full joint probability per assignment of (q, h). Cost: (number of query values) × (number of hidden assignments) × n, exponential in the number of hidden variables.

**Variable elimination** pushes sums inside the product. In the sprinkler network,

```text
p(w) = sum_c sum_s sum_r p(c) p(s|c) p(r|c) p(w|s,r)
     = sum_s sum_r p(w|s,r) [ sum_c p(c) p(s|c) p(r|c) ]        (the bracket is a table tau(s, r))
```

so c is summed once into a 2 × 2 table instead of once per (s, r, w). In general you repeatedly pick a hidden variable, multiply the factors that mention it, and sum it out. The cost is exponential only in the size of the largest intermediate table, which depends on the elimination order. On a tree-structured graph, eliminating from the leaves inward makes one query linear in n; reusing those intermediate tables to get every marginal at once (two sweeps) is belief propagation, and the forward-backward algorithm of [7.6](../06-hidden-markov-models/README.md) is it on a chain. In general exact inference is NP-hard ([Cooper 1990](#references)), which motivates the approximate methods of [7.8 MCMC](../08-mcmc/README.md) and [7.9 variational inference](../09-variational-inference/README.md).

**Ancestral sampling** draws one joint sample by visiting nodes in topological order and sampling each from its CPT given the parents already drawn. It produces exact samples from p(x); estimating p(q | e) from samples by keeping only those that match e (rejection sampling) wastes most samples when p(e) is small.

### Markov random fields

An undirected graphical model (**Markov random field**, MRF) assigns a non-negative *potential* ψ_c to each clique c of an undirected graph:

```text
p(x) = (1/Z) prod_c psi_c(x_c),        Z = sum_x prod_c psi_c(x_c).
```

Potentials are not probabilities, so the **partition function** Z is needed to normalize, and computing it is as hard as inference. Independence is simpler to read: A ⊥ B | C whenever every path from A to B passes through C. For strictly positive distributions, the Hammersley-Clifford theorem says this graph-separation property holds exactly when p factorizes over the cliques ([Besag 1974](#references); [Koller and Friedman 2009](#references), chapter 4). Directed and undirected graphs express different independence sets: a collider A → B ← C (A ⊥ C but not given B) has no undirected equivalent on three nodes, and a four-cycle MRF has no DAG equivalent. Images (neighbouring pixels), Ising models and conditional random fields for sequence labelling are typical MRFs.

## Build it

The code is in [`src/bayes_net.py`](src/bayes_net.py). A **factor** is a table over named variables; CPTs, intermediate results and the final answer are all factors.

### Step 1: a network and its joint distribution

```python
import itertools
import numpy as np
from bayes_net import BayesNet

bn = BayesNet()
bn.add("Cloudy", 2, [], [0.6, 0.4])                              # P(C=0), P(C=1)
bn.add("Sprinkler", 2, ["Cloudy"], [[0.5, 0.5], [0.9, 0.1]])     # row = value of Cloudy
bn.add("Rain", 2, ["Cloudy"], [[0.8, 0.2], [0.3, 0.7]])
bn.add("WetGrass", 2, ["Sprinkler", "Rain"],
       [[[0.95, 0.05], [0.15, 0.85]],                             # S=0: R=0, R=1
        [[0.10, 0.90], [0.02, 0.98]]])                            # S=1: R=0, R=1

a = {"Cloudy": 1, "Sprinkler": 0, "Rain": 1, "WetGrass": 1}
print("p(C=1, S=0, R=1, W=1) =", round(bn.joint_prob(a), 6), "= 0.4 * 0.9 * 0.7 * 0.85")

total = sum(bn.joint_prob(dict(zip(bn.variables, vals)))
            for vals in itertools.product((0, 1), repeat=4))
print("sum over all 16 assignments:", round(total, 12))
```

Expected output:

```text
p(C=1, S=0, R=1, W=1) = 0.2142 = 0.4 * 0.9 * 0.7 * 0.85
sum over all 16 assignments: 1.0
```

The numbers are made up for illustration. `joint_prob` multiplies one entry of each CPT, which is the factorization formula.

### Step 2: inference by enumeration

```python
def query_enumeration(bn, query, evidence):
    hidden = [v for v in bn.variables if v not in query and v not in evidence]
    out = np.zeros([bn.card[q] for q in query])
    for qvals in itertools.product(*(range(bn.card[q]) for q in query)):
        for hvals in itertools.product(*(range(bn.card[h]) for h in hidden)):
            a = {**evidence, **dict(zip(query, qvals)), **dict(zip(hidden, hvals))}
            out[qvals] += bn.joint_prob(a)
    return out / out.sum()


def p_true(var, evidence):
    return query_enumeration(bn, [var], evidence)[1]


print(f"P(Rain)                        = {p_true('Rain', {}):.4f}")
print(f"P(Rain | Wet)                  = {p_true('Rain', {'WetGrass': 1}):.4f}")
print(f"P(Sprinkler)                   = {p_true('Sprinkler', {}):.4f}")
print(f"P(Sprinkler | Wet)             = {p_true('Sprinkler', {'WetGrass': 1}):.4f}")
print(f"P(Sprinkler | Wet, Rain)       = {p_true('Sprinkler', {'WetGrass': 1, 'Rain': 1}):.4f}")
```

Expected output:

```text
P(Rain)                        = 0.4000
P(Rain | Wet)                  = 0.5900
P(Sprinkler)                   = 0.3400
P(Sprinkler | Wet)             = 0.5256
P(Sprinkler | Wet, Rain)       = 0.2454
```

Wet grass raises both causes. Learning that it rained then drops the sprinkler from 0.53 to 0.25, below even its prior of 0.34 (rain also suggests clouds, which make the sprinkler less likely). That is explaining away: Sprinkler → WetGrass ← Rain is a collider, and observing the collider couples its parents.

Check the fork at Cloudy the same way:

```python
print(f"P(Sprinkler | Rain)            = {p_true('Sprinkler', {'Rain': 1}):.4f}")
print(f"P(Sprinkler | Cloudy)          = {p_true('Sprinkler', {'Cloudy': 1}):.4f}")
print(f"P(Sprinkler | Cloudy, Rain)    = {p_true('Sprinkler', {'Cloudy': 1, 'Rain': 1}):.4f}")
```

Expected output:

```text
P(Sprinkler | Rain)            = 0.2200
P(Sprinkler | Cloudy)          = 0.1000
P(Sprinkler | Cloudy, Rain)    = 0.1000
```

Rain and Sprinkler are dependent (0.22 versus the prior 0.34) through their common cause, and independent once Cloudy is known (0.1 either way).

### Step 3: variable elimination

Enumeration re-multiplies the same CPT entries many times. Variable elimination multiplies the factors that mention one hidden variable, sums it out, and repeats.

```python
from bayes_net import Factor

f_c = Factor(["Cloudy"], bn.cpt["Cloudy"])
f_s = Factor(["Cloudy", "Sprinkler"], bn.cpt["Sprinkler"])
f_r = Factor(["Cloudy", "Rain"], bn.cpt["Rain"])
f_w = Factor(["Sprinkler", "Rain", "WetGrass"], bn.cpt["WetGrass"]).reduce({"WetGrass": 1})

tau = (f_c * f_s * f_r).sum_out("Cloudy")          # tau(s, r) = sum_c p(c) p(s|c) p(r|c)
print("tau over", tau.vars, "\n", np.round(tau.table, 4))
joint_sr = tau * f_w                               # proportional to p(s, r | W=1)
post = joint_sr.table / joint_sr.table.sum()
print("P(S, R | W=1) by elimination:\n", np.round(post, 4))
print("matches enumeration:", np.allclose(post, query_enumeration(bn, ["Sprinkler", "Rain"], {"WetGrass": 1})))
```

Expected output:

```text
tau over ['Sprinkler', 'Rain'] 
 [[0.348 0.312]
 [0.252 0.088]]
P(S, R | W=1) by elimination:
 [[0.0292 0.4452]
 [0.3808 0.1448]]
matches enumeration: True
```

τ(s, r) is the marginal p(s, r): a 2 × 2 table computed once. `BayesNet.variable_elimination` does this for any query and elimination order.

How much work does each method do? On random networks with 14 binary-to-ternary variables, enumeration evaluates the joint once per assignment of the hidden variables, while elimination only builds small tables:

```python
import time
from bayes_net import random_network

rng = np.random.default_rng(0)
net = random_network(14, max_parents=2, rng=rng)
query, evidence = ["X13"], {"X0": 0}
n_hidden = int(np.prod([net.card[v] for v in net.variables if v not in query and v not in evidence]))
t0 = time.perf_counter(); p_enum = net.query_enumeration(query, evidence); t_enum = time.perf_counter() - t0
t0 = time.perf_counter(); p_ve = net.variable_elimination(query, evidence); t_ve = time.perf_counter() - t0
print(f"hidden assignments: {n_hidden:,}")
print("same answer:", np.allclose(p_enum, p_ve))
print(f"enumeration {t_enum:.2f} s, elimination {t_ve:.4f} s")
```

Expected output (the two timings vary by machine; on a laptop enumeration takes about a second and elimination under a millisecond):

```text
hidden assignments: 69,984
same answer: True
enumeration 1.31 s, elimination 0.0003 s
```

### Step 4: d-separation

`d_separated` implements the moral-graph test. We compare its verdicts with the numbers from Step 2: d-separated pairs must be exactly independent under *our* CPTs, which we check from the full joint table.

```python
J = bn.joint_table()                    # axes: Cloudy, Sprinkler, Rain, WetGrass
idx = {v: i for i, v in enumerate(bn.variables)}


def numerically_independent(x, y, z):
    """Is p(x, y | z) = p(x | z) p(y | z) for every value of z?"""
    keep = [idx[x], idx[y]] + [idx[v] for v in z]
    other = tuple(i for i in range(4) if i not in keep)
    m = np.moveaxis(J.sum(axis=other), [sorted(keep).index(i) for i in keep], range(len(keep)))
    pz = m.sum(axis=(0, 1), keepdims=True)
    pxz, pyz = m.sum(axis=1, keepdims=True), m.sum(axis=0, keepdims=True)
    return np.allclose(m * pz, pxz * pyz)


tests = [("Sprinkler", "Rain", []), ("Sprinkler", "Rain", ["Cloudy"]),
         ("Sprinkler", "Rain", ["Cloudy", "WetGrass"]), ("Cloudy", "WetGrass", ["Sprinkler", "Rain"]),
         ("Cloudy", "WetGrass", ["Rain"])]
for x, y, z in tests:
    print(f"{x} vs {y} given {z}: d-separated={bn.d_separated({x}, {y}, set(z))}, "
          f"independent={numerically_independent(x, y, z)}")
```

Expected output:

```text
Sprinkler vs Rain given []: d-separated=False, independent=False
Sprinkler vs Rain given ['Cloudy']: d-separated=True, independent=True
Sprinkler vs Rain given ['Cloudy', 'WetGrass']: d-separated=False, independent=False
Cloudy vs WetGrass given ['Sprinkler', 'Rain']: d-separated=True, independent=True
Cloudy vs WetGrass given ['Rain']: d-separated=False, independent=False
```

Each verdict matches. The third line is the collider: given Cloudy the parents are independent, and adding WetGrass to the evidence makes them dependent again.

### Step 5: ancestral sampling

```python
rng = np.random.default_rng(0)
samples = bn.sample(200_000, rng)
wet = samples["WetGrass"] == 1
print(f"P(Rain | Wet) from {wet.sum():,} kept samples: {samples['Rain'][wet].mean():.3f}  (exact {p_true('Rain', {'WetGrass': 1}):.3f})")
rare = (samples["WetGrass"] == 0) & (samples["Rain"] == 1) & (samples["Sprinkler"] == 1)
print(f"evidence W=0, R=1, S=1 keeps only {rare.sum()} of 200,000 samples")
```

Expected output:

```text
P(Rain | Wet) from 119,142 kept samples: 0.588  (exact 0.590)
evidence W=0, R=1, S=1 keeps only 367 of 200,000 samples
```

Rejection sampling works when the evidence is common and collapses when it is rare. MCMC ([7.8](../08-mcmc/README.md)) samples the posterior directly instead.

### Step 6: unroll a plate and check the independence it claims

A latent coin bias θ takes the values 0.2, 0.5, 0.8 with probabilities 0.3, 0.4, 0.3, and four flips x₁, …, x₄ are conditionally independent given θ (a plate of size 4).

```python
from bayes_net import BayesNet

theta_vals = np.array([0.2, 0.5, 0.8])
plated = BayesNet().add("theta", 3, [], [0.3, 0.4, 0.3])
for n in range(1, 5):
    plated.add(f"x{n}", 2, ["theta"], np.column_stack([1 - theta_vals, theta_vals]))

print("x1 and x2 d-separated given {}      :", plated.d_separated({"x1"}, {"x2"}, set()))
print("x1 and x2 d-separated given {theta} :", plated.d_separated({"x1"}, {"x2"}, {"theta"}))
p1 = plated.query_enumeration(["x1"], {})[1]
p12 = plated.query_enumeration(["x1", "x2"], {})[1, 1]
print(f"P(x1 = 1) = {p1:.3f}, P(x1 = 1, x2 = 1) = {p12:.3f}, product of marginals = {p1 * p1:.3f}")
post = plated.query_enumeration(["x4"], {"x1": 1, "x2": 1, "x3": 1})
print("P(x4 = 1 | x1 = x2 = x3 = 1) =", round(float(post[1]), 3), " versus the marginal", round(float(p1), 3))
s4 = plated.sample(300_000, np.random.default_rng(0))
both = (s4["x1"] == 1) & (s4["x2"] == 1)
print("ancestral sampling, P(x1 = x2 = 1):", round(float(both.mean()), 3))
```

Expected output:

```text
x1 and x2 d-separated given {}      : False
x1 and x2 d-separated given {theta} : True
P(x1 = 1) = 0.500, P(x1 = 1, x2 = 1) = 0.304, product of marginals = 0.250
P(x4 = 1 | x1 = x2 = x3 = 1) = 0.72  versus the marginal 0.5
ancestral sampling, P(x1 = x2 = 1): 0.304
```

The observations are dependent when θ is hidden (0.304 against 0.250 if they were independent) and independent once it is observed. Seeing three heads raises the chance of a fourth, which is learning about θ through the plate.

## Use it

There is no graphical-model library in this book's dependencies (pgmpy is the usual Python choice), but two standard tools give independent checks. `networkx.is_d_separator` implements d-separation, and `numpy.einsum` multiplies all CPTs into the full joint table in one tensor contraction, from which any posterior follows by summing and normalizing. We compare both against our code on a random 8-variable network, over every pair of variables and every conditioning set of size up to 2.

```python
import networkx as nx

rng = np.random.default_rng(1)
net = random_network(8, max_parents=3, rng=rng)
G = nx.DiGraph([(p, v) for v in net.variables for p in net.parents[v]])
G.add_nodes_from(net.variables)

checked = agree = 0
for x, y in itertools.combinations(net.variables, 2):
    rest = [v for v in net.variables if v not in (x, y)]
    for k in range(3):
        for z in itertools.combinations(rest, k):
            checked += 1
            agree += net.d_separated({x}, {y}, set(z)) == nx.is_d_separator(G, {x}, {y}, set(z))
print(f"d-separation agrees with networkx on {agree}/{checked} queries")

# P(X7 | X0 = 1) as one einsum over all CPTs
letters = {v: chr(ord("a") + i) for i, v in enumerate(net.variables)}
spec = ",".join("".join(letters[u] for u in net.parents[v] + [v]) for v in net.variables)
joint = np.einsum(spec + "->" + "".join(letters[v] for v in net.variables),
                  *[net.cpt[v] for v in net.variables])
p = joint[1].sum(axis=tuple(range(0, 6)))       # fix X0 = 1, sum X1..X6, keep X7
print("einsum matches elimination:", np.allclose(p / p.sum(), net.variable_elimination(["X7"], {"X0": 1})))
```

Expected output:

```text
d-separation agrees with networkx on 616/616 queries
einsum matches elimination: True
```

## Common mistakes

- **Reading arrows as "influence flows only forward".** Evidence flows both ways along edges: observing WetGrass changes the belief about Rain. Arrows define the factorization, not the direction of reasoning.
- **Forgetting that conditioning on a collider creates dependence.** Selecting data on a common effect (for example only hospitalized patients) makes its causes look correlated. This is Berkson's paradox, the collider row of the table.
- **Thinking d-connected means dependent.** d-connection means dependence is *possible*. Particular CPT numbers can still cancel and make variables independent; the theorem guarantees only the d-separated direction for every distribution.
- **Choosing an elimination order blindly.** Elimination is exact for any order, but a bad order creates huge intermediate tables. Eliminating a hub variable early can be exponentially slower than eliminating leaves first.
- **Rejection sampling with rare evidence.** The fraction of kept samples equals p(e). With many observed variables it is effectively zero.

## Summary

- A Bayesian network is a DAG plus CPTs; it defines p(x) = Πᵢ p(xᵢ | pa(xᵢ)), cutting parameters from exponential to about n·k^q.
- Chains and forks are blocked by observing the middle node; colliders are blocked unless the middle node or one of its descendants is observed (explaining away).
- d-separation ⇒ conditional independence in every distribution over the graph; test it on the moralized ancestral graph.
- Enumeration sums the joint over all hidden assignments; variable elimination sums out one variable at a time and is exponential only in the largest intermediate table. Exact inference is NP-hard in general.
- MRFs use clique potentials and a partition function Z; separation in the undirected graph gives independence.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference*. Morgan Kaufmann.
- Geiger, D., Verma, T., Pearl, J. (1990). Identifying independence in Bayesian networks. *Networks*, 20(5), 507–534. https://doi.org/10.1002/net.3230200504
- Lauritzen, S. L., Dawid, A. P., Larsen, B. N., Leimer, H.-G. (1990). Independence properties of directed Markov fields. *Networks*, 20(5), 491–505. https://doi.org/10.1002/net.3230200503
- Besag, J. (1974). Spatial interaction and the statistical analysis of lattice systems. *Journal of the Royal Statistical Society, Series B*, 36(2), 192–236. https://doi.org/10.1111/j.2517-6161.1974.tb00999.x
- Cooper, G. F. (1990). The computational complexity of probabilistic inference using Bayesian belief networks. *Artificial Intelligence*, 42(2–3), 393–405. https://doi.org/10.1016/0004-3702(90)90060-D
- Koller, D., Friedman, N. (2009). *Probabilistic Graphical Models: Principles and Techniques*. MIT Press. Chapters 3, 4 and 9.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Chapter 8.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 8.5 (directed graphical models). https://mml-book.com
