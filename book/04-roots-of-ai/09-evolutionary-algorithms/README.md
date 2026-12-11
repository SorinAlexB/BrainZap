# 4.9 Evolutionary algorithms

> Track: **Deep** · Time: ~100 min · Prerequisites: [4.2 Heuristic search and A*](../02-heuristic-search/README.md), [2.15 Gradient descent](../../02-math-foundations/15-gradient-descent/README.md), [3.4 Expectation, variance and covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md), [3.5 Common distributions](../../03-probability-and-statistics/05-common-distributions/README.md)
>
> You will be able to: write a genetic algorithm, an evolution strategy and differential evolution from scratch, explain what selection, crossover, mutation and the 1/5 rule do, show why evolution strategies estimate gradients, and judge when gradient-free search beats gradient descent.

**Origin.** John Holland at the University of Michigan introduced genetic algorithms, with bit strings, crossover and a theory of "schemata", in *Adaptation in Natural and Artificial Systems* ([Holland 1975](#references)). Independently, Ingo Rechenberg and Hans-Paul Schwefel in Berlin developed evolution strategies for real-valued engineering design in the 1960s and 70s ([Rechenberg 1973](#references); [Schwefel 1977](#references)), and Lawrence Fogel's group worked on evolving finite-state machines ([Fogel, Owens & Walsh 1966](#references)). Rainer Storn and Kenneth Price published differential evolution in 1997 ([Storn & Price 1997](#references)).

## Why this matters

Gradient descent needs a derivative. Many problems offer none: a schedule scored by a simulator, a neural architecture, a program, a reward that arrives only at the end of an episode, a discrete choice. Evolutionary algorithms only need to *evaluate* candidates, so they handle all of these, they are trivially parallel, and population methods are less easily trapped in the first local optimum. They are in current use in machine learning: regularized evolution found image-classification architectures that matched or exceeded hand-designed ones ([Real et al. 2019](#references)); evolution strategies trained policy networks for Atari and robot control as a gradient-free alternative to reinforcement learning ([Salimans et al. 2017](#references)); population-based training tunes hyperparameters while a model trains ([Jaderberg et al. 2017](#references)); and a language model proposing programs inside an evolutionary loop found new constructions in combinatorics ([Romera-Paredes et al. 2024](#references)). The price is evaluations: where a gradient exists, descent is far more efficient. This chapter shows both sides with measurements.

## Intuition

Breed dogs for speed. Start with a pack, race them, keep the fast ones for breeding, mix their traits, let random variation add novelty, repeat. Nobody computes a derivative of "speed" with respect to "genes"; the race is the only access to the objective. An evolutionary algorithm is that loop with candidate solutions in place of dogs:

```mermaid
flowchart LR
    A["Random population"] --> B["Evaluate fitness"]
    B --> C["Select the better candidates"]
    C --> D["Vary: crossover and mutation"]
    D --> B
    B -. "stop when good enough" .-> E["Return the best"]
```

Selection supplies pressure toward better solutions; variation supplies the new candidates to select from. Too little variation and the search stalls in the first good place it finds; too much and it is random search.

## The idea, precisely

### Genetic algorithms

A candidate is a **chromosome**, here a bit string x ∈ {0, 1}ⁿ, and a **fitness** function f scores it (we maximise). A generational GA with population size N repeats:

1. **Selection.** Pick parents with a bias toward fitter ones. In **tournament selection** of size k, draw k individuals at random (with replacement) and keep the fittest. If the population is ranked 1 (best) to N (worst), a tournament of size k picks rank r with probability

   ```text
   P(rank r) = ((N - r + 1) / N)^k  -  ((N - r) / N)^k
   ```

   because rank r wins exactly when every drawn individual has rank ≥ r, and not every one has rank ≥ r + 1. Larger k means stronger **selection pressure**. In **fitness-proportional (roulette) selection**, parent i is chosen with probability f_i / Σ f_j, which needs non-negative fitness and is sensitive to its scale.
2. **Crossover.** With probability p_c, recombine two parents. One-point crossover cuts both at a random position and swaps the tails; uniform crossover takes each bit from either parent with probability 1/2.
3. **Mutation.** Flip each bit independently with probability p_m, usually 1/n, which flips one bit per child on average.
4. **Replacement.** The children replace the population. **Elitism** copies the best individual unchanged, so the best fitness never decreases.

Why should this work? Holland's **schema theorem** counts how a *schema* spreads. A schema H fixes some positions and leaves the others free, such as `1*0**1`; it has **order** o(H) (fixed positions) and **defining length** δ(H) (distance between the first and last fixed position). With m(H, t) the number of members in generation t, f(H) their mean fitness and f̄ the population mean, proportional selection with one-point crossover and bit mutation gives

```text
E[m(H, t+1)]  >=  m(H, t) * f(H) / f̄ * (1 - p_c * δ(H) / (n - 1) - o(H) * p_m)
```

Short, low-order, above-average schemata receive exponentially more members. This is the theorem; the **building-block hypothesis**, that a GA works *because* it assembles good short schemata into good long ones, is a conjecture that is disputed and not a proven explanation of why GAs succeed.

### Evolution strategies

An evolution strategy works on real vectors x ∈ ℝⁿ (here we minimise) and makes **Gaussian mutation** its main operator: child = parent + σ · N(0, I). The notation (μ + λ) means μ parents produce λ children and the μ best of *parents and children* survive; (μ, λ) keeps the best μ of the children only.

- **(1+1)-ES with the 1/5 success rule.** One parent, one child per iteration, the better kept. Rechenberg found that on simple landscapes the best step size gives a success rate (fraction of children that improve on the parent) near 1/5: much higher means the steps are too timid, much lower that they overshoot. So adapt σ to keep the success rate at about 1/5. A smooth version multiplies σ at each step by

  ```text
  exp( (1[success] - 1/5) / (4/5) / sqrt(n + 1) )
  ```

  which is stationary exactly when the success frequency is 1/5.
- **(μ, λ)-ES with self-adaptation.** Each individual carries its own σ, mutated log-normally, σ' = σ exp(τ N(0, 1)) with τ ≈ 1/√n, and then used to mutate x. Selection picks individuals whose σ happened to suit the landscape, so good step sizes evolve along with good solutions.
- **ES as gradient estimation.** Evaluate f at random perturbations of the parameter vector θ and take a weighted average. For the smoothed objective J(θ) = E_ε[f(θ + σε)], ε ~ N(0, I), the gradient is

  ```text
  ∇J(θ) = (1/σ) E_ε[ f(θ + σε) ε ]
  ```

  To see why, write J(θ) = ∫ f(z) p(z; θ) dz with p the N(θ, σ²I) density; then ∇_θ p = p · (z − θ)/σ², and (z − θ)/σ² = ε/σ for z = θ + σε. Pairing each ε with −ε (**antithetic sampling**) cancels the f(θ) term and gives the estimator `(1/(2σn)) Σ (f(θ+σεᵢ) − f(θ−σεᵢ)) εᵢ`. For a quadratic f this estimator is unbiased for ∇f(θ) itself. Following it downhill is gradient descent without backpropagation, the method of [Salimans et al. (2017)](#references).

### Differential evolution

Differential evolution (DE) keeps a population of real vectors and builds each trial from *differences between members*, so the step size shrinks automatically as the population converges. The rand/1/bin variant, for each target xᵢ:

```text
mutant   v = x_a + F (x_b - x_c)           a, b, c distinct random members, different from i
trial    u_j = v_j  if rand < CR (or j is one forced coordinate), else x_i,j
replace  x_i <- u  if f(u) <= f(x_i)
```

F (about 0.5) scales the difference and CR is the crossover rate. DE has only these two knobs besides the population size, which made it a favourite for engineering design problems.

## Build it

The code is in [`src/evolutionary_algorithms.py`](src/evolutionary_algorithms.py).

### Step 1: a genetic algorithm on OneMax

OneMax scores a bit string by how many ones it has; the optimum is the all-ones string. It is trivial, which makes it good for seeing the dynamics.

```python
import numpy as np
from evolutionary_algorithms import genetic_algorithm, one_max

res = genetic_algorithm(one_max, n_bits=40, pop_size=50, generations=60, rng=np.random.default_rng(0))
print("best fitness:", res.best_fitness, "of 40, evaluations:", res.evaluations)
print("generation  best  mean")
for g in (0, 5, 10, 15, 20, 40, 60):
    print(f"{g:10} {res.best_history[g]:5.0f} {res.mean_history[g]:5.1f}")
first = next(g for g, v in enumerate(res.best_history) if v == 40)
print("first generation with the optimum:", first)
```

Expected output:

```text
best fitness: 40.0 of 40, evaluations: 2990
generation  best  mean
         0    28  20.9
         5    33  29.7
        10    37  34.1
        15    38  35.9
        20    40  37.6
        40    40  38.6
        60    40  38.5
first generation with the optimum: 20
```

A random 40-bit string has 20 ones on average, which is where the mean starts. By generation 20 the optimum is in the population, yet the mean stays near 38.5 rather than 40: mutation keeps flipping bits in the children of perfect parents, a constant cost of exploration.

### Step 2: selection pressure, derived and measured

Check the tournament formula by simulation: rank 1 is the best of 10 individuals.

```python
from evolutionary_algorithms import tournament_select

N, k = 10, 3
fitness = np.arange(N, 0, -1).astype(float)                # index 0 is rank 1 (the best)
wins = np.bincount(tournament_select(fitness, k, 200_000, np.random.default_rng(1)), minlength=N) / 200_000
theory = [((N - r + 1) / N) ** k - ((N - r) / N) ** k for r in range(1, N + 1)]
print("rank   simulated   formula")
for r in (1, 2, 5, 10):
    print(f"{r:4} {wins[r-1]:11.4f} {theory[r-1]:9.4f}")
print("probabilities sum to", round(sum(theory), 10))
```

Expected output:

```text
rank   simulated   formula
   1      0.2710    0.2710
   2      0.2174    0.2170
   5      0.0906    0.0910
  10      0.0011    0.0010
probabilities sum to 1.0
```

With k = 3 the best individual wins 27% of tournaments against 10% in a uniform draw, while the worst wins only 0.1%. Changing k tunes how greedy the search is.

### Step 3: a GA against the exact answer

The 0/1 knapsack problem ([1.9](../../01-cs-foundations/09-dynamic-programming/README.md)) has an exact dynamic-programming solution to compare against. The GA's fitness is the total value, minus a penalty if the chosen items are overweight.

```python
from evolutionary_algorithms import knapsack_fitness, knapsack_optimum

rng = np.random.default_rng(1)
n = 25
weights = rng.integers(5, 40, n)
values = rng.integers(10, 100, n)
capacity = int(weights.sum() * 0.4)
exact = knapsack_optimum(values, weights, capacity)
fit = knapsack_fitness(values, weights, capacity)
print("capacity", capacity, " exact optimum (dynamic programming):", exact)
for seed in range(3):
    r = genetic_algorithm(fit, n, pop_size=100, generations=150, rng=np.random.default_rng(seed))
    print(f"seed {seed}: GA value {r.best_fitness:.0f}, weight {weights @ r.best} <= {capacity}, "
          f"evaluations {r.evaluations}")
print("brute force would need", 2 ** n, "evaluations")
```

Expected output:

```text
capacity 232  exact optimum (dynamic programming): 760
seed 0: GA value 760, weight 231 <= 232, evaluations 14950
seed 1: GA value 760, weight 231 <= 232, evaluations 14950
seed 2: GA value 760, weight 231 <= 232, evaluations 14950
brute force would need 33554432 evaluations
```

The GA finds the exact optimum from every seed, using about 15,000 evaluations against 33 million for brute force. On this problem the exact method is still better, since dynamic programming costs n × capacity operations; a GA earns its place when no such structure exists.

### Step 4: the (1+1)-ES and the 1/5 rule

```python
from evolutionary_algorithms import one_plus_one_es, sphere

d = 10
x0 = np.full(d, 3.0)
res = one_plus_one_es(sphere, x0, sigma0=1.0, iterations=2000, rng=np.random.default_rng(0))
print(f"f(start) = {sphere(x0):.1f}, f(end) = {res.f:.2e}")
print("iteration   f           sigma")
for it in (0, 250, 500, 1000, 2000):
    print(f"{it:9} {res.history[it]:10.3e} {res.sigma_history[it]:10.3e}")
success = np.mean(np.diff(res.history[500:]) < 0)
print(f"success rate after iteration 500: {success:.2f}")
```

Expected output:

```text
f(start) = 90.0, f(end) = 2.92e-26
iteration   f           sigma
        0  9.000e+01  1.000e+00
      250  2.208e-01  1.042e-01
      500  6.844e-05  1.650e-03
     1000  1.442e-13  1.335e-07
     2000  2.920e-26  5.519e-14
success rate after iteration 500: 0.16
```

On the sphere f(x) = Σ xᵢ² the strategy converges linearly: f falls by a constant factor per iteration (a straight line on a log plot) because σ shrinks in step with the distance to the optimum. The measured success rate, 0.16, is close to the 1/5 the rule aims for; the rule steers the rate toward the target, it does not hit it exactly.

### Step 5: where evolution beats local search

The Rastrigin function has a bowl shape overlaid with a lattice of local minima. Its global minimum is 0 at the origin, and every integer lattice point is near a local minimum. We compare the (1+1)-ES (a local method) with differential evolution on five dimensions, over five seeds.

```python
from evolutionary_algorithms import rastrigin, differential_evolution

bounds = np.array([[-5.12, 5.12]] * 5)
es_final, de_good, de_bad = [], [], []
for seed in range(5):
    rng = np.random.default_rng(seed)
    es_final.append(one_plus_one_es(rastrigin, rng.uniform(-5.12, 5.12, 5), 0.5, 5000, rng).f)
    de_good.append(differential_evolution(rastrigin, bounds, pop_size=50, generations=300, F=0.5, CR=0.2,
                                          rng=np.random.default_rng(seed)).f)
    de_bad.append(differential_evolution(rastrigin, bounds, pop_size=50, generations=300, F=0.5, CR=0.9,
                                         rng=np.random.default_rng(seed)).f)
print("final Rastrigin value over 5 seeds (global optimum is 0):")
print("  (1+1)-ES, 5000 evaluations :", np.round(es_final, 2))
print("  DE with CR = 0.2          :", np.round(de_good, 4))
print("  DE with CR = 0.9          :", np.round(de_bad, 2))
```

Expected output:

```text
final Rastrigin value over 5 seeds (global optimum is 0):
  (1+1)-ES, 5000 evaluations : [37.81 61.69 33.83 45.77 56.71]
  DE with CR = 0.2          : [0. 0. 0. 0. 0.]
  DE with CR = 0.9          : [0.53 0.   0.01 0.13 1.83]
```

The local method always ends in a local minimum, with values between 33 and 62 (several lattice cells above the optimum). DE with a low crossover rate finds the global minimum every time. The same DE with CR = 0.9 does not do so reliably: after the same budget its five results range from 0.00 to 1.83. A plausible reason is that Rastrigin is *separable* (a sum of one-dimensional terms), so a low CR, which changes few coordinates per trial, lets each coordinate improve independently, while a high CR bundles many coordinate changes into one all-or-nothing trial. Hyperparameters matter, and the best setting depends on problem structure; evolutionary algorithms are not free of tuning, and no algorithm is best on all problems ([Wolpert & Macready 1997](#references)).

### Step 6: evolution strategies as a gradient estimator

First the estimator on a quadratic, where the true gradient is known: f(θ) = θᵀAθ + bᵀθ has ∇f = 2Aθ + b.

```python
from evolutionary_algorithms import es_gradient

A = np.diag([1.0, 2.0, 3.0, 4.0, 5.0])
b = np.arange(5.0)
quad = lambda th: float(th @ A @ th + b @ th)
theta = np.ones(5)
true_grad = 2 * A @ theta + b
for pairs in (10, 1000, 100_000):
    g = es_gradient(quad, theta, sigma=0.5, n_pairs=pairs, rng=np.random.default_rng(0))
    print(f"{pairs:7} pairs: error {np.linalg.norm(g - true_grad) / np.linalg.norm(true_grad):.3f}")
print("true gradient:", true_grad)
```

Expected output:

```text
     10 pairs: error 1.030
   1000 pairs: error 0.091
 100000 pairs: error 0.009
true gradient: [ 2.  5.  8. 11. 14.]
```

The relative error falls like 1/√(number of pairs), as Monte Carlo error should. Now use the estimator to train a model without backpropagation. The model is logistic regression on the breast-cancer data set (30 standardised features plus a bias, 569 samples). In one paragraph, for readers who have not met it yet (the full treatment is [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md)): the model scores a sample as z = w · x, turns the score into a probability p = 1 / (1 + e⁻ᶻ) of class 1, and the loss is the average of −log p for samples of class 1 and −log(1 − p) for samples of class 0, which the code below writes in the single form log(1 + eᶻ) − y z. A small loss means confident, correct probabilities. The only fact the ES needs is that this loss is a function of the weight vector w that it can evaluate; the reference is scikit-learn's solver, and we also run ordinary gradient descent with the analytic gradient for a fair comparison of cost.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from evolutionary_algorithms import es_minimize

X, y = load_breast_cancer(return_X_y=True)
Xb = np.c_[StandardScaler().fit_transform(X), np.ones(len(X))]

def loss(w):
    z = Xb @ w
    return float(np.mean(np.logaddexp(0, z) - y * z))       # mean logistic loss

ref = LogisticRegression(C=1e6, max_iter=5000).fit(Xb[:, :-1], y)
w_ref = np.r_[ref.coef_[0], ref.intercept_]

es = es_minimize(loss, np.zeros(31), sigma=0.1, lr=0.2, iterations=300, n_pairs=20, rng=np.random.default_rng(0))

w = np.zeros(31)
for _ in range(300):
    z = Xb @ w
    w -= 0.2 * Xb.T @ (1 / (1 + np.exp(-z)) - y) / len(y)    # gradient descent, analytic gradient

print(f"loss at zero weights        : {loss(np.zeros(31)):.4f}")
print(f"scikit-learn optimum        : {loss(w_ref):.4f}")
print(f"gradient descent, 300 steps : {loss(w):.4f}   (300 gradient evaluations)")
print(f"ES, 300 steps               : {es.f:.4f}   ({es.evaluations} loss evaluations)")
print(f"ES training accuracy        : {np.mean((Xb @ es.x > 0) == y):.3f}")
```

Expected output:

```text
loss at zero weights        : 0.6931
scikit-learn optimum        : 0.0130
gradient descent, 300 steps : 0.0663   (300 gradient evaluations)
ES, 300 steps               : 0.0659   (12301 loss evaluations)
ES training accuracy        : 0.988
```

ES learns: its loss drops from 0.69 to 0.066 and it classifies 98.8% of the training samples correctly. Both methods are still short of the optimum 0.013 after 300 steps, and they reach nearly the same loss, 0.066. But look at the bill: 12,301 loss evaluations for ES against 300 gradient evaluations for gradient descent. In 31 dimensions a gradient costs about as much as one evaluation of the function, whereas ES must probe each direction by sampling. That ratio gets worse with the number of parameters, and a network with millions of weights would be hopeless for this estimator on a single machine. ES wins when the objective cannot be differentiated (a game score, a simulator), when many machines can evaluate perturbations in parallel, and when the gradient is noisy or uninformative anyway.

### Step 7: greedy construction with random restarts, and 2-opt

Not every search problem needs a population. The travelling salesman problem (TSP) asks for the shortest closed tour that visits every city once. Two cheap tools give good tours quickly. The **nearest-neighbour** heuristic starts at a city and always walks to the closest city it has not visited. It is fast, but it has no guarantee: on some inputs it is worse than optimal by a factor that grows with the number of cities ([Rosenkrantz et al. 1977](#references)). Its result depends on the start city, so **random restarts** repeat it from several random starts and keep the shortest tour. **2-opt** is a local search ([Croes 1958](#references)): take two edges (a, b) and (c, d) of the tour, and if replacing them by (a, c) and (b, d) (which reverses the stretch between them) makes the tour shorter, do it; repeat until no pair helps.

For 9 random cities we can compute the exact optimum by brute force, trying all 8! = 40,320 orders of the cities after city 0, so we can measure the **optimality gap**, (length − optimum) / optimum. The table averages the gap over 100 random instances, for k restarts of plain nearest-neighbour and for k restarts where each tour is first improved by 2-opt:

```python
import numpy as np
from tsp_greedy import (brute_force_optimum, distance_matrix, nearest_neighbour_tour,
                        random_cities, restarts_nn, tour_length, two_opt)

D = distance_matrix(random_cities(9, 0))
tour = nearest_neighbour_tour(D, 0)
better = two_opt(D, tour)
print(f"one instance: nearest neighbour {tour_length(D, tour):.3f}, after 2-opt {tour_length(D, better):.3f}, "
      f"optimum {brute_force_optimum(D):.3f}")

ks = [1, 5, 20, 100]
gap = {(k, imp): [] for k in ks for imp in (False, True)}
for seed in range(100):
    D = distance_matrix(random_cities(9, seed))
    opt = brute_force_optimum(D)
    for k in ks:
        for imp in (False, True):
            gap[(k, imp)].append(restarts_nn(D, k, seed, improve=imp)[1] / opt - 1)
print("restarts   greedy only: mean gap, solved exactly   greedy + 2-opt: mean gap, solved exactly")
for k in ks:
    a, b = np.array(gap[(k, False)]), np.array(gap[(k, True)])
    print(f"{k:8d}   {100 * a.mean():16.2f}%  {100 * np.mean(a < 1e-9):12.0f}%   {100 * b.mean():17.2f}%  {100 * np.mean(b < 1e-9):12.0f}%")
```

```text
one instance: nearest neighbour 3.550, after 2-opt 3.303, optimum 3.274
restarts   greedy only: mean gap, solved exactly   greedy + 2-opt: mean gap, solved exactly
       1               8.31%            15%                0.62%            74%
       5               3.42%            37%                0.07%            94%
      20               2.28%            47%                0.03%            97%
     100               2.12%            48%                0.03%            97%
```

A single nearest-neighbour tour is on average 8% longer than the optimum and exactly optimal for 15% of the instances. Five restarts cut the gap to 3.4% and 20 to 2.3%, but 100 restarts barely help beyond that: the construction is deterministic given its start city, so with 9 cities there are at most 9 different tours however many restarts you make, and the 2.1% left is what the best of them gives. Restarts only pay when each run can end up somewhere different. 2-opt changes the picture: one polished tour is already within 0.6% on average, 5 restarts reach 0.07%, and nearly all instances (97% at 20 restarts and above) are solved exactly. Local search finds a local optimum, a tour no single 2-opt move improves, and the restarts supply different starting points, so a few restarts of cheap construction plus local search is a strong baseline long before any population-based method is needed. Compare with the genetic algorithm of [exercise 3](exercises.md), which attacks the same problem with a population, order crossover and swap mutation, and ask what it buys over this baseline at 8 or 9 cities and at 200.

## Use it

SciPy ships `scipy.optimize.differential_evolution`. Configured with the same strategy (`rand1bin`), population size (10 × 5 dimensions = 50) and parameters as our version, it should show the same pattern. The numbers cannot match exactly because the random streams differ.

```python
from scipy.optimize import differential_evolution as scipy_de

for cr in (0.2, 0.9):
    ours = [differential_evolution(rastrigin, bounds, pop_size=50, generations=300, F=0.5, CR=cr,
                                   rng=np.random.default_rng(s)).f for s in range(5)]
    theirs = [scipy_de(rastrigin, bounds, strategy="rand1bin", popsize=10, maxiter=300, tol=0,
                       mutation=0.5, recombination=cr, polish=False, seed=s).fun for s in range(5)]
    print(f"CR = {cr}: ours best/worst {min(ours):.2e} / {max(ours):.2f}   scipy best/worst {min(theirs):.2e} / {max(theirs):.2f}")
```

Expected output:

```text
CR = 0.2: ours best/worst 0.00e+00 / 0.00   scipy best/worst 0.00e+00 / 0.00
CR = 0.9: ours best/worst 2.18e-06 / 1.83   scipy best/worst 5.21e-05 / 1.94
```

Both versions solve every seed with CR = 0.2 and leave residual error with CR = 0.9, so the lesson of Step 5 is not an accident of our code. For serious work on continuous problems, use CMA-ES, which adapts a full covariance matrix of the mutation distribution ([Hansen & Ostermeier 2001](#references)) and is widely regarded as the default evolution strategy for continuous problems of moderate dimension; it is in the optional `cma` package, which this book does not require:

```python
# no-run
# pip install cma          (optional)
import cma
es = cma.CMAEvolutionStrategy(5 * [1.0], 0.5)
es.optimize(rastrigin)
print(es.result.xbest)
```

## Common mistakes

- **Forgetting that fitness must be maximised or minimised consistently.** The GA here maximises, the ES and DE minimise. Passing `-f` fixes it; passing neither silently optimises the wrong direction.
- **Proportional selection on fitness that can be negative or tiny.** Roulette weights need non-negative values, and an offset of 1,000,000 flattens all differences. Shift by the minimum, rank the individuals, or use tournaments.
- **Mutation rate far from 1/n for bit strings.** Much lower and the search stalls; much higher and it becomes random search. Start from 1/n.
- **Judging an evolutionary algorithm from one run.** Results depend on the seed. Report the best, median and worst over several seeds, as Step 5 does.
- **Using a population method when a greedy start plus local search is enough.** On a small TSP, a few restarts of nearest-neighbour with 2-opt come within a fraction of a percent of optimal (Step 7); build that baseline first and make the population method beat it.
- **Counting generations instead of evaluations.** A population of 100 for 100 generations is 10,000 evaluations. Compare methods at equal evaluation budgets, and remember that expensive fitness functions dominate the cost.

## Summary

- Evolutionary algorithms optimise a black box by repeating *evaluate, select, vary*; they need no gradient, only function values.
- GA: tournament or proportional selection, crossover, bit-flip mutation, elitism. Tournament selection picks rank r with probability ((N−r+1)/N)ᵏ − ((N−r)/N)ᵏ. Holland's schema theorem bounds the growth of short, fit schemata.
- ES: Gaussian mutation with an adapted step size (the 1/5 success rule, or self-adaptation). With antithetic samples, ES estimates the gradient of the smoothed objective, ∇J = E[f(θ+σε) ε]/σ.
- DE builds mutants from differences of population members; the crossover rate matters, as the Rastrigin experiment shows.
- Greedy construction (nearest neighbour for the TSP) plus local search (2-opt) and a few restarts is a strong baseline; restarts only help while each run can end somewhere different.
- Local search ends in the nearest local minimum; population methods can escape it, at the cost of many evaluations. When gradients exist, use them.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). This closes Part 4. The next part is data: [5.1 pandas essentials](../../05-data-science/01-pandas-essentials/README.md).

## References

- Rosenkrantz, D. J., Stearns, R. E., Lewis, P. M. (1977). An analysis of several heuristics for the traveling salesman problem. *SIAM Journal on Computing*, 6(3), 563–581.
- Croes, G. A. (1958). A method for solving traveling-salesman problems. *Operations Research*, 6(6), 791–812.
- Gift, N., Deza, A. (2021). *Practical MLOps*. O'Reilly. Chapter 2, "Optimization" and Appendix F (a greedy travelling-salesman heuristic).
- Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press (MIT Press edition, 1992).
- Rechenberg, I. (1973). *Evolutionsstrategie: Optimierung technischer Systeme nach Prinzipien der biologischen Evolution*. Frommann-Holzboog, Stuttgart.
- Schwefel, H.-P. (1977). *Numerische Optimierung von Computer-Modellen mittels der Evolutionsstrategie*. Birkhäuser, Basel.
- Fogel, L. J., Owens, A. J., Walsh, M. J. (1966). *Artificial Intelligence through Simulated Evolution*. Wiley.
- Storn, R., Price, K. (1997). Differential evolution: a simple and efficient heuristic for global optimization over continuous spaces. *Journal of Global Optimization*, 11, 341-359. https://doi.org/10.1023/A:1008202821328
- Wolpert, D. H., Macready, W. G. (1997). No free lunch theorems for optimization. *IEEE Transactions on Evolutionary Computation*, 1(1), 67-82. https://doi.org/10.1109/4235.585893
- Hansen, N., Ostermeier, A. (2001). Completely derandomized self-adaptation in evolution strategies. *Evolutionary Computation*, 9(2), 159-195. https://doi.org/10.1162/106365601750190398
- Salimans, T., Ho, J., Chen, X., Sidor, S., Sutskever, I. (2017). Evolution strategies as a scalable alternative to reinforcement learning. https://arxiv.org/abs/1703.03864
- Jaderberg, M., et al. (2017). Population based training of neural networks. https://arxiv.org/abs/1711.09846
- Real, E., Aggarwal, A., Huang, Y., Le, Q. V. (2019). Regularized evolution for image classifier architecture search. *AAAI 2019*. https://arxiv.org/abs/1802.01548
- Romera-Paredes, B., et al. (2024). Mathematical discoveries from program search with large language models. *Nature*, 625, 468-475. https://doi.org/10.1038/s41586-023-06924-6
- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Chapter 4 (search in complex environments; local search and evolutionary algorithms).
