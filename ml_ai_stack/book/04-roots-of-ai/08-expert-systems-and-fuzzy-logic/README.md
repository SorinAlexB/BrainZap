# 4.8 Expert systems and fuzzy logic

> Track: **Deep** · Time: ~85 min · Prerequisites: [4.6 Logic and knowledge representation](../06-logic-and-knowledge-representation/README.md), [0.4 Python basics](../../00-start-here/04-python-basics/README.md)
>
> You will be able to: build a rule-based expert system that reasons with uncertain evidence and explains its conclusions, define fuzzy sets and membership functions, run a Mamdani fuzzy controller by hand and in code, and say what rule-based AI could and could not do.

**Origin.** Expert systems grew out of the DENDRAL project at Stanford, begun in the mid-1960s by Edward Feigenbaum, Bruce Buchanan, Joshua Lederberg and colleagues, which inferred molecular structures from mass-spectrometer data using the rules chemists used ([Lindsay et al. 1980](#references)). Its successor MYCIN, written by Edward Shortliffe in the 1970s, advised physicians on antibiotics for blood infections and introduced *certainty factors* for reasoning with uncertain evidence ([Shortliffe & Buchanan 1975](#references); [Buchanan & Shortliffe 1984](#references)). Separately, Lotfi Zadeh published *fuzzy sets* in 1965 ([Zadeh 1965](#references)); Ebrahim Mamdani and Sedrak Assilian used them in 1975 to control a steam engine with rules written in words ([Mamdani & Assilian 1975](#references)).

## Why this matters

Before machine learning dominated, the dominant way to build a "smart" system was to interview an expert, write down their rules, and run them. XCON, which checked and configured computer orders for Digital Equipment Corporation ([McDermott 1982](#references)), was one of the best-known commercial examples; a loan-approval workflow, a clinical alert, a content filter or an LLM guardrail that blocks certain tool calls are all rule-based systems today. They are cheap to audit, can explain every decision by pointing at the rules that fired, and behave identically every time. Their weaknesses explain why learning from data took over: someone must write and maintain thousands of interacting rules (the *knowledge acquisition bottleneck*), and they fail abruptly outside the cases their authors imagined. Fuzzy logic is the older, still-used answer to a different problem: a controller that must turn words such as "fairly warm" into smooth numeric actions. Knowing both lets you decide when explicit rules beat a trained model, and lets you read the many ML papers that borrow the vocabulary.

## Intuition

A mechanic diagnosing a car that will not start works from rules of thumb: "If the lights are dim and the engine cranks slowly, the battery is probably weak." Notice three things. The rule has *conditions* and a *conclusion*. The word "probably" attaches a strength to it. And a second, independent clue ("it is freezing") should raise confidence in the same conclusion without pushing it past certainty. An expert system encodes exactly this: rules, a number for each rule's strength, and a procedure for combining several pieces of evidence for the same conclusion. It can also answer "why do you think so?" by listing the rules that fired.

Now a thermostat rule: "If the room is warm, run the fan at medium speed." What does "warm" mean? Is 24 °C warm? Is 24.1? A rule with a hard cut-off (warm means 20 to 28 °C) makes the fan lurch from slow to medium at one sharp temperature. Zadeh's idea is to let *warmth be a matter of degree*: 20 °C is fully warm (degree 1), 25 °C is warm to degree 0.5, 30 °C not warm at all (degree 0). Rules then fire to a degree, the outputs blend, and the fan speed changes smoothly with the temperature.

## The idea, precisely

### Production systems

A **production system** has three parts: a **working memory** of facts about the current case, a **rule base** of IF-THEN rules written by experts, and an **inference engine** that repeats the cycle *match* (find the rules whose conditions hold), *select* (choose one when several match, the **conflict resolution** step: by priority, by specificity, by recency), *act* (add the conclusion to memory). **Forward chaining** runs this from the facts, as in [4.6](../06-logic-and-knowledge-representation/README.md); **backward chaining** starts from a hypothesis and asks for the evidence it needs, which is how MYCIN interviewed a doctor. Matching thousands of rules against thousands of facts every cycle is the cost; the Rete algorithm avoids it by caching partial matches in a network, so that only the effect of each change is recomputed ([Forgy 1982](#references)).

A real expert system adds an **explanation facility**: because every conclusion comes from a rule, the system can answer *how* ("which rules led to this?") and *why* ("why do you ask for this fact?"). This is the property that rule systems keep and neural networks lack.

### Certainty factors

MYCIN's evidence was uncertain, so each belief carries a **certainty factor** (CF) in [-1, 1]: 1 is "certainly true", -1 "certainly false", 0 "no evidence". A rule has its own CF, the strength with which its conclusion follows when the premise is fully true. The calculus has three steps. This is MYCIN's later (EMYCIN) form: the 1975 paper ([Shortliffe & Buchanan 1975](#references)) kept separate measures of belief and disbelief with CF = MB − MD, and the single-number combination rule below, including the opposite-sign case, is described in [Buchanan & Shortliffe 1984](#references):

1. **Premise.** The CF of a conjunction of conditions is the *minimum* of their CFs. A premise counts as true only if it exceeds 0.2.
2. **Contribution.** A rule contributes `CF(rule) × CF(premise)` to its conclusion.
3. **Combination.** Several contributions to the same hypothesis combine, for contributions x and y of the same sign, as

```text
both >= 0:    x + y (1 - x)
both <= 0:    x + y (1 + x)
```

   and for opposite signs `(x + y) / (1 - min(|x|, |y|))`. Combining two confirming pieces of evidence moves the belief toward 1 but never past it, and each new piece adds less. The operation is commutative and associative, so the order in which rules fire does not matter (for two positive values it follows from 1 − (x + y(1 − x)) = (1 − x)(1 − y); the tests check the mixed-sign case numerically).

The CF calculus is a pragmatic device, not probability theory. For two positive contributions x and y the formula equals 1 − (1 − x)(1 − y), the probability that at least one of two independent causes occurs (the "noisy-OR"); later analysis showed that CFs have a probabilistic reading only under strong independence assumptions ([Heckerman 1986](#references)). Bayesian networks, which came to replace them, handle dependent evidence properly ([Pearl 1988](#references)).

### Fuzzy sets

A classical set either contains an element or does not. A **fuzzy set** A over a universe X has a **membership function** μ_A : X → [0, 1]; μ_A(x) is the degree to which x belongs. Common shapes, with parameters chosen by the designer:

```text
triangular(a, b, c):      0 at a, rising to 1 at b, falling to 0 at c
trapezoidal(a, b, c, d):  0 at a, 1 from b to c, 0 at d
gaussian(m, s):           exp(-(x - m)^2 / (2 s^2))
```

With a == b (or c == d) the shape is a *shoulder*: it starts at 1, as "cool" does at the bottom of a temperature range. Zadeh's operations generalise the Boolean ones, which they reproduce when all degrees are 0 or 1:

```text
A AND B:  min(μ_A, μ_B)       A OR B:  max(μ_A, μ_B)       NOT A:  1 - μ_A
```

(Other t-norms such as the product are also used.) Two Boolean laws break: "tall or not tall" has degree max(μ, 1 − μ), which is below 1 whenever 0 < μ < 1. That is by design, but it is also why fuzzy degrees are **not probabilities**: μ = 0.7 for "tall" does not mean a 70% chance that the person is tall; it says how well the person fits the word. A **linguistic variable** such as temperature is a variable whose values are fuzzy sets named by words (cool, warm, hot).

### Mamdani inference

A Mamdani controller maps crisp inputs to a crisp output in four steps ([Mamdani & Assilian 1975](#references)):

1. **Fuzzify.** For each input and each term, compute the degree μ(input).
2. **Evaluate antecedents.** The firing strength of a rule is the AND (minimum) of the degrees of its conditions.
3. **Imply and aggregate.** Clip each rule's output set at its firing strength, `min(strength, μ_consequent(y))`, and take the pointwise maximum over rules.
4. **Defuzzify.** Turn the aggregated set back into one number, most often by its centre of gravity:

```text
y* = ∫ y μ(y) dy / ∫ μ(y) dy        (computed with the trapezoid rule on a fine grid)
```

The **Sugeno** variant ([Takagi & Sugeno 1985](#references)) gives each rule a constant output c_i instead of a fuzzy set and returns the weighted average `Σ w_i c_i / Σ w_i`, where w_i is the firing strength. It skips steps 3 and 4 and is cheaper.

## Build it

The code is in [`src/expert_rules.py`](src/expert_rules.py) (certainty factors and the rule engine) and [`src/fuzzy_mamdani.py`](src/fuzzy_mamdani.py) (fuzzy sets and Mamdani inference).

### Step 1: combining evidence

```python
from expert_rules import combine_cf

print("0.6 and 0.6      ->", round(combine_cf(0.6, 0.6), 4))
print("0.6, 0.6 and 0.6 ->", round(combine_cf(combine_cf(0.6, 0.6), 0.6), 4))
print("0.8 and -0.5     ->", round(combine_cf(0.8, -0.5), 4))
print("-0.4 and -0.4    ->", round(combine_cf(-0.4, -0.4), 4))
print("0.8 and -0.8     ->", round(combine_cf(0.8, -0.8), 4))
a, b, c = 0.5, 0.7, 0.3
print("order independent (positives):", round(combine_cf(combine_cf(a, b), c), 10) == round(combine_cf(a, combine_cf(b, c)), 10))
```

Expected output:

```text
0.6 and 0.6      -> 0.84
0.6, 0.6 and 0.6 -> 0.936
0.8 and -0.5     -> 0.6
-0.4 and -0.4    -> -0.64
0.8 and -0.8     -> 0.0
order independent (positives): True
```

Two 0.6 pieces of evidence give 0.84, a third gives 0.936: each adds less and the belief never reaches 1. Equal evidence for and against cancels exactly: 0.8 and -0.8 give 0.

### Step 2: a rule base and an inference loop

A toy car-diagnosis base. Rules are written as `name: conditions => conclusion (CF)`, and the inference function recomputes each hypothesis from all rules whose premises are believed, until the numbers stop changing.

```python
from expert_rules import parse_rules, infer, explain

rules = parse_rules([
    "R1: lights_dim & slow_crank => weak_battery (0.8)",
    "R2: clicking_noise & no_crank => weak_battery (0.7)",
    "R3: cold_weather => weak_battery (0.3)",
    "R4: radio_works => weak_battery (-0.5)",
    "R5: weak_battery & battery_old => replace_battery (0.9)",
    "R6: weak_battery => try_jump_start (0.8)",
    "R7: cranks_normally & fuel_gauge_empty => out_of_fuel (0.9)",
])
evidence = {"lights_dim": 1.0, "slow_crank": 0.9, "clicking_noise": 0.8, "no_crank": 0.6,
            "cold_weather": 1.0, "radio_works": 0.7, "battery_old": 0.8}
beliefs = infer(rules, evidence)
for h in sorted(set(beliefs) - set(evidence)):
    print(f"{h:15} CF {beliefs[h]:.3f}")
print()
print("\n".join(explain(rules, beliefs, "replace_battery")))
```

Expected output:

```text
replace_battery CF 0.720
try_jump_start  CF 0.660
weak_battery    CF 0.825

replace_battery: CF 0.720
  by R5 (rule CF +0.90 x premise 0.80 = +0.720)
    weak_battery: CF 0.825
      by R1 (rule CF +0.80 x premise 0.90 = +0.720)
      by R2 (rule CF +0.70 x premise 0.60 = +0.420)
      by R3 (rule CF +0.30 x premise 1.00 = +0.300)
      by R4 (rule CF -0.50 x premise 0.70 = -0.350)
```

Read the explanation like a doctor's chart. R1 contributes 0.8 × min(1.0, 0.9) = 0.72, R2 contributes 0.7 × min(0.8, 0.6) = 0.42, R3 contributes 0.3, and R4, which speaks against, contributes -0.5 × 0.7 = -0.35. The three confirming contributions combine to 0.886, the disconfirming one pulls that down to 0.825, and R5 turns a weak-battery belief of 0.825 and an old battery of 0.8 into 0.9 × 0.8 = 0.72 for replacement. `out_of_fuel` never appears: R7 needs `cranks_normally`, which nobody asserted, so it did not fire (its premise CF is 0, below the 0.2 threshold). The `explain` helper is the whole explanation facility of this system.

Changing one piece of evidence shows how brittle the belief is to the rule CFs, which the expert chose by hand:

```python
for cf in (0.0, 0.35, 0.7, 1.0):
    b = infer(rules, {**evidence, "radio_works": cf})
    print(f"radio_works {cf:.2f} -> weak_battery {b['weak_battery']:.3f}, replace_battery {b['replace_battery']:.3f}")
```

Expected output:

```text
radio_works 0.00 -> weak_battery 0.886, replace_battery 0.720
radio_works 0.35 -> weak_battery 0.862, replace_battery 0.720
radio_works 0.70 -> weak_battery 0.825, replace_battery 0.720
radio_works 1.00 -> weak_battery 0.773, replace_battery 0.695
```

### Step 3: fuzzy sets

A fan controller with two inputs, temperature (0 to 40 °C) and relative humidity (0 to 100%), one output, fan speed (0 to 100%).

```python
import numpy as np
from fuzzy_mamdani import (triangular, trapezoidal, FuzzyRule, MamdaniSystem, sugeno_infer,
                           f_or, f_not)

temp_terms = {"cool": trapezoidal(0, 0, 10, 20), "warm": triangular(10, 20, 30),
              "hot": trapezoidal(20, 30, 40, 40)}
hum_terms = {"dry": trapezoidal(0, 0, 30, 50), "humid": trapezoidal(30, 50, 100, 100)}
speed_terms = {"slow": triangular(0, 0, 50), "medium": triangular(25, 50, 75),
               "fast": triangular(50, 100, 100)}
rules_fan = [
    FuzzyRule((("temp", "cool"),), "slow"),
    FuzzyRule((("temp", "warm"), ("hum", "dry")), "medium"),
    FuzzyRule((("temp", "warm"), ("hum", "humid")), "fast"),
    FuzzyRule((("temp", "hot"),), "fast"),
]
fan = MamdaniSystem({"temp": temp_terms, "hum": hum_terms}, (0, 100), speed_terms, rules_fan)

for t in (15, 24, 30):
    print(f"{t} C:", {name: round(float(mu(t)), 2) for name, mu in temp_terms.items()})
warm = temp_terms["warm"]
mu = float(warm(24))
print(f"'warm or not warm' at 24 C has degree {float(f_or(mu, f_not(mu))):.1f}, not 1")
```

Expected output:

```text
15 C: {'cool': 0.5, 'warm': 0.5, 'hot': 0.0}
24 C: {'cool': 0.0, 'warm': 0.6, 'hot': 0.4}
30 C: {'cool': 0.0, 'warm': 0.0, 'hot': 1.0}
'warm or not warm' at 24 C has degree 0.6, not 1
```

At 24 °C the room is warm to degree 0.6 and hot to degree 0.4, and the two descriptions overlap. Overlap is what lets the output blend smoothly: at any temperature, two neighbouring rules share the decision.

### Step 4: one inference by hand and in code

Temperature 24 °C, humidity 60%.

```python
case = {"temp": 24, "hum": 60}
print("fuzzified:", fan.fuzzify(case))
print("rule firing strengths:", [round(s, 2) for s in fan.firing_strengths(case)])
aggregated = fan.aggregate(case)
print("fan speed, centroid:", round(fan.infer(case), 2))
print("fan speed, Sugeno with constants 20/50/80/80:", sugeno_infer(fan.firing_strengths(case), [20, 50, 80, 80]))
```

Expected output:

```text
fuzzified: {'temp': {'cool': 0.0, 'warm': 0.6, 'hot': 0.4}, 'hum': {'dry': 0.0, 'humid': 1.0}}
rule firing strengths: [0.0, 0.0, 0.6, 0.4]
fan speed, centroid: 81.43
fan speed, Sugeno with constants 20/50/80/80: 80.0
```

By hand: warm (0.6) and humid (1.0) give rule 3 a strength of min(0.6, 1.0) = 0.6; hot (0.4) gives rule 4 a strength of 0.4; the two cool/dry rules get 0. Both active rules say "fast", so the aggregated set is `fast` clipped at 0.6 (rule 3) and at 0.4 (rule 4); the pointwise maximum is `fast` clipped at 0.6, and its centre of gravity is 81.43. Sugeno, with the constant 80 for both "fast" rules, gives (0.6 × 80 + 0.4 × 80) / 1 = 80, in the same neighbourhood.

Notice that the centroid of a "fast" set is 83.3 even when `fast` fires at full strength, because a rising triangle from 50 to 100 has its centre of mass at 100 − 50/3. A Mamdani controller with centroid defuzzification can never command exactly 100%. It is a known property of the method; designers widen the output range or use other defuzzifiers (mean of maxima, Sugeno).

### Step 5: smooth versus crisp

Compare the fuzzy controller with a crisp rule base that uses hard cut-offs at the same breakpoints: slow below 15 °C, medium from 15 to 25, fast above 25 (humidity held at 60%).

```python
def crisp_fan(t):
    return 17 if t < 15 else 50 if t < 25 else 83

temps = np.arange(0, 40.5, 0.5)
fuzzy = np.array([fan.infer({"temp": t, "hum": 60}) for t in temps])
crisp = np.array([crisp_fan(t) for t in temps])
print(f"largest change between neighbouring 0.5 C steps: crisp {np.abs(np.diff(crisp)).max():.1f}, fuzzy {np.abs(np.diff(fuzzy)).max():.1f}")
print()
print("temp  crisp  fuzzy")
for t in (8, 12, 16, 20, 24, 28, 32):
    i = int(t / 0.5)
    print(f"{t:4} {crisp[i]:6} {fuzzy[i]:6.1f}")
```

Expected output:

```text
largest change between neighbouring 0.5 C steps: crisp 33.0, fuzzy 5.3

temp  crisp  fuzzy
   8     17   16.7
  12     17   33.6
  16     50   55.0
  20     50   83.3
  24     50   81.4
  28     83   82.8
  32     83   83.3
```

The crisp controller jumps by 33 and 33 percentage points at its two thresholds; the fuzzy one changes by at most about 5 points per half degree. The fuzzy output also rises earlier (at 12 °C already), because "cool" starts to fade at 10 °C, and it plateaus below 100%. It is not monotone: it dips from 83.3 at 20 °C to 81.4 at 24 °C. Rules 3 and 4 both conclude "fast", and the aggregation takes the maximum of their clipped sets, not the sum, so when the weight moves from rule 3 (strength 1.0 at 20 °C) to a mix of rules 3 and 4 (0.6 and 0.4), the clipped set is lower. This kind of artefact is why fuzzy rule bases need testing across their whole input range.

## Use it

Neither a CF engine nor a Mamdani controller is in the standard scientific libraries (the `scikit-fuzzy` package exists but is not part of this book's requirements), so the checks are against mathematics we can compute independently.

First, the certainty-factor combination for two confirming rules is exactly the probability that at least one of two independent causes occurs, which we can check by brute-force enumeration of the four on/off worlds:

```python
import itertools

def prob_at_least_one(p1, p2):
    total = 0.0
    for e1, e2 in itertools.product([True, False], repeat=2):
        weight = (p1 if e1 else 1 - p1) * (p2 if e2 else 1 - p2)
        total += weight * (e1 or e2)
    return total

for x, y in [(0.6, 0.6), (0.3, 0.9), (0.1, 0.2)]:
    print(x, y, round(combine_cf(x, y), 6), round(prob_at_least_one(x, y), 6))
```

Expected output:

```text
0.6 0.6 0.84 0.84
0.3 0.9 0.93 0.93
0.1 0.2 0.28 0.28
```

Second, the centroid. SciPy integrates the aggregated membership function adaptively and, unlike our grid sum, does not depend on a sampling resolution. We also use a closed form: the centroid of a triangular set with corners a, b, c is (a + b + c) / 3.

```python
from scipy.integrate import quad
from fuzzy_mamdani import centroid

def aggregated_mu(y, case):
    strengths = fan.firing_strengths(case)
    clipped = []
    for s, r in zip(strengths, fan.rules):
        term = speed_terms[r.consequent]
        clipped.append(min(s, float(term(y))))
    return max(clipped)

case = {"temp": 24, "hum": 60}
pts = [25, 50, 75]                     # kinks of the membership functions
num = quad(lambda y: y * aggregated_mu(y, case), 0, 100, points=pts, limit=200)[0]
den = quad(lambda y: aggregated_mu(y, case), 0, 100, points=pts, limit=200)[0]
print("grid centroid (1001 points):", round(fan.infer(case), 4), " quad centroid:", round(num / den, 4))

x = np.linspace(0, 40, 4001)
tri = triangular(5, 12, 30)(x)
print("triangle (5, 12, 30): grid", round(centroid(x, tri), 4), " closed form", round((5 + 12 + 30) / 3, 4))
```

Expected output:

```text
grid centroid (1001 points): 81.4286  quad centroid: 81.4286
triangle (5, 12, 30): grid 15.6667  closed form 15.6667
```

## Common mistakes

- **Reading certainty factors as probabilities.** A CF of 0.8 is not "80% likely". The numbers are an expert's calibrated-by-feel strengths, and the combination rule assumes independent evidence. Two rules that look at the same underlying symptom double-count it.
- **Treating fuzzy membership as probability.** μ = 0.6 for "warm" is a degree of fit, not a chance. Fuzzy values do not obey the law of the excluded middle (A or not A is below 1), and mixing the two interpretations leads to wrong arithmetic.
- **Overlapping nothing.** If neighbouring fuzzy sets do not overlap, some inputs fire no rule and the controller has no output (our `centroid` raises an error for exactly this). Make sure the terms cover the whole input range with overlap.
- **Letting the rule base grow without structure.** Rules interact: a new rule can change conclusions of old ones, and nobody can say which of 2,000 rules to blame for a wrong answer. Group rules by topic, test each against cases, and prefer fewer, well-chosen terms.
- **Using defuzzification without checking its range.** Centroid output cannot reach the ends of the output range. If the actuator needs "full speed", check what your rule base can actually produce.

## Summary

- An expert system separates knowledge (a rule base) from the inference engine, and can explain a conclusion by listing the rules that produced it.
- MYCIN-style certainty factors combine evidence by `x + y(1 − x)` for same-sign contributions and `(x + y)/(1 − min(|x|, |y|))` for opposite signs; premises use the minimum. They are a heuristic that matches probability only under independence.
- Rule bases are readable and auditable but costly to build and maintain and brittle outside their cases: the knowledge acquisition bottleneck motivates learning from data.
- A fuzzy set assigns each value a degree of membership; AND, OR and NOT are min, max and 1 − μ. Degrees are not probabilities.
- Mamdani inference: fuzzify, take the minimum over each rule's conditions, clip the consequents and take the maximum, then defuzzify by centroid. The output varies smoothly with the inputs, unlike a crisp threshold controller.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Next, search without a model of the problem: [4.9 Evolutionary algorithms](../09-evolutionary-algorithms/README.md).

## References

- Lindsay, R. K., Buchanan, B. G., Feigenbaum, E. A., Lederberg, J. (1980). *Applications of Artificial Intelligence for Organic Chemistry: The DENDRAL Project*. McGraw-Hill.
- Shortliffe, E. H., Buchanan, B. G. (1975). A model of inexact reasoning in medicine. *Mathematical Biosciences*, 23(3-4), 351-379. https://doi.org/10.1016/0025-5564(75)90047-4
- Buchanan, B. G., Shortliffe, E. H. (eds.) (1984). *Rule-Based Expert Systems: The MYCIN Experiments of the Stanford Heuristic Programming Project*. Addison-Wesley.
- Zadeh, L. A. (1965). Fuzzy sets. *Information and Control*, 8(3), 338-353. https://doi.org/10.1016/S0019-9958(65)90241-X
- Mamdani, E. H., Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller. *International Journal of Man-Machine Studies*, 7(1), 1-13. https://doi.org/10.1016/S0020-7373(75)80002-2
- Takagi, T., Sugeno, M. (1985). Fuzzy identification of systems and its applications to modeling and control. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-15(1), 116-132. https://doi.org/10.1109/TSMC.1985.6313399
- McDermott, J. (1982). R1: a rule-based configurer of computer systems. *Artificial Intelligence*, 19(1), 39-88. https://doi.org/10.1016/0004-3702(82)90021-2
- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems*. Morgan Kaufmann.
- Forgy, C. L. (1982). Rete: a fast algorithm for the many pattern/many object pattern match problem. *Artificial Intelligence*, 19(1), 17-37. https://doi.org/10.1016/0004-3702(82)90020-0
- Heckerman, D. (1986). Probabilistic interpretations for MYCIN's certainty factors. In Kanal, L. N., Lemmer, J. F. (eds.), *Uncertainty in Artificial Intelligence*, North-Holland, 167-196.
- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Chapter 13 (uncertainty) and the history in Chapter 1.
