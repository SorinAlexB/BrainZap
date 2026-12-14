# 0.4 Python basics

> Track: **Core** · Time: ~90 min · Prerequisites: [0.2 Set up your machine](../02-setup/README.md)
>
> You will be able to: write and run short Python programs using numbers, strings, lists, dictionaries, conditions and loops; read an error message and find the line that caused it; and summarize a dataset with your own code and with the standard library.

**Origin.** Python was created by Guido van Rossum at CWI, the Dutch national research institute for mathematics and computer science, as a successor to a teaching language called ABC; the first public release, version 0.9.0, appeared in February 1991 ([Python Software Foundation, History and License](#references)). The name comes from the comedy series *Monty Python's Flying Circus*, not the snake ([Python FAQ](#references)).

## Why this matters

Almost every machine-learning tool you will use, from scikit-learn and pandas to PyTorch and the libraries that run large language models, is used from Python. When a training script crashes at 2 a.m. with `IndexError: list index out of range`, or a metric is silently wrong because `5 / 2` and `5 // 2` differ, the problem is basic Python, not machine learning. An hour on the basics now saves many hours of confusion later.

## Intuition

A program is a list of instructions that the computer runs **from top to bottom**, one line at a time. Most lines do one of three things:

- **compute a value**: `3 * 4`, `"hello".upper()`, `len(scores)`
- **give a value a name**, so you can use it later: `total = 3 * 4`
- **decide or repeat**: run some lines only *if* something is true, or *for* each item in a collection

Everything below is one of these three ideas in a different costume. You will learn by predicting and running: before you run each block, guess what it prints.

## The idea, precisely

- A **value** is a piece of data: `42`, `3.5`, `"cat"`, `True`. Every value has a **type**: `int` (whole number), `float` (number with a fractional part), `str` (text, a *string* of characters), `bool` (`True` or `False`), `None` (Python's value for "nothing here", of type `NoneType`), and collection types such as `list` and `dict`.
- An **expression** is code that produces a value: `2 + 3`, `x > 0`, `name.upper()`.
- A **variable** is a name that refers to a value. `x = 5` makes the name `x` refer to the value 5. `=` means "make this name refer to", not "is equal to"; equality is tested with `==`.
- A **statement** is a complete instruction: an assignment, an `if`, a `for` loop, a function call on its own line.
- A **block** is a group of statements that belong together, for example the body of a loop. Python marks blocks by **indentation**: the lines of a block start further right than the line that opens it, which ends with a colon `:`. By convention (PEP 8) that is four spaces; whatever you choose, be consistent inside a block.
- A **function** is a named piece of code you call with parentheses: `print("hi")`, `len([1, 2, 3])`. You will write your own in this chapter and learn them properly in [0.5](../05-python-functions-classes-modules/README.md).
- Text after `#` on a line is a **comment**, ignored by Python and written for humans.

## Build it

Type the blocks yourself rather than copying them; you will make small mistakes, and fixing them is part of learning. In Jupyter, run a cell with Shift+Enter. In a terminal, put code in a file such as `try.py` and run `python try.py`.

### Step 1: numbers and arithmetic

```python
print(7 + 3, 7 - 3, 7 * 3)
print(7 / 2)     # true division: always a float
print(7 // 2)    # floor division: rounds down to a whole number
print(7 % 2)     # remainder ("modulo"): 7 = 3*2 + 1
print(2 ** 10)   # power
print(-7 // 2, -7 % 2)
print(2 + 3 * 4, (2 + 3) * 4)
```

Expected output:

```text
10 4 21
3.5
3
1
1024
-4 1
14 20
```
`print` shows values, separated by spaces. Note `-7 // 2` is `-4`: floor division rounds *down*, towards minus infinity, not towards zero, and `%` is defined so that `(a // b) * b + a % b == a` always holds. Multiplication happens before addition, as in school math; use parentheses when in doubt.

Integers in Python have no size limit. Floats are stored in binary with about 16 significant decimal digits, so some decimals are not exact:

```python
print(2 ** 100)
print(0.1 + 0.2)
print(0.1 + 0.2 == 0.3)
print(round(0.1 + 0.2, 10) == 0.3)
print(type(7), type(7.0), type(7 / 7))
```

Expected output:

```text
1267650600228229401496703205376
0.30000000000000004
False
True
<class 'int'> <class 'float'> <class 'float'>
```
`0.1` has no exact binary representation, just as 1/3 has no exact decimal one. Never test floats with `==`; compare with a tolerance (`abs(a - b) < 1e-9`, or `math.isclose`). [1.7 Floating point and numerical precision](../../01-cs-foundations/07-floating-point/README.md) explains why.

### Step 2: variables

```python
price = 4.5
quantity = 3
total = price * quantity
print(total)

quantity = quantity + 1   # read the old value, add 1, store the result
quantity += 1             # the same thing, shorter
print(quantity, total)
```

Expected output:

```text
13.5
5 13.5
```
`total` is still 13.5: it was computed once, from the values at that moment, and does not update when `quantity` changes. A variable name may contain letters, digits and underscores, must not start with a digit, and is case-sensitive (`Total` and `total` are different). By convention Python names use `lower_case_with_underscores`.

### Step 3: strings

```python
name = "Ada Lovelace"
print(len(name))               # number of characters, including the space
print(name.upper(), name.lower())
print(name[0], name[4], name[-1])   # indexing starts at 0; -1 is the last
print(name[0:3], name[4:])          # slices: start up to, not including, end
print(name.split(" "))
print("  padded  ".strip() + "!")
year = 1843
print(f"{name} published her notes in {year}, {2026 - year} years before 2026.")
```

Expected output:

```text
12
ADA LOVELACE ada lovelace
A L e
Ada Lovelace
['Ada', 'Lovelace']
padded!
Ada Lovelace published her notes in 1843, 183 years before 2026.
```
Three ideas to remember from this block:

- **Indexes start at 0.** The first character is `name[0]`, the last is `name[len(name) - 1]`, which can also be written `name[-1]`.
- **Slices are half-open.** `name[0:3]` takes positions 0, 1 and 2, not 3. So `s[a:b]` has `b - a` characters, and `s[:k] + s[k:] == s` for any `k`.
- **f-strings** (a string with `f` before the quote) insert the value of any expression inside `{}`. `{x:.2f}` formats a float with 2 decimals; you will see this all over the book.

Strings cannot be changed in place; methods like `.upper()` return a *new* string.

### Step 4: booleans and decisions

```python
temperature = 23
print(temperature > 25, temperature == 23, temperature != 23)
print(10 <= temperature < 30)            # chained comparison
print(temperature > 25 or temperature < 0, not temperature > 25)

if temperature > 25:
    print("hot")
elif temperature > 15:
    print("mild")
else:
    print("cold")
```

Expected output:

```text
False True False
True
False True
mild
```
Python checks the conditions of an `if`/`elif`/`else` chain from the top and runs the block of the **first** one that is true, then skips the rest. That is why `23` prints "mild" only, although `23 > 15` and the `else` would also "apply".

Indentation is not decoration. The indented lines *are* the block:

```python
x = -5
if x > 0:
    print("positive")
    print("this line is inside the if")
print("this line always runs")
```

Expected output:

```text
this line always runs
```
### Step 5: lists

A **list** holds values in order. It is the workhorse collection.

```python
scores = [72, 95, 88, 61]
print(len(scores), scores[0], scores[-1], scores[1:3])
scores.append(79)            # add to the end
scores[0] = 75               # replace an item
print(scores)
print(88 in scores, 100 in scores)
print(sorted(scores), scores)   # sorted() returns a new list
scores.sort()                   # .sort() changes the list itself
print(scores)
print(sum(scores), min(scores), max(scores))
```

Expected output:

```text
4 72 61 [95, 88]
[75, 95, 88, 61, 79]
True False
[61, 75, 79, 88, 95] [75, 95, 88, 61, 79]
[61, 75, 79, 88, 95]
398 61 95
```
Multiplying a list or a string by an integer repeats it:

```python
print([0] * 3, "ab" * 2)
```

Expected output:

```text
[0, 0, 0] abab
```

Lists can be changed in place (they are **mutable**), which brings the most common surprise in Python. Assignment never copies; it gives a second name to the *same* list:

```python
a = [1, 2, 3]
b = a          # b and a are two names for one list
b.append(4)
print(a)

c = a.copy()   # a new, separate list
c.append(5)
print(a, c)
```

Expected output:

```text
[1, 2, 3, 4]
[1, 2, 3, 4] [1, 2, 3, 4, 5]
```
```mermaid
flowchart LR
    a((a)) --> L["list object: 1, 2, 3, 4"]
    b((b)) --> L
    c((c)) --> M["another list object: 1, 2, 3, 4, 5"]
```

### Step 6: loops

A `for` loop runs its block once for each item of a collection:

```python
for s in [72, 95, 88]:
    print("score", s)

for i in range(3):            # 0, 1, 2: range(n) stops before n
    print("i =", i)

print(list(range(2, 10, 3)))  # start 2, stop before 10, step 3

names = ["Ana", "Ben", "Chen"]
for i, n in enumerate(names):          # position and item together
    print(i, n)
for n, s in zip(names, [72, 95, 88]):  # walk two lists side by side
    print(f"{n}: {s}")
```

Expected output:

```text
score 72
score 95
score 88
i = 0
i = 1
i = 2
[2, 5, 8]
0 Ana
1 Ben
2 Chen
Ana: 72
Ben: 95
Chen: 88
```
The pattern you will write a thousand times: start an accumulator, update it in a loop.

```python
total = 0
count_passed = 0
for s in [72, 95, 88, 61, 45]:
    total += s
    if s >= 60:
        count_passed += 1
print(total, count_passed)
```

Expected output:

```text
361 4
```
A `while` loop repeats as long as a condition is true. Use it when you do not know in advance how many steps you need:

```python
balance = 1000.0
years = 0
while balance < 2000:
    balance *= 1.07      # 7% interest per year
    years += 1
print(years, round(balance, 2))

for n in range(10):
    if n == 2:
        continue         # skip the rest of this round
    if n == 5:
        break            # leave the loop completely
    print(n, end=" ")
print()
```

Expected output:

```text
11 2104.85
0 1 3 4 
```
At 7% a year, money doubles in 11 years. (`end=" "` tells `print` to end with a space instead of a new line.) A `while` loop whose condition never becomes false runs forever; in Jupyter, stop it with the stop button, in a terminal with Ctrl+C.

### Step 7: dictionaries, tuples and sets

A **dictionary** (`dict`) maps **keys** to **values**, like a word to its definition. Looking up a key is fast no matter how large the dictionary is (on average; [1.1](../../01-cs-foundations/01-complexity-and-big-o/README.md) explains why that matters).

```python
ages = {"Ana": 31, "Ben": 27}
ages["Chen"] = 35            # add a key
ages["Ana"] = 32             # change a value
print(ages)
print(ages["Ben"], len(ages), "Ben" in ages)
print(ages.get("Dora"), ages.get("Dora", 0))   # .get returns a default for a missing key
for name, age in ages.items():
    print(name, age)
```

Expected output:

```text
{'Ana': 32, 'Ben': 27, 'Chen': 35}
27 3 True
None 0
Ana 32
Ben 27
Chen 35
```
Dictionaries keep keys in the order they were first inserted (guaranteed since Python 3.7). Writing `ages["Dora"]` for a missing key raises a `KeyError`; `.get` avoids it. Counting things is the classic use:

```python
counts = {}
for fruit in ["apple", "pear", "apple", "fig", "apple", "pear"]:
    counts[fruit] = counts.get(fruit, 0) + 1
print(counts)
```

Expected output:

```text
{'apple': 3, 'pear': 2, 'fig': 1}
```
A **tuple** is like a list that cannot change, written with parentheses. Python uses tuples to pass several values around together, and **unpacking** takes them apart. A **set** holds unique values without order and answers `in` quickly.

```python
point = (3, 4)
x, y = point                 # unpacking
print(x, y, point[0])
x, y = y, x                  # swap two variables
print(x, y)

ids = {3, 1, 4, 1, 5, 9, 2, 6, 5}
print(len(ids), 4 in ids, sorted(ids))
print({1, 2, 3} & {2, 3, 4}, {1, 2} | {5})
```

Expected output:

```text
3 4 3
4 3
7 True [1, 2, 3, 4, 5, 6, 9]
{2, 3} {1, 2, 5}
```
Duplicates in a set collapse: nine numbers written, seven kept. `&` is intersection, `|` is union.

### Step 8: comprehensions

A **list comprehension** builds a list from a loop in one line. Read it left to right as "the value, for each item, if a condition":

```python
scores = [72, 95, 88, 61, 45]
curved = [s + 5 for s in scores]
passed = [s for s in scores if s >= 60]
squares = {n: n * n for n in range(5)}     # a dict comprehension
print(curved, passed, squares)
```

Expected output:

```text
[77, 100, 93, 66, 50] [72, 95, 88, 61] {0: 0, 1: 1, 2: 4, 3: 9, 4: 16}
```
`[s + 5 for s in scores]` does exactly what this loop does, in one readable line:

```python
curved = []
for s in scores:
    curved.append(s + 5)
```

### Step 9: errors, and how to read them

Errors are normal. Python stops and prints a **traceback**: where it was, and what went wrong. For example, running `scores = [72, 95]` and then `print(scores[2])` prints:

```text
Traceback (most recent call last):
  File "try.py", line 2, in <module>
    print(scores[2])
          ~~~~~~^^^
IndexError: list index out of range
```

Read it **from the bottom up**. The last line names the error type (`IndexError`) and the reason. The lines above it show the file, the line number and the code that failed. Here the list has 2 items, at indexes 0 and 1, so index 2 does not exist. The most common types:

| Error | Typical cause |
| --- | --- |
| `SyntaxError` | a typo in the code itself: missing `:`, `)`, or quote |
| `IndentationError` | a block that is not indented consistently |
| `NameError` | using a name that was never assigned (often a typo) |
| `TypeError` | an operation on the wrong type, like `"3" + 4` |
| `IndexError` | a list index past the end |
| `KeyError` | a missing dictionary key |
| `ValueError` | right type, wrong value, like `int("abc")` |
| `ZeroDivisionError` | dividing by zero |

When you expect an error and know what to do about it, catch it with `try`/`except`:

```python
for text in ["42", "3.5", "abc"]:
    try:
        number = int(text)
        print(text, "->", number)
    except ValueError as err:
        print(text, "-> not a whole number:", err)

print(int("42") + 1, "42" + "1", str(42) + "1", float("3.5"))
```

Expected output:

```text
42 -> 42
3.5 -> not a whole number: invalid literal for int() with base 10: '3.5'
abc -> not a whole number: invalid literal for int() with base 10: 'abc'
43 421 421 3.5
```
Catch only the errors you expect. A bare `except:` that silences everything also hides real bugs.

### Step 10: put it together

Now a real, small program: summarize a class's exam scores. It needs one more tool, **defining your own function** with `def`. A function takes inputs (*parameters*), runs its block, and hands back a result with `return`:

```python
def letter_grade(score):
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    else:
        return "F"

print(letter_grade(95), letter_grade(61), letter_grade(12))
```

Expected output:

```text
A D F
```
[`src/python_basics.py`](src/python_basics.py) contains this function and a few more built from exactly the pieces above: `mean`, `median`, `summarize_scores`, `word_counts` and `top_words`. Open the file and read each one before running the next block. `import` loads them; [0.5](../05-python-functions-classes-modules/README.md) explains how importing works.

```python
from python_basics import mean, median, summarize_scores

scores = {"Ana": 92, "Ben": 78, "Chen": 85, "Dora": 61, "Eli": 55, "Fay": 88}
print(mean([1, 2, 3, 4]), median([5, 1, 3]), median([5, 1, 3, 2]))
summary = summarize_scores(scores)
for key, value in summary.items():
    print(f"{key:>7}: {value}")
```

Expected output:

```text
2.5 3 2.5
   mean: 76.5
 median: 81.5
   best: Ana
  worst: Eli
 grades: {'A': 1, 'C': 1, 'B': 2, 'D': 1, 'F': 1}
```
`median` sorts the values and takes the middle one, or the mean of the middle two when the count is even; [3.4](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md) and [5.3](../../05-data-science/03-exploratory-data-analysis/README.md) explain when to prefer it over the mean. And word counting, the first step of the language models of [Part 12](../../12-llms/01-language-modeling/README.md):

```python
from python_basics import word_counts, top_words

text = """The cat sat on the mat. The dog sat on the log.
The cat saw the dog, and the dog saw the cat!"""
counts = word_counts(text)
print(len(counts), "different words")
print(top_words(counts, 4))
```

Expected output:

```text
9 different words
[('the', 8), ('cat', 3), ('dog', 3), ('on', 2)]
```
## Use it

Python's **standard library** (the modules that come with every Python installation) already has most of these. Use them in real work; they are tested and fast. Here they agree with ours:

```python
import statistics
from collections import Counter

values = list(scores.values())
print(statistics.mean(values) == mean(values), statistics.median(values) == median(values))

counter = Counter(w.strip(".,;:!?\"'()") for w in text.lower().split())
print(counter.most_common(4))
print(dict(counter) == counts)
```

Expected output:

```text
True True
[('the', 8), ('cat', 3), ('dog', 3), ('sat', 2)]
True
```
`Counter.most_common` breaks ties by first appearance rather than alphabetically, so the order of tied words can differ from ours; the counts are identical. Other built-ins worth knowing now: `abs`, `round`, `sum`, `min`, `max`, `sorted`, `len`, `range`, `enumerate`, `zip`, `any`, `all`, `isinstance`, and `help(x)`, which prints the documentation of almost anything.

## Common mistakes

- **`=` versus `==`.** `x = 3` assigns; `x == 3` asks a question. `if x = 3:` is a `SyntaxError`.
- **Off-by-one.** Indexes start at 0, `range(n)` stops at `n - 1`, and `s[a:b]` excludes `b`. When a loop runs one time too many or too few, check these first.
- **`/` versus `//`.** `7 / 2` is `3.5`; `7 // 2` is `3`. Use `//` when you need a whole number, for example an index: `items[len(items) // 2]`.
- **Accidental aliasing.** `b = a` does not copy a list. Changes through `b` show up in `a`. Use `a.copy()` (or `list(a)`) when you need a separate list.
- **Changing a list while looping over it.** Removing items from the list you are iterating skips elements. Build a new list instead, for example with a comprehension.
- **Comparing floats with `==`.** `0.1 + 0.2 == 0.3` is `False`. Use `math.isclose` or a tolerance.

## Summary

- Values have types (`int`, `float`, `str`, `bool`, `list`, `dict`, `tuple`, `set`); variables are names that refer to values; `=` assigns and `==` compares.
- Indexes start at 0, `-1` is the last item, slices `a[i:j]` include `i` and exclude `j`.
- Blocks are marked by indentation after a line ending in `:`; `if`/`elif`/`else` runs the first true branch only.
- `for x in collection` repeats for each item; `range`, `enumerate` and `zip` cover most loops; comprehensions build lists in one line.
- Read tracebacks from the bottom up; catch only the errors you expect with `try`/`except`.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- van Rossum, G., Warsaw, B., Coghlan, N. (2001). PEP 8: Style Guide for Python Code. https://peps.python.org/pep-0008/
- Python Software Foundation. The Python Tutorial, sections 3 to 5 and 8. https://docs.python.org/3/tutorial/
- Python Software Foundation. History and License. https://docs.python.org/3/license.html
- Python Software Foundation. General Python FAQ, "Why is it called Python?". https://docs.python.org/3/faq/general.html
- Python Software Foundation. Built-in Types (numeric types, sequences, `dict`, `set`). https://docs.python.org/3/library/stdtypes.html
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 2.3, "Lab: Introduction to Python".
