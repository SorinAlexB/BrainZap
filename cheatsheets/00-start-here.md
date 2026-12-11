# Cheatsheet: Part 0, Start here

Setup, Python and NumPy. Everything later assumes this part.

## Key ideas
- **Core** chapters are the Fast track and never need a **Deep** chapter; the Full track reads both. Every part has a placement check and a checkpoint.
- One project, one virtual environment: `python -m venv .venv`, then activate it in every new terminal. `python -m pip install -r requirements.txt` installs the tested versions.
- Supervised learning: learn from examples with known answers (X and y), then predict answers for new examples. In scikit-learn: `model.fit(X_train, y_train)`, then `model.predict(X_test)` or `model.score(X_test, y_test)`.
- Indexes start at 0, `-1` is the last item, slices `a[i:j]` include `i` and exclude `j`. Blocks are marked by indentation after a line ending in `:`.
- A NumPy array has a shape, a dtype and a data buffer (contiguous when freshly created; slices are strided views); `reshape` re-reads the data, `.T` transposes, slicing returns views.

## Rules to remember
- Reductions take `axis=`: the named axis disappears; `keepdims=True` keeps it with size 1 for broadcasting back.
- Broadcasting compares shapes from the right; sizes must be equal or 1; `[:, None]` turns a `(n,)` array into a column.
- `def f(a, b=default, *args, key=..., **kwargs)`: positional, default, variable and keyword arguments. The scikit-learn convention: `fit` learns and returns `self`, `predict` uses what was learned, learned attributes end in `_`.
- Reproducible randomness: `rng = np.random.default_rng(seed)`. Linear algebra: `@` and `np.linalg.solve`.

## When to use what
- A list of items to loop over: `for x in collection`, with `range`, `enumerate`, `zip`; use a comprehension to build a list in one line.
- Many elements to process: vectorize (no Python loops over elements); speed-ups of 10 to 100 times or more are common.
- Lazy, one-at-a-time values: a generator (`yield`).

## Pitfalls
- Split before you train. Choose models with a validation set or cross-validation; use the test set once, at the end, to report performance. Always compare against a baseline.
- Never use a list or dict as a default argument; use `None` and create it inside the function.
- `(n,)` minus `(n, 1)` silently gives `(n, n)`: check `.shape`.
- `=` assigns and `==` compares. Read tracebacks from the bottom up; catch only the errors you expect with `try`/`except`.
- Make sure the Jupyter kernel is the `.venv` Python (`sys.executable`); `python tools/check_all.py book/00-start-here` proves the setup works.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [0.1](../book/00-start-here/01-how-to-use-this-book/README.md) | How to use this book | Core |
| [0.2](../book/00-start-here/02-setup/README.md) | Set up your machine: Python, Jupyter, git | Core |
| [0.3](../book/00-start-here/03-your-first-model/README.md) | Your first model in an hour | Core |
| [0.4](../book/00-start-here/04-python-basics/README.md) | Python basics | Core |
| [0.5](../book/00-start-here/05-python-functions-classes-modules/README.md) | Functions, classes, and modules | Core |
| [0.6](../book/00-start-here/06-numpy-essentials/README.md) | NumPy essentials | Core |

[Part README](../book/00-start-here/README.md). Core = Fast track; Deep = Full track only.

