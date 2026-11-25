# Exercises: 0.4 Python basics

Solutions are in [`solutions/python_basics_solutions.py`](solutions/python_basics_solutions.py) and are checked by the tests. Write each function in your own file first, try it on a few inputs, and only then compare.

1. **Easy: predict, then run.** Without running anything, write down what each line prints. Then check.
   (a) `print(17 // 5, 17 % 5, -17 // 5)` (b) `print("data"[1:3], "data"[-2:])` (c) `print([1, 2, 3] * 2, len("a b"))` (d) `x = [1, 2]; y = x; y.append(3); print(x)` (e) `print(3 == 3.0, "3" == 3)`
2. **Easy: temperatures.** Write `to_fahrenheit(celsius)` using F = C × 9/5 + 32, and `hot_days(temps, threshold)` that returns how many values in a list are strictly above `threshold`. Then print each value of `[18.5, 22.0, 31.2, 29.9, 35.0]` in both units with one decimal.
3. **Easy: FizzBuzz.** Write `fizzbuzz(n)` that returns a list of strings for 1 to `n`: `"Fizz"` for multiples of 3, `"Buzz"` for multiples of 5, `"FizzBuzz"` for multiples of both, and the number itself (as a string) otherwise.
4. **Medium: remove duplicates, keep the order.** Write `dedupe(items)` that returns a new list with each value only at its first appearance: `dedupe([3, 1, 3, 2, 1])` is `[3, 1, 2]`. Why does `list(set(items))` not solve this?
5. **Medium: running statistics.** Write `running_mean(xs)` that returns a list whose item `i` is the mean of `xs[0]` to `xs[i]`. Use one loop and one running total, not a nested loop.
6. **Hard: matrices as lists of lists.** A table of numbers can be stored as a list of rows, for example `[[1, 2], [3, 4]]`. Write `transpose(m)` (rows become columns) and `matmul(a, b)`, where entry `[i][j]` of the result is the sum over `k` of `a[i][k] * b[k][j]`. Raise `ValueError` if the inner sizes do not match. You will meet this operation everywhere from [2.3](../../02-math-foundations/03-matrices-and-linear-maps/README.md) on, and NumPy does it in one symbol, `@`, in [0.6](../06-numpy-essentials/README.md).
