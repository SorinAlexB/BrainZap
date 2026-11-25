# Exercises: 5.1 pandas essentials

Solutions are in [`solutions/pandas_essentials_solutions.py`](solutions/pandas_essentials_solutions.py) and are checked by the tests. Use the two files in [`data/`](data/). Try each one before you look.

1. **Easy: alignment.** Predict, without running it, the result of `pd.Series([1, 2, 3], index=[0, 1, 2]) + pd.Series([1, 2, 3], index=[1, 2, 3])`. Then explain how to get the position-by-position sum `[2, 4, 6]` instead.
2. **Easy: group summaries.** Write `product_summary(orders)` that returns a DataFrame indexed by product with two columns: `mean_quantity` (average quantity per order) and `customers` (number of distinct customers who bought it).
3. **Medium: revenue share by city.** Write `revenue_share_by_city(orders, customers)` that returns a Series indexed by city with each city's share of total revenue (quantity × unit_price). Orders whose customer is unknown count under the city `"unknown"`. The shares must sum to 1.
4. **Medium: outer join from scratch.** Write `outer_join(left, right, on)` for lists of dicts (like `hash_join` in [`src/pandas_from_scratch.py`](src/pandas_from_scratch.py)): every left row with its matches, unmatched left rows with `None` for the right columns, and unmatched right rows with `None` for the left columns. Check its row count and keys against `pd.merge(..., how="outer")`.
5. **Hard: a feature without leakage.** For a model that predicts something about each order at the moment it is placed, you may only use information from earlier orders. Write `prior_spend(orders)` that adds a column `prior_spend`: the total revenue of the same customer's earlier orders (by `date`, then `order_id`), 0 for a first order. Use `groupby` and `cumsum`, no Python loop over rows, and do not modify the input DataFrame.
