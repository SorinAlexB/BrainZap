"""Chapter 5.2: a deliberately messy customer table and the functions that clean it.

`make_customers` returns the true table and a messy copy of it, so every cleaning
step can be checked against the truth.
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

FIRST = ["ana", "ben", "chen", "dara", "eli", "farah", "goran", "hana", "ivo", "jun",
         "kofi", "lea", "marta", "nuno", "olga", "pia", "rui", "sara", "tomas", "uma"]
LAST = ["silva", "costa", "garcia", "lopez", "martin", "dubois", "novak", "santos", "ruiz", "moreau"]

COUNTRY_ALIASES = {
    "PT": ["PT", "pt", "Portugal", "portugal ", "PRT"],
    "ES": ["ES", "es", "Spain", " spain", "España"],
    "FR": ["FR", "fr", "France", "FRANCE", "FRA"],
}
CHURN_ALIASES = {True: ["yes", "Y", "1", "True", "TRUE"], False: ["no", "N", "0", "False", "false"]}
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "unknown", "?", "-"}


def make_customers(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (truth, messy). truth has one clean row per customer; messy is what a CSV export gave us."""
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1)
    first = rng.choice(FIRST, n)
    last = rng.choice(LAST, n)
    names = [f"{f.title()} {l.title()}" for f, l in zip(first, last)]
    emails = [f"{f}.{l}{i}@example.com" for f, l, i in zip(first, last, ids)]
    country = rng.choice(["PT", "ES", "FR"], n, p=[0.5, 0.3, 0.2])
    start = date(2022, 1, 1)
    signup = [start + timedelta(days=int(d)) for d in rng.integers(0, 730, n)]
    age = np.clip(rng.normal(38, 11, n).round(), 18, 80).astype(int)
    income = np.round(np.exp(rng.normal(10.4, 0.45, n)), -2)     # log-normal, rounded to 100s
    plan = rng.choice(["basic", "pro", "premium"], n, p=[0.6, 0.3, 0.1])
    churned = rng.random(n) < 0.25
    truth = pd.DataFrame({
        "customer_id": ids, "name": names, "email": emails, "country": country,
        "signup_date": pd.to_datetime(signup), "age": age.astype(float), "income": income,
        "plan": plan, "churned": churned,
    })

    def messy_name(s: str) -> str:
        style = rng.integers(0, 4)
        s = [s, s.upper(), s.lower(), f"  {s} "][style]
        return s

    def messy_date(d: date) -> str:
        return [d.isoformat(), d.strftime("%Y/%m/%d"), d.strftime("%d %b %Y")][rng.integers(0, 3)]

    def messy_money(x: float) -> str:
        return [f"${x:,.2f}", f"{x:.0f}", f"{x:,.0f} EUR"][rng.integers(0, 3)]

    order = rng.permutation(n)
    age_missing, age_sentinel, age_typo = set(order[:8]), set(order[8:12]), set(order[12:15])
    rows = []
    for i in range(n):
        a = str(int(age[i]))
        if i in age_missing:
            a = rng.choice(["", "unknown", "N/A"])            # missing, written three ways
        elif i in age_sentinel:
            a = "-1"                                          # sentinel meaning "not given"
        elif i in age_typo:
            a = str(int(age[i]) + 200)                        # typing error: impossible age
        # Income is missing more often for high earners: missing not at random.
        p_missing = 0.05 + 0.35 * (income[i] > np.quantile(income, 0.8))
        inc = "" if rng.random() < p_missing else messy_money(income[i])
        rows.append({
            "customer_id": str(ids[i]),
            "name": messy_name(names[i]),
            "email": "" if rng.random() < 0.03 else (emails[i].upper() if rng.random() < 0.2 else emails[i]),
            "country": rng.choice(COUNTRY_ALIASES[country[i]]),
            "signup_date": messy_date(signup[i]),
            "age": a,
            "income": inc,
            "plan": rng.choice([plan[i], plan[i].upper(), plan[i].title() + " "]),
            "churned": rng.choice(CHURN_ALIASES[bool(churned[i])]),
        })
    messy = pd.DataFrame(rows)
    dup_idx = rng.choice(n, size=n // 20, replace=False)       # 5% of customers exported twice
    dups = messy.iloc[dup_idx].copy()
    dups["name"] = dups["name"].str.upper()
    dups["email"] = dups["email"].str.upper()
    messy = pd.concat([messy, dups], ignore_index=True)
    messy = messy.sample(frac=1, random_state=seed).reset_index(drop=True)
    return truth, messy


# ---------- value-level cleaners, written from scratch ----------

def is_missing_token(s: object) -> bool:
    """True for None, NaN, and the strings people type to mean "no value"."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return True
    return str(s).strip().lower() in MISSING_TOKENS


def normalize_text(s: object) -> str | None:
    """Trim, collapse inner whitespace, lower-case. Missing tokens become None."""
    if is_missing_token(s):
        return None
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def parse_money(s: object) -> float | None:
    """'$45,000.00', '45000', '45,000 EUR' -> 45000.0; missing tokens -> None."""
    if is_missing_token(s):
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", str(s))               # drop currency signs, commas, letters
    return float(cleaned) if cleaned not in ("", "-", ".") else None


DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d %b %Y")


def parse_date(s: object, formats: tuple[str, ...] = DATE_FORMATS) -> date | None:
    """Try each known format in turn; None if the value is missing or matches none."""
    if is_missing_token(s):
        return None
    for fmt in formats:
        try:
            return datetime.strptime(str(s).strip(), fmt).date()
        except ValueError:
            continue
    return None


def standardize(s: object, mapping: dict[str, str]) -> str | None:
    """Map a messy category to its canonical code via a lookup on the normalized text."""
    key = normalize_text(s)
    return None if key is None else mapping.get(key)


def parse_bool(s: object) -> bool | None:
    """'yes'/'Y'/'1'/'true' -> True, 'no'/'N'/'0'/'false' -> False, else None."""
    key = normalize_text(s)
    if key in ("yes", "y", "1", "true", "t"):
        return True
    if key in ("no", "n", "0", "false", "f"):
        return False
    return None


# ---------- column-level checks ----------

def iqr_bounds(x: np.ndarray, k: float = 1.5) -> tuple[float, float]:
    """Tukey's fences: [Q1 - k*IQR, Q3 + k*IQR], ignoring NaN."""
    q1, q3 = np.nanpercentile(x, [25, 75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def modified_z(x: np.ndarray) -> np.ndarray:
    """Iglewicz-Hoaglin modified z-score 0.6745 * (x - median) / MAD, ignoring NaN."""
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return 0.6745 * (x - med) / mad


class MedianImputer:
    """Fill NaN with the median learned on the training data only (fit, then transform)."""

    def fit(self, x: np.ndarray) -> "MedianImputer":
        self.median_ = float(np.nanmedian(np.asarray(x, dtype=float)))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.where(np.isnan(x), self.median_, x)


# ---------- the whole pipeline ----------

COUNTRY_MAP = {"pt": "PT", "portugal": "PT", "prt": "PT",
               "es": "ES", "spain": "ES", "españa": "ES",
               "fr": "FR", "france": "FR", "fra": "FR"}


def clean_customers(messy: pd.DataFrame) -> pd.DataFrame:
    """Turn the messy export into one typed row per customer. Never modifies `messy`."""
    df = pd.DataFrame({
        "customer_id": pd.to_numeric(messy["customer_id"], errors="coerce").astype("Int64"),
        "name": messy["name"].map(normalize_text).str.title(),
        "email": messy["email"].map(normalize_text),
        "country": messy["country"].map(lambda s: standardize(s, COUNTRY_MAP)),
        "signup_date": pd.to_datetime(messy["signup_date"].map(parse_date)),
        "age": pd.to_numeric(messy["age"].map(lambda s: None if is_missing_token(s) else s), errors="coerce"),
        "income": messy["income"].map(parse_money).astype(float),
        "plan": messy["plan"].map(normalize_text),
        "churned": messy["churned"].map(parse_bool).astype("boolean"),
    })
    # Domain rules: -1 is a sentinel, and nobody is younger than 0 or older than 120.
    df["age"] = df["age"].where(df["age"].between(0, 120))
    # One row per customer; after normalization the duplicates are identical.
    df = df.drop_duplicates(subset="customer_id", keep="first")
    return df.sort_values("customer_id").reset_index(drop=True)


# ---------- neighbour-based imputation, written from scratch ----------

def nan_euclidean(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance on the columns observed in both rows, scaled up to all columns.

    d = sqrt(n_features / n_shared * sum over shared columns of (a - b)^2).
    Returns NaN when the rows share no observed column.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    shared = ~(np.isnan(a) | np.isnan(b))
    if not shared.any():
        return float("nan")
    return float(np.sqrt(len(a) / shared.sum() * np.sum((a[shared] - b[shared]) ** 2)))


def knn_impute(X: np.ndarray, k: int = 5) -> np.ndarray:
    """Fill each NaN with the mean of that column over the k nearest rows that have it observed.

    "Nearest" uses nan_euclidean over the columns both rows have. Donor values are always the
    original observed ones, never values filled in by this function.
    """
    X = np.asarray(X, dtype=float)
    out = X.copy()
    n, d = X.shape
    dist = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            dist[i, j] = dist[j, i] = nan_euclidean(X[i], X[j])
    for i, j in zip(*np.where(np.isnan(X))):
        donors = np.where(~np.isnan(X[:, j]) & ~np.isnan(dist[i]))[0]
        donors = donors[donors != i]
        if len(donors) == 0:
            out[i, j] = np.nanmean(X[:, j])
            continue
        order = donors[np.argsort(dist[i, donors], kind="stable")][:k]
        out[i, j] = X[order, j].mean()
    return out
