"""Repeatable Splitting extras: key checks, whole-row hashing, repeatable sampling (chapter 15.21)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def key_hash(text: str) -> int:
    """Deterministic 63-bit non-negative integer from a string (BLAKE2b). Same on every machine and run."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big") >> 1


def split_by_key(df: pd.DataFrame, key, modulus: int = 10, train_below: int = 8, val_below: int = 9) -> pd.Series:
    """Split name per row from `key_hash(key) % modulus`: below `train_below` train, below `val_below` val, else test.

    `key` is a column name or a list of names; several columns are joined with a separator that cannot occur
    inside a value, so ("ab", "c") and ("a", "bc") stay different.
    """
    cols = [key] if isinstance(key, str) else list(key)
    text = df[cols].astype(str).agg("\x1f".join, axis=1)
    r = text.map(lambda t: key_hash(t) % modulus)
    return pd.Series(np.where(r < train_below, "train", np.where(r < val_below, "val", "test")), index=df.index)


def whole_row_split(df: pd.DataFrame, modulus: int = 10, train_below: int = 8, val_below: int = 9) -> pd.Series:
    """Hash the entire row (all columns, in order) so that exact duplicates always land in the same split."""
    tmp = df.copy()
    tmp["__row"] = df.astype(str).agg("\x1f".join, axis=1)
    return split_by_key(tmp, "__row", modulus, train_below, val_below)


def check_split_key(df: pd.DataFrame, key: str, label: str, modulus: int, features: list[str] | None = None,
                    splits: pd.Series | None = None) -> dict:
    """Sanity checks before trusting a hashed split.

    - distinct: number of distinct key values; should be at least 3 times the modulus, or buckets are lumpy;
    - key_in_features: True if the key column is also a model input (it must not be);
    - ks: two-sample Kolmogorov-Smirnov statistic of the label between each pair of splits (small = similar).
    """
    splits = split_by_key(df, key, modulus) if splits is None else splits
    names = [s for s in ("train", "val", "test") if (splits == s).any()]
    ks = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ks[f"{a}-{b}"] = float(ks_2samp(df.loc[splits == a, label], df.loc[splits == b, label]).statistic)
    n = int(df[key].nunique())
    return {"distinct": n, "enough_distinct": n >= 3 * modulus,
            "key_in_features": bool(features and key in features), "ks": ks}


def naive_sample_then_split(ids: list[str]) -> tuple[list[str], list[str]]:
    """The bug: keep 1 row in 70 (h % 70 == 0), then call it train when h % 10 < 8. Every row that passes
    the first test has h % 10 == 0, so every one is train."""
    kept = [i for i in ids if key_hash(i) % 70 == 0]
    train = [i for i in kept if key_hash(i) % 10 < 8]
    return kept, train


def repeatable_sample_split(ids: list[str]) -> tuple[list[str], list[str]]:
    """Correct version: one modulus. h % 700 in {0, 70, ..., 630} means 'sampled' (1 in 70); h % 700 < 560 means
    train, which is 8 of those 10 residues (80%)."""
    kept = [i for i in ids if key_hash(i) % 70 == 0]
    train = [i for i in kept if key_hash(i) % 700 < 560]
    return kept, train
