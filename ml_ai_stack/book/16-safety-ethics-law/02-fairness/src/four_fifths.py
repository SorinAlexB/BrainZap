"""The four-fifths rule as arithmetic: what hiring mix does it allow? (chapter 16.2, step 5b)"""
from __future__ import annotations


def selection_rate(selected: int, applicants: int) -> float:
    return selected / applicants


def impact_ratio(h_min: int, n_min: int, h_maj: int, n_maj: int) -> float:
    """Lowest group selection rate divided by the highest."""
    r = [selection_rate(h_min, n_min), selection_rate(h_maj, n_maj)]
    return min(r) / max(r)


def passes_four_fifths(h_min: int, n_min: int, h_maj: int, n_maj: int, threshold: float = 0.8) -> bool:
    return impact_ratio(h_min, n_min, h_maj, n_maj) >= threshold


def max_majority_hires(hires: int, n_maj: int, n_min: int, threshold: float = 0.8) -> int:
    """With `hires` places to fill from `n_maj` majority and `n_min` minority applicants, the most places that can go to the
    majority group while the minority selection rate stays at least `threshold` times the majority rate. Found by scanning
    whole numbers, so it is exact for integers (the rule is a ratio of rates, not of counts)."""
    best = -1
    for h_maj in range(0, min(hires, n_maj) + 1):
        h_min = hires - h_maj
        if h_min > n_min:
            continue
        if h_maj == 0 or (h_min / n_min) >= threshold * (h_maj / n_maj):
            best = h_maj
    return best
