import math
import random
from collections import Counter

import numpy as np
import pytest

from autocomplete_trie import Trie, sample_query_log
from case_studies_solutions import (KeyedTokenBuckets, SnowflakeIds, best_threshold, code_length,
                                    counter_overshoot, counter_overshoot_bound, parse_snowflake)
from news_feed import FeedService, invert, make_follow_graph, simulate
from rate_limiters import (FixedWindow, SlidingWindowCounter, SlidingWindowLog, TokenBucket,
                           max_in_any_window)
from url_shortener import (CounterShortener, HashShortener, base62_decode, base62_encode,
                           collision_probability, shortener_estimate)


# ---------- URL shortener ----------

def test_base62_roundtrip_and_known_values():
    rng = random.Random(0)
    for n in [0, 1, 61, 62, 125, 62**7 - 1] + [rng.randrange(2**63) for _ in range(500)]:
        assert base62_decode(base62_encode(n)) == n
    assert base62_encode(61) == "Z" and base62_encode(62) == "10"
    assert len(base62_encode(62**6)) == 7 and len(base62_encode(62**7 - 1)) == 7
    with pytest.raises(ValueError):
        base62_encode(-1)


def test_counter_shortener_unique_and_idempotent():
    s = CounterShortener(start=62**6)
    codes = [s.shorten(f"u{i}") for i in range(1000)]
    assert len(set(codes)) == 1000
    assert s.shorten("u7") == codes[7]
    assert s.resolve(codes[42]) == "u42" and s.resolve("nope") is None


def test_hash_shortener_resolves_every_collision():
    s = HashShortener(length=2)          # 3,844 codes: collisions are frequent
    codes = [s.shorten(f"https://x/{i}") for i in range(2000)]
    assert len(set(codes)) == 2000 and s.collisions > 0
    assert all(s.resolve(c) == f"https://x/{i}" for i, c in enumerate(codes))
    assert s.shorten("https://x/5") == codes[5]


def test_collision_probability_matches_exact_product_and_simulation():
    exact = 1 - math.prod(1 - i / 365 for i in range(23))
    assert collision_probability(23, 365) == pytest.approx(exact, rel=1e-12)
    assert collision_probability(23, 365) == pytest.approx(0.5073, abs=1e-4)   # classic birthday result
    assert collision_probability(347, 100_000) == pytest.approx(0.4517, abs=1e-4)
    rng = np.random.default_rng(0)
    trials = rng.integers(0, 1000, size=(20_000, 30))
    sim = np.mean([len(set(r)) < 30 for r in trials])
    assert sim == pytest.approx(collision_probability(30, 1000), abs=0.01)
    assert collision_probability(5, 4) == 1.0


def test_shortener_estimate():
    e = shortener_estimate(86_400, 10, 1, 100)
    assert e["writes_per_s"] == pytest.approx(1.0)
    assert e["reads_per_s"] == pytest.approx(10.0)
    assert e["records"] == 86_400 * 365
    assert e["storage_tb"] == pytest.approx(86_400 * 365 * 100 / 1e12)


# ---------- rate limiters ----------

def _poisson(rate, n, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.exponential(1 / rate, n)).tolist()


@pytest.mark.parametrize("seed", range(5))
def test_sliding_log_is_exact(seed):
    times = _poisson(rate=1.0, n=1500, seed=seed)
    lim = SlidingWindowLog(7, 10.0)
    allowed = [t for t in times if lim.allow(t)]
    assert max_in_any_window(allowed, 10.0) <= 7
    # and it is not over-strict: every rejection happens when the window is full
    lim2, kept = SlidingWindowLog(7, 10.0), []
    for t in times:
        if lim2.allow(t):
            kept.append(t)
        else:
            assert sum(1 for s in kept if s > t - 10.0) == 7


@pytest.mark.parametrize("seed", range(5))
def test_token_bucket_bound(seed):
    times = _poisson(rate=2.0, n=1500, seed=seed)
    cap, rate = 5.0, 0.5
    lim = TokenBucket(cap, rate)
    allowed = [t for t in times if lim.allow(t)]
    for T in (1.0, 10.0, 100.0):
        assert max_in_any_window(allowed, T) <= cap + rate * T + 1e-9
    # long-run rate is the refill rate
    assert len(allowed) / times[-1] == pytest.approx(rate, rel=0.05)


def test_token_bucket_cost_and_burst():
    b = TokenBucket(capacity=100, rate=10)
    assert b.allow(0.0, cost=100)          # one big request drains the bucket
    assert not b.allow(0.0, cost=1)
    assert not b.allow(4.0, cost=50)       # only 40 tokens after 4 s
    assert b.allow(5.0, cost=50)


def test_fixed_window_boundary_burst_is_2L():
    lim = FixedWindow(10, 60)
    times = [59.5 + 0.01 * i for i in range(10)] + [60.0 + 0.01 * i for i in range(10)]
    allowed = [t for t in times if lim.allow(t)]
    assert len(allowed) == 20 and max_in_any_window(allowed, 60) == 20
    assert not lim.allow(61.0)


def test_sliding_counter_bound_and_overshoot_solution():
    times = _poisson(rate=1.0, n=3000, seed=3)
    lim = SlidingWindowCounter(10, 20.0)
    allowed = [t for t in times if lim.allow(t)]
    assert max_in_any_window(allowed, 20.0) < 20
    assert 10 < counter_overshoot() <= counter_overshoot_bound(10)


def test_max_in_any_window():
    assert max_in_any_window([], 5) == 0
    assert max_in_any_window([0, 1, 2, 10], 5) == 3
    assert max_in_any_window([0, 5], 5) == 1           # half-open: (0, 5] excludes 0


# ---------- news feed ----------

def test_strategies_agree_and_costs_follow_formulas():
    g = make_follow_graph(200, 10, seed=4)
    followers = invert(g)
    outs = {}
    for strat, th in [("pull", 0), ("push", 0), ("hybrid", 40)]:
        svc, tl = simulate(g, strat, n_posts=300, n_reads=600, celebrity_threshold=th, seed=2)
        outs[strat] = (svc, tl)
    assert outs["pull"][1] == outs["push"][1] == outs["hybrid"][1]
    pull, push = outs["pull"][0], outs["push"][0]
    assert pull.writes == 300 and pull.reads == 600 * 10
    expected_push = sum(1 + len(followers[a]) for a, posts in push.by_author.items() for _ in posts)
    assert push.writes == expected_push and push.reads == 600
    assert outs["hybrid"][0].max_post_writes <= 40


def test_timeline_against_brute_force():
    g = {0: {1, 2}, 1: {2}, 2: {0}}
    svc = FeedService(g, "hybrid", celebrity_threshold=2)     # user 2 has 2 followers
    for t, author in enumerate([1, 2, 0, 2, 1, 1]):
        svc.post(author, float(t), post_id=t)
    assert svc.timeline(0, k=10) == [5, 4, 3, 1, 0]
    assert svc.timeline(2, k=1) == [2]
    with pytest.raises(ValueError):
        FeedService(g, "sideways")


def test_follow_graph_shape():
    g = make_follow_graph(300, 15, seed=0)
    assert all(len(fs) == 15 and u not in fs for u, fs in g.items())
    counts = sorted((len(v) for v in invert(g).values()), reverse=True)
    assert counts[0] > 10 * np.median(counts)        # heavy tail


# ---------- autocomplete ----------

def _brute_top_k(freq, prefix, k):
    items = [(w, c) for w, c in freq.items() if w.startswith(prefix)]
    return sorted(items, key=lambda x: (-x[1], x[0]))[:k]


def test_trie_matches_brute_force_and_cache_stays_exact():
    log = sample_query_log(5000, seed=1)
    plain, cached = Trie(), Trie(cache_k=4)
    freq = Counter()
    rng = random.Random(0)
    for q in log:
        c = rng.randint(1, 3)
        plain.add(q, c)
        cached.add(q, c)
        freq[q] += c
    prefixes = {q[:i] for q in freq for i in range(0, len(q) + 1)} | {"zz", "mx"}
    for p in prefixes:
        for k in (1, 4):
            want = _brute_top_k(freq, p, k)
            assert plain.top_k(p, k) == want
            assert cached.top_k(p, k) == want


def test_trie_edge_cases():
    t = Trie(cache_k=2)
    assert t.top_k("a", 1) == []
    t.add("a")
    t.add("ab", 3)
    assert t.top_k("", 2) == [("ab", 3), ("a", 1)]
    with pytest.raises(ValueError):
        t.add("a", 0)
    with pytest.raises(ValueError):
        t.top_k("a", 3)


# ---------- other exercise solutions ----------

def test_code_length():
    assert code_length(7.3e10) == 7 and code_length(7.3e10, 16) == 10
    assert code_length(62**7) == 7 and code_length(62**7 + 1) == 8
    assert code_length(1) == 1 and code_length(2, 2) == 1 and code_length(3, 2) == 2


def test_snowflake_ids_monotonic_unique_and_parse():
    a, b = SnowflakeIds(1), SnowflakeIds(2)
    ids = []
    for ms in [5, 5, 5, 6, 9, 9]:
        ids.append(a.next_id(ms))
        ids.append(b.next_id(ms))
    assert len(set(ids)) == len(ids)
    a_ids = ids[0::2]
    assert a_ids == sorted(a_ids) and len(set(a_ids)) == len(a_ids)
    assert parse_snowflake(a_ids[2]) == (5, 1, 2)
    with pytest.raises(RuntimeError):
        a.next_id(3)
    with pytest.raises(ValueError):
        SnowflakeIds(1024)
    c = SnowflakeIds(0)
    for _ in range(4096):
        c.next_id(100)
    with pytest.raises(RuntimeError):
        c.next_id(100)


def test_keyed_token_buckets_isolate_keys_and_evict():
    k = KeyedTokenBuckets(capacity=3, rate=1.0)
    assert [k.allow("heavy", 0.0) for _ in range(5)] == [True, True, True, False, False]
    assert k.allow("light", 0.0)                    # another key is unaffected
    assert k.allow("other", 10.0)                   # both earlier buckets are idle >= 3 s
    assert set(k.buckets) == {"other"}
    small = KeyedTokenBuckets(capacity=3, rate=1.0, max_keys=2)
    for key in "abc":
        small.allow(key, 0.0)
    assert list(small.buckets) == ["b", "c"]


def test_best_threshold():
    g = make_follow_graph(300, 10, seed=5)
    th, total = best_threshold(g, [20, 40, 80, 160], max_post_writes=100, n_posts=300, n_reads=1500)
    assert th in (20, 40, 80)
    svc, _ = simulate(g, "hybrid", 300, 1500, celebrity_threshold=th)
    assert svc.writes + svc.reads == total and svc.max_post_writes <= 100
    with pytest.raises(ValueError):
        best_threshold(g, [10**6], max_post_writes=1, n_posts=50, n_reads=50)
