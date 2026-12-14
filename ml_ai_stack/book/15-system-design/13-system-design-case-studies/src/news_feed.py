"""Home timelines three ways: fan-out on read (pull), on write (push), and hybrid.

Costs are counted in list operations: a write is one append to some list,
a read is one list scanned while building a timeline.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from itertools import islice

import numpy as np


def make_follow_graph(n_users: int, follows_each: int, seed: int = 0) -> dict[int, set[int]]:
    """followees[u] = set of users u follows. Popularity is heavy-tailed (Zipf-like),
    so a few users have very many followers, as on real social networks."""
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, n_users + 1)        # user 0 is the most popular
    followees: dict[int, set[int]] = {}
    for u in range(n_users):
        w = weights.copy()
        w[u] = 0.0                                   # nobody follows themselves
        w /= w.sum()
        followees[u] = set(rng.choice(n_users, size=follows_each, replace=False, p=w).tolist())
    return followees


def invert(followees: dict[int, set[int]]) -> dict[int, set[int]]:
    """followers[a] = set of users who follow a."""
    followers: dict[int, set[int]] = defaultdict(set)
    for u, fs in followees.items():
        for a in fs:
            followers[a].add(u)
    return followers


class FeedService:
    """One class, three strategies.

    strategy="pull": a post goes to the author's own list; reading merges the
    lists of everyone you follow.
    strategy="push": a post is copied into every follower's inbox; reading is one list.
    strategy="hybrid": like push, except authors with >= `celebrity_threshold`
    followers are not fanned out; their posts are merged in at read time.
    """

    def __init__(self, followees: dict[int, set[int]], strategy: str,
                 celebrity_threshold: int = 10**9):
        if strategy not in ("pull", "push", "hybrid"):
            raise ValueError(strategy)
        self.followees = followees
        self.followers = invert(followees)
        self.strategy = strategy
        self.threshold = celebrity_threshold if strategy == "hybrid" else 10**9
        self.by_author: dict[int, list[tuple[float, int]]] = defaultdict(list)
        self.inbox: dict[int, list[tuple[float, int]]] = defaultdict(list)
        self.writes = 0
        self.reads = 0
        self.max_post_writes = 0     # the worst single post: its fan-out

    def is_celebrity(self, author: int) -> bool:
        return len(self.followers[author]) >= self.threshold

    def post(self, author: int, t: float, post_id: int) -> None:
        item = (t, post_id)
        self.by_author[author].append(item)
        self.writes += 1
        cost = 1
        if self.strategy != "pull" and not self.is_celebrity(author):
            for f in self.followers[author]:
                self.inbox[f].append(item)
                cost += 1
        self.writes += cost - 1
        self.max_post_writes = max(self.max_post_writes, cost)

    def timeline(self, user: int, k: int = 10) -> list[int]:
        """The k newest post ids from the people `user` follows, newest first."""
        if self.strategy == "pull":
            sources = [self.by_author[a] for a in self.followees[user]]
        else:
            sources = [self.inbox[user]]
            sources += [self.by_author[a] for a in self.followees[user] if self.is_celebrity(a)]
        self.reads += len(sources)
        newest_first = heapq.merge(*(reversed(s) for s in sources), reverse=True)
        return [pid for _, pid in islice(newest_first, k)]


def simulate(followees: dict[int, set[int]], strategy: str, n_posts: int, n_reads: int,
             celebrity_threshold: int = 10**9, seed: int = 1):
    """Replay the same random workload against one strategy.

    Returns (service, list of timelines read). Every user is equally likely to
    post and to read.
    """
    rng = np.random.default_rng(seed)
    svc = FeedService(followees, strategy, celebrity_threshold)
    users = np.array(sorted(followees))
    authors = rng.choice(users, size=n_posts)
    readers = rng.choice(users, size=n_reads)
    events = [("post", float(i), int(a)) for i, a in enumerate(authors)]
    events += [("read", float(j) * n_posts / n_reads + 0.5, int(r)) for j, r in enumerate(readers)]
    events.sort(key=lambda e: e[1])
    timelines = []
    for kind, t, who in events:
        if kind == "post":
            svc.post(who, t, post_id=int(t))
        else:
            timelines.append(svc.timeline(who))
    return svc, timelines
