"""Paired statistics over test examples, same procedures as analysis/table1_paired.py (plan 2.13)."""

import random

B = 10000


def boot(diffs):
    # percentile interval: the 250th and the 9,750th of 10,000 sorted resample means
    rng = random.Random(0)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B) - 1], means[int(0.975 * B) - 1]


def signflip(diffs):
    # two-sided paired sign-flip test; a unit with difference 0 does not change the sum, so it is skipped
    rng = random.Random(1)
    n = len(diffs)
    nz = [x for x in diffs if x != 0]
    obs = abs(sum(diffs) / n)
    hits = 0
    for _ in range(B):
        t = sum(x if rng.random() < 0.5 else -x for x in nz) / n
        if abs(t) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (B + 1)


def holm_adjust(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    m = len(p)
    adj = [0.0] * m
    top = 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (m - k) * p[i]))
        adj[i] = top
    return adj


def fresh_cache(d):
    """True if a score file comes from a new empty cache: one job, or a job that hit its time limit
    plus its continuation on the same cache (plan 2.17, addendum of 2026-12-04 23:19)."""
    c = d.get("continued")
    return bool(d["new_cache"] or (c and c["first_job_new_cache"]))
