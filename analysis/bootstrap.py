"""95% bootstrap CIs, resampling traces (all of a trace's units move together).

A metric is a ratio sum(num) / sum(den) over units; each unit belongs to one trace.
Paired comparisons between configs resample the same trace IDs for both configs.
"""
import random
from collections import defaultdict

N_RESAMPLES, SEED = 1000, 5942


def _by_trace(units):
    g = defaultdict(lambda: [0.0, 0.0])
    for trace, num, den in units:
        g[trace][0] += num
        g[trace][1] += den
    return g


def ratio_ci(units, n=N_RESAMPLES, seed=SEED):
    """units: [(trace_id, num, den)] -> (value, lo, hi, total_den); None values if den is 0."""
    g = _by_trace(units)
    num, den = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
    if den == 0:
        return None, None, None, 0
    traces = sorted(g)
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        s = [g[traces[rng.randrange(len(traces))]] for _ in traces]
        d = sum(x[1] for x in s)
        if d:
            stats.append(sum(x[0] for x in s) / d)
    stats.sort()
    return num / den, stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1], den


def paired_diff_ci(units_a, units_b, n=N_RESAMPLES, seed=SEED):
    """CI for metric(a) - metric(b), resampling the shared traces (for the abandon rules)."""
    ga, gb = _by_trace(units_a), _by_trace(units_b)
    traces = sorted(set(ga) & set(gb))
    rng = random.Random(seed)

    def val(g, ts):
        d = sum(g[t][1] for t in ts)
        return sum(g[t][0] for t in ts) / d if d else 0.0
    point = val(ga, traces) - val(gb, traces)
    stats = sorted(val(ga, s) - val(gb, s)
                   for s in ([traces[rng.randrange(len(traces))] for _ in traces] for _ in range(n)))
    return point, stats[int(0.025 * n)], stats[int(0.975 * n) - 1]
