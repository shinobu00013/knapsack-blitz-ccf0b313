#!/usr/bin/env python3
"""Fast exact 0/1 knapsack solver for the make.fun bounty
"0/1 Knapsack Blitz: Fastest Solver Wins".

Reads one batch file /input/<id>.in:
    T
    per case: N W, then N lines "weight value"
Writes one maximum total value per line to /output/<id>.out.
(When /input holds no case file, reads stdin and writes stdout instead,
so the program can be tried locally without the grader's mounts.)

Method choice per case (n counts usable items: weight <= W, value > 0):
  * every usable item fits            -> their total value
  * n * W small                       -> DP over capacities
  * n * total value small             -> DP over values (min weight per value)
  * n <= 34                           -> meet in the middle
  * otherwise                         -> Pareto-frontier DP (safety net)

Both DPs run their inner update as C-level slice operations (map/max over
list slices) instead of Python-level per-cell loops, which is what makes
the large DP cases fast. The program is deterministic, uses only the
standard library, and reads nothing outside its repository and the case
file under /input.
"""

import os
import sys
from bisect import bisect_right

INF = 1 << 62

# A DP is only attempted while its cell count stays in this range; the
# bounty guarantees every case meets a bound that keeps one method cheap.
MAX_CELLS = 6000000


def solve_capacity(items, W):
    """Max value with total weight <= W, DP over capacities.

    dp[w] is the best value of a subset of total weight at most w.
    Per item, dp[w] = max(dp[w], dp[w - wt] + v), done with slice ops:
    the right-hand side is built from snapshots of the old dp, so each
    item is used at most once.
    """
    dp = [0] * (W + 1)
    for wt, v in items:
        dp[wt:] = [a if a >= b else b
                   for a, b in zip(dp[wt:], map(v.__add__, dp[:W + 1 - wt]))]
    return dp[W]


def solve_value(items, W, total_v):
    """Max value with total weight <= W, DP over values.

    dp[v] is the least weight of a subset of total value exactly v.
    The answer is the largest v whose least weight fits in W.
    """
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for wt, v in items:
        dp[v:] = [a if a <= b else b
                  for a, b in zip(dp[v:], map(wt.__add__, dp[:total_v + 1 - v]))]
    best = 0
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            best = val
            break
    return best


def _subsets(part, W):
    """All (weight, value) pairs of subsets of part with weight <= W."""
    res = [(0, 0)]
    for wt, v in part:
        res += [(w + wt, val + v) for w, val in res if w + wt <= W]
    return res


def solve_mitm(items, W):
    """Meet in the middle: split the items, enumerate both halves, then
    for each left subset take the best right subset that still fits."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort(key=lambda p: p[0])
    # Keep, per weight, only the best value seen so far: a right subset
    # is useful only if no lighter-or-equal one is at least as valuable.
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_pareto(items, W):
    """Pareto-frontier DP: keep the list of (weight, value) pairs no other
    pair beats, merging each item in. Safety net for cases no DP covers."""
    frontier = [(0, 0)]
    for wt, v in items:
        cand = [(w + wt, val + v) for w, val in frontier if w + wt <= W]
        merged = sorted(frontier + cand)
        new = []
        best = -1
        for w, val in merged:
            if val > best:
                best = val
                new.append((w, val))
        frontier = new
    return frontier[-1][1]


def solve_case(items, W, sum_w, sum_v):
    """items: usable items only, as (weight, value) with value > 0."""
    n = len(items)
    if n == 0:
        return 0
    if sum_w <= W:
        return sum_v
    cost_cap = n * W if W <= MAX_CELLS else None
    cost_val = n * sum_v if sum_v <= MAX_CELLS else None
    if cost_cap is not None and cost_cap <= MAX_CELLS and (
            cost_val is None or cost_cap <= cost_val):
        return solve_capacity(items, W)
    if cost_val is not None and cost_val <= MAX_CELLS:
        return solve_value(items, W, sum_v)
    if n <= 34:
        return solve_mitm(items, W)
    return solve_pareto(items, W)


def solve_all(nums):
    """nums: all integers of the input. Returns the list of answers."""
    it = iter(nums)
    nxt = it.__next__
    try:
        t = nxt()
    except StopIteration:
        return []
    out = []
    for _ in range(t):
        try:
            n = nxt()
            W = nxt()
        except StopIteration:
            break
        items = []
        sum_w = 0
        sum_v = 0
        for _ in range(n):
            try:
                w = nxt()
                v = nxt()
            except StopIteration:
                break
            if w <= W and v > 0:
                items.append((w, v))
                sum_w += w
                sum_v += v
        out.append(solve_case(items, W, sum_w, sum_v))
    return out


def main():
    in_path = None
    out_path = None
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = os.path.join("/input", name)
            out_path = os.path.join("/output", name[:-3] + ".out")
            break
    if in_path is None:
        data = sys.stdin.buffer.read()
        text = "\n".join(str(a) for a in solve_all(map(int, data.split())))
        sys.stdout.write(text + ("\n" if text else ""))
        return
    with open(in_path, "rb") as f:
        data = f.read()
    answers = solve_all(map(int, data.split()))
    text = "\n".join(str(a) for a in answers)
    os.makedirs("/output", exist_ok=True)
    with open(out_path, "w", encoding="ascii") as f:
        f.write(text + ("\n" if text else ""))


if __name__ == "__main__":
    main()
