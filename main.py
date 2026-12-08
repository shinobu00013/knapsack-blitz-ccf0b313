#!/usr/bin/env python3
"""0/1 Knapsack Blitz -- exact solver, core branch-and-bound engine (v2).

Architecture
------------
The solver is a single search engine, not a dispatcher that picks a DP
variant by instance size:

* Items are sorted once by exact efficiency (value / weight, compared with
  integer cross-multiplication -- no floats anywhere in the search).
* A greedy pass in that order gives the first incumbent.
* A depth-first branch-and-bound then proves optimality.  Every node is
  pruned by the Dantzig fractional (LP) upper bound, computed exactly with
  integer arithmetic from prefix sums (binary search for the break item),
  and by a dominance memo: two nodes with the same (index, remaining
  capacity) keep only the larger accumulated value, because their futures
  are identical.
* If the search ever exceeds a node budget (pathological instances where
  the LP bound stays loose), the run falls back to an exact Pareto
  frontier DP for that case.  The fallback is a safety net for the search,
  not the primary method -- the dispatch-by-size table is gone.

Deliberate non-features (lessons from v1):
* No "dominance filter" that deletes dominated items: an item dominated by
  another can still belong to the optimum together with its dominator
  (e.g. (18,16)+(23,13), W=100 -> optimum 29, the filter answered 16).
  Dominance is only used as the (index, capacity) memo below, which is
  provably safe.
* No float arithmetic in bounds: the LP bound is floored integer math, so
  pruning can never cut an optimal branch by rounding.

I/O contract: `python3.13 main.py` at the repo root, stdlib only,
deterministic.  Reads one batch file `/input/<id>.in` (T, then per case
`N W` + N lines `weight value`), writes one maximum value per line to
`/output/<id>.out`.  With no case file in /input, reads stdin and writes
stdout.  `/input` / `/output` can be overridden with IN_DIR / OUT_DIR
(local testing only).
"""

import bisect
import os
import sys
from functools import cmp_to_key

# Search budget per case.  Exceeding it is not a failure: the case is
# finished exactly by the Pareto fallback instead.  Measured: the hardest
# random class tried (strongly correlated, huge weights) needs 1-5M nodes
# (~1s) to finish by search, while the Pareto fallback needs ~46s there;
# a 5M budget keeps the search primary on every class measured.
NODE_BUDGET = 5_000_000

# Cap on memo entries: the memo is only a pruning aid, so refusing to
# record further states past this cap stays correct and bounds memory.
MEMO_CAP = 2_000_000


def _eff_cmp(a, b):
    """Order by efficiency desc, exact integer comparison.

    a, b are (weight, value).  Ties: lighter first, then richer first,
    so the order is fully deterministic.
    """
    lhs = a[1] * b[0]
    rhs = b[1] * a[0]
    if lhs != rhs:
        return -1 if lhs > rhs else 1
    if a[0] != b[0]:
        return -1 if a[0] < b[0] else 1
    if a[1] != b[1]:
        return -1 if a[1] > b[1] else 1
    return 0


def _greedy(items, cap):
    """Greedy fill in efficiency order; returns (value, remaining)."""
    total = 0
    rem = cap
    for w, v in items:
        if w <= rem:
            rem -= w
            total += v
    return total, rem


def _lp_bound(pref_w, pref_v, items, i, rem, val):
    """Floor of the Dantzig fractional bound for items[i:] with capacity rem.

    Items are efficiency-sorted, so the fractional optimum fills whole
    items in order and takes a fraction of the first item that no longer
    fits.  The floor of that value is a valid upper bound for every
    integer completion (any integer value is <= the LP optimum, hence
    <= its floor).  Pure integer arithmetic.
    """
    n = len(items)
    if i >= n or rem <= 0:
        return val
    limit = pref_w[i] + rem
    j = bisect.bisect_right(pref_w, limit, i, n + 1) - 1
    used_v = pref_v[j] - pref_v[i]
    if j >= n:
        return val + used_v
    used_w = pref_w[j] - pref_w[i]
    wj, vj = items[j]
    return val + used_v + (rem - used_w) * vj // wj


class _BudgetExceeded(Exception):
    """Raised when the branch-and-bound node budget is exhausted."""


def _branch_and_bound(items, cap, budget):
    """Exact optimum by depth-first branch-and-bound.

    items must be efficiency-sorted, all with 0 < w <= cap and v > 0.
    Explores include-first so the first leaf reached is the greedy
    solution; prunes with the LP bound and the (index, capacity) memo.
    """
    n = len(items)
    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for k, (w, v) in enumerate(items, 1):
        pref_w[k] = pref_w[k - 1] + w
        pref_v[k] = pref_v[k - 1] + v
    best, _ = _greedy(items, cap)
    stack = [(0, cap, 0)]
    memo = {}
    nodes = 0
    while stack:
        i, rem, val = stack.pop()
        nodes += 1
        if nodes > budget:
            raise _BudgetExceeded
        if i >= n:
            if val > best:
                best = val
            continue
        if rem == 0:
            if val > best:
                best = val
            continue
        key = (i, rem)
        seen = memo.get(key)
        if seen is not None and seen >= val:
            continue
        if len(memo) < MEMO_CAP:
            memo[key] = val
        if _lp_bound(pref_w, pref_v, items, i, rem, val) <= best:
            continue
        w, v = items[i]
        stack.append((i + 1, rem, val))  # exclude first: include pops first
        if w <= rem:
            stack.append((i + 1, rem - w, val + v))
    return best


def _pareto(items, cap):
    """Exact optimum by Pareto-frontier DP (node-budget safety net).

    Keeps the list of (weight, value) states no other state beats,
    merging each item in.  Only reached when branch-and-bound exceeds
    its node budget, so the primary engine stays the search above.
    """
    states = [(0, 0)]
    for w, v in items:
        cand = [(cw + w, cv + v) for cw, cv in states if cw + w <= cap]
        if not cand:
            continue
        # C-level sort by (weight, value), then one sweep keeps only
        # states whose value strictly improves on every lighter state;
        # for equal weights only the richest value survives the sweep.
        merged = sorted(states + cand)
        pruned = []
        best_v = -1
        for cw, cv in merged:
            if cv <= best_v:
                continue
            if pruned and pruned[-1][0] == cw:
                pruned[-1] = (cw, cv)
            else:
                pruned.append((cw, cv))
            best_v = cv
        states = pruned
    return states[-1][1] if states else 0


def solve_case(raw_items, cap):
    """Max total value for one case; raw_items are (weight, value)."""
    base = 0
    usable = []
    for w, v in raw_items:
        if v <= 0:
            continue
        if w <= 0:
            base += v  # weightless value: always taken
            continue
        if w > cap:
            continue
        usable.append((w, v))
    if not usable:
        return base
    if sum(w for w, _ in usable) <= cap:
        return base + sum(v for _, v in usable)
    usable.sort(key=cmp_to_key(_eff_cmp))
    try:
        best = _branch_and_bound(usable, cap, NODE_BUDGET)
    except _BudgetExceeded:
        best = _pareto(usable, cap)
    return base + best


def parse_cases(text):
    """Parse the whole batch text into [(cap, [(w, v), ...]), ...]."""
    nums = list(map(int, text.split()))
    if not nums:
        return []
    t = nums[0]
    pos = 1
    cases = []
    for _ in range(t):
        if pos + 1 >= len(nums):
            break
        n, cap = nums[pos], nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            if pos + 1 >= len(nums):
                break
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        cases.append((cap, items))
    return cases


def _solve_text(text):
    return [str(solve_case(items, cap)) for cap, items in parse_cases(text)]


def main():
    in_dir = os.environ.get("IN_DIR", "/input")
    out_dir = os.environ.get("OUT_DIR", "/output")
    try:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    except OSError:
        names = []
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for fn in names:
            with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as fh:
                text = fh.read()
            answers = _solve_text(text)
            with open(
                os.path.join(out_dir, fn[:-3] + ".out"), "w", encoding="utf-8"
            ) as fh:
                fh.write("\n".join(answers))
                if answers:
                    fh.write("\n")
    else:
        answers = _solve_text(sys.stdin.read())
        sys.stdout.write("\n".join(answers))
        if answers:
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
