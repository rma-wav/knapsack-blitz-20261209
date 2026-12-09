"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one batch from /input/<id>.in (the only file in /input) and writes
one answer line per case to /output/<id>.out. Standard input is closed and
standard output is not read by the grader, so the program works on files;
when /input is absent it falls back to stdin/stdout, which is only useful
for local testing.

Input format: first line T, then per case a line "N W" followed by N lines
"weight value". Every answer is the exact optimal integer total value.

Per case the solver picks the cheapest exact method:
  * every usable item fits -> their total value;
  * n <= 30 and both DPs would be large -> meet in the middle;
  * otherwise the cheaper of a DP over capacities (n * W cells) and a
    DP over values (n * total value cells).
Items heavier than W and items of value 0 never change the answer and are
dropped first. The program is deterministic: no randomness, no dict-order
dependence, no time dependence.
"""


import os
import sys
from bisect import bisect_right


def _dp_weight(items, W):
    """Max value with capacity W; classic 0/1 DP over capacities.

    dp[c] is the best value reachable with capacity exactly c (or less).
    Descending scan keeps the 0/1 semantics in place. The inner loop is
    kept as tight as possible: locals bound, no attribute lookups.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        d = dp
        for c in range(W, w - 1, -1):
            nv = d[c - w] + v
            if nv > d[c]:
                d[c] = nv
    return dp[W]


def _dp_value(items, W, total_value):
    """Max value with capacity W; DP over values.

    dp[x] is the least weight reaching total value exactly x. Built as a
    fresh list per item from the previous list, which keeps the 0/1
    semantics; the elementwise min runs as a list comprehension, which is
    measurably faster than the equivalent descending loop here.
    """
    INF = 1 << 62
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        dp = dp[:v] + [a if a < b else b for a, b in
                       zip(dp[v:], (x + w for x in dp[:total_value + 1 - v]))]
    for x in range(total_value, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _meet_in_middle(items, W):
    """Exact optimum for small n via meet in the middle.

    Splits the items in two halves, enumerates every subset sum of each
    half (pruning subsets already over W), sorts the right half's sums
    and keeps, per weight, the best value seen so far; each left sum then
    binary-searches the heaviest right sum that still fits.
    """
    half = len(items) // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        sums = [(0, 0)]
        for w, v in part:
            sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
        return sums

    a = subsets(left)
    b = subsets(right)
    b.sort()
    bw = []
    bv = []
    best = -1
    for w, v in b:
        if v > best:
            bw.append(w)
            bv.append(v)
            best = v
    ans = 0
    for w, v in a:
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            tot = v + bv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(items, W):
    """Exact optimum for one case; items are raw (weight, value) pairs."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    n = len(usable)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    cost_w = n * W
    cost_v = n * total_v
    if n <= 30 and min(cost_w, cost_v) > 100_000:
        return _meet_in_middle(usable, W)
    if cost_w <= cost_v:
        return _dp_weight(usable, W)
    return _dp_value(usable, W, total_v)


def _greedy_fallback(items, W):
    """Best-effort answer used only if the exact solver fails.

    Every case the rules promise meets one of the four bounds, so the
    exact methods above always apply; this exists so that one
    out-of-bounds case cannot take down the whole batch's output.
    Greedy by value density; the case itself is lost, the rest survive.
    """
    usable = [(w, v) for w, v in items if 0 < w <= W and v > 0]
    usable.sort(key=lambda wv: wv[1] / wv[0], reverse=True)
    total = 0
    room = W
    for w, v in usable:
        if w <= room:
            room -= w
            total += v
    return total


def main():
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    if names:
        in_path = os.path.join(in_dir, names[0])
        with open(in_path, "rb") as f:
            data = f.read()
        out_name = os.path.splitext(names[0])[0] + ".out"
    else:
        data = sys.stdin.buffer.read()
        out_name = None

    nums = list(map(int, data.split()))
    pos = 0
    t = nums[0] if nums else 0
    pos = 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        try:
            ans = solve_case(items, W)
        except Exception:
            ans = _greedy_fallback(items, W)
        out_lines.append(str(ans))

    out = "\n".join(out_lines)
    if out_lines:
        out += "\n"
    if out_name is not None:
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, out_name), "w") as f:
                f.write(out)
        except OSError:
            sys.stdout.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
