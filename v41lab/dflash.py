"""DFlash speculative-decoding acceptance & residual rejection (CPU reference).

Mirrors the math of DeepInfer's rejection sampler
(deepinfer/model_executor/layers/tilelang_ops/random_sampling.py:230-285,
commit 68f0edbe), in exact integer arithmetic instead of fixed-point CUDA:

* target distribution p, draft distribution q (both over the same vocab);
* a draft token x is accepted iff s < zq * p[x], where s is uniform in
  [0, zp * q[x]) — i.e. acceptance probability min(1, p[x]/q[x]);
* on rejection, the output token is drawn from the residual distribution
  norm(max(0, p - q)) via the "heights" difference CDF
  h(i) = zq * cumsum(p)(i) - zp * cumsum(q)(i);
* x = -1 denotes the draft's "outside" mass (token not in the draft vocab).

This module uses Python ints / fractions so every check is exact — no
floating point tolerance needed.  It is a reference for the *math*, not a
reimplementation of the CUDA tree-search kernel.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


class DflashError(ValueError):
    pass


def _validate(p: list[int], q: list[int]) -> None:
    if len(p) != len(q) or not p:
        raise DflashError("p and q must be non-empty and equal-length")
    if any(v < 0 for v in p) or any(v < 0 for v in q):
        raise DflashError("weights must be non-negative")
    if sum(p) <= 0 or sum(q) <= 0:
        raise DflashError("both distributions need positive mass")


def acceptance_probability(p: list[int], q: list[int], x: int) -> Fraction:
    """P(accept draft token x) = min(1, p[x]/q[x]) as an exact fraction."""
    _validate(p, q)
    if not (0 <= x < len(p)):
        raise DflashError("token out of range")
    if q[x] == 0:
        # q_star > 0 is asserted in the kernel; a zero-weight draft token
        # can never be proposed by a correct drafter.
        raise DflashError("draft token has zero draft weight")
    return min(Fraction(1), Fraction(p[x], q[x]))


def expected_acceptance(p: list[int], q: list[int]) -> Fraction:
    """Sum_x q[x]/Zq * min(1, p[x]/q[x]) = sum_x min(p[x], q[x]) / Zq."""
    _validate(p, q)
    zq = sum(q)
    return Fraction(sum(min(a, b) for a, b in zip(p, q)), zq)


def residual_distribution(p: list[int], q: list[int]) -> list[Fraction]:
    """norm(max(0, p/Zp - q/Zq)) — the distribution sampled on rejection."""
    _validate(p, q)
    zp, zq = sum(p), sum(q)
    raw = [max(Fraction(0), Fraction(a, zp) - Fraction(b, zq)) for a, b in zip(p, q)]
    total = sum(raw)
    if total == 0:
        raise DflashError("p == q: rejection never happens, residual undefined")
    return [r / total for r in raw]


def heights_cdf(p: list[int], q: list[int]) -> list[int]:
    """Integer heights h(i) = Zq*cumsum(p)(i) - Zp*cumsum(q)(i).

    Same construction as random_sampling.py:254-258 (without the outside-mass
    leaf).  The rejection search finds the segment where h crosses
    h(leaf) + (s - p_star); sampling uniformly over s reproduces the residual.
    """
    _validate(p, q)
    zp, zq = sum(p), sum(q)
    out, cp, cq = [], 0, 0
    for a, b in zip(p, q):
        cp += a
        cq += b
        out.append(zq * cp - zp * cq)
    return out


def rejection_token(p: list[int], q: list[int], x: int, s: int) -> int:
    """Exact reference: accept x if s < Zq*p[x]; else binary-search heights.

    s must be in [0, Zp*q[x]) — the kernel's uniform draw range.
    """
    _validate(p, q)
    if not (0 <= x < len(p)):
        raise DflashError("token out of range")
    zp, zq = sum(p), sum(q)
    p_star = zq * p[x]
    q_star = zp * q[x]
    if q_star <= 0:
        raise DflashError("draft token has zero draft weight")
    if not (0 <= s < q_star):
        raise DflashError("s out of draw range")
    if s < p_star:
        return x
    # Rejection: find i with h(i-1) <= h(x) + (s - p_star) < h(i),
    # scanning only segments with positive residual mass.
    h = heights_cdf(p, q)
    target = h[x] + (s - p_star)
    prev = 0
    for i, hi in enumerate(h):
        if hi > prev and prev <= target < hi:
            return i
        prev = hi
    raise DflashError("no residual segment found (should be unreachable)")


def sweep_rejection(p: list[int], q: list[int], x: int) -> dict[int, int]:
    """Enumerate every s in the draw range; count output tokens.

    The empirical output distribution must equal the mixture
    q[x]/Zq * delta_x + (1 - q[x]/Zq * min(1,p[x]/q[x]))-weighted residual…
    more usefully: over ALL draft tokens weighted by q, the marginal equals p.
    """
    _validate(p, q)
    zp, zq = sum(p), sum(q)
    counts: dict[int, int] = {}
    q_star = zp * q[x]
    for s in range(q_star):
        t = rejection_token(p, q, x, s)
        counts[t] = counts.get(t, 0) + 1
    return counts


def marginal_equals_target(p: list[int], q: list[int]) -> bool:
    """Speculative sampling identity: sum_x q[x] * P(out | x) == p (exact).

    For each draft token x we sweep all Zp*q[x] draws; the total count of
    output token t across all x must equal Zp * p[t] * (Zq / Zq) scaled —
    concretely, total[t] / (Zp * Zq) == p[t] / Zp.
    """
    _validate(p, q)
    zp, zq = sum(p), sum(q)
    totals: dict[int, int] = {}
    for x in range(len(p)):
        if q[x] == 0:
            continue
        for t, c in sweep_rejection(p, q, x).items():
            totals[t] = totals.get(t, 0) + c * 1  # each s equally likely
    # Each (x, s) pair has probability q[x]/Zq * 1/(Zp*q[x]) = 1/(Zp*Zq).
    denom = zp * zq
    for t in range(len(p)):
        if Fraction(totals.get(t, 0), denom) != Fraction(p[t], zp):
            return False
    return True
