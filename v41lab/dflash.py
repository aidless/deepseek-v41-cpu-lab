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
  It is modelled by extending p with 0 and q with `outside`: p has no weight
  there, so x=-1 is never accepted and never sampled from the residual.
  zq = sum(q) + outside, matching random_sampling.py:238.

This module uses Python ints / fractions so every check is exact — no
floating point tolerance needed.  It is a reference for the *math*, not a
reimplementation of the CUDA tree-search kernel.
"""
from __future__ import annotations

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


def _extend(p: list[int], q: list[int], outside: int) -> tuple[list[int], list[int]]:
    """Append the outside-mass pseudo-token so x=-1 becomes index len(p)."""
    _validate(p, q)
    if outside < 0:
        raise DflashError("outside mass must be non-negative")
    return list(p) + [0], list(q) + [outside]


def _index(x: int, n: int) -> int:
    if x == -1:
        return n
    if not (0 <= x < n):
        raise DflashError("token out of range")
    return x


def acceptance_probability(p: list[int], q: list[int], x: int, outside: int = 0) -> Fraction:
    """P(accept draft token x) = min(1, p[x]/q[x]) as an exact fraction."""
    pe, qe = _extend(p, q, outside)
    xi = _index(x, len(p))
    if qe[xi] == 0:
        raise DflashError("draft token has zero draft weight")
    return min(Fraction(1), Fraction(pe[xi], qe[xi]))


def expected_acceptance(p: list[int], q: list[int], outside: int = 0) -> Fraction:
    """Sum_x q[x]/Zq * min(1, p[x]/q[x]) = sum_x min(p[x], q[x]) / Zq."""
    pe, qe = _extend(p, q, outside)
    return Fraction(sum(min(a, b) for a, b in zip(pe, qe)), sum(qe))


def residual_distribution(p: list[int], q: list[int], outside: int = 0) -> list[Fraction]:
    """norm(max(0, p/Zp - q/Zq)) — sampled on rejection.

    The outside pseudo-token always has residual 0 (p has no mass there).
    """
    pe, qe = _extend(p, q, outside)
    zp, zq = sum(pe), sum(qe)
    raw = [max(Fraction(0), Fraction(a, zp) - Fraction(b, zq)) for a, b in zip(pe, qe)]
    total = sum(raw)
    if total == 0:
        raise DflashError("p == q: rejection never happens, residual undefined")
    return [r / total for r in raw]


def heights_cdf(p: list[int], q: list[int], outside: int = 0) -> list[int]:
    """Integer heights h(i) = Zq*cumsum(p)(i) - Zp*cumsum(q)(i)."""
    pe, qe = _extend(p, q, outside)
    zp, zq = sum(pe), sum(qe)
    out, cp, cq = [], 0, 0
    for a, b in zip(pe, qe):
        cp += a
        cq += b
        out.append(zq * cp - zp * cq)
    return out


def rejection_token(p: list[int], q: list[int], x: int, s: int, outside: int = 0) -> int:
    """Exact reference: accept x if s < Zq*p[x]; else binary-search heights.

    s must be in [0, Zp*q[x]) — the kernel's uniform draw range.
    For x=-1 the outside pseudo-token has p=0 so s<p_star is impossible.
    """
    pe, qe = _extend(p, q, outside)
    xi = _index(x, len(p))
    zp, zq = sum(pe), sum(qe)
    p_star = zq * pe[xi]
    q_star = zp * qe[xi]
    if q_star <= 0:
        raise DflashError("draft token has zero draft weight")
    if not (0 <= s < q_star):
        raise DflashError("s out of draw range")
    if s < p_star:
        return x
    h = heights_cdf(p, q, outside)
    target = h[xi] + (s - p_star)
    prev = 0
    for i, hi in enumerate(h):
        if hi > prev and prev <= target < hi:
            return i
        prev = hi
    raise DflashError("no residual segment found (should be unreachable)")


def sweep_rejection(p: list[int], q: list[int], x: int, outside: int = 0) -> dict[int, int]:
    """Enumerate every s in the draw range; count output tokens."""
    pe, qe = _extend(p, q, outside)
    xi = _index(x, len(p))
    counts: dict[int, int] = {}
    for s in range(zp := sum(pe) * qe[xi]):
        t = rejection_token(p, q, x, s, outside)
        counts[t] = counts.get(t, 0) + 1
    return counts


def marginal_equals_target(p: list[int], q: list[int], outside: int = 0) -> bool:
    """Speculative sampling identity: sum_x q[x] * P(out | x) == p.

    Enumerates every (draft token, draw) pair; each has probability
    1/(Zp*Zq).  Includes the outside pseudo-token x=-1 when outside>0.
    """
    pe, qe = _extend(p, q, outside)
    zp, zq = sum(pe), sum(qe)
    totals: dict[int, int] = {}
    for xi in range(len(qe)):
        if qe[xi] == 0:
            continue
        for t, c in sweep_rejection(p, q, -1 if xi == len(p) else xi, outside).items():
            totals[t] = totals.get(t, 0) + c
    denom = zp * zq
    for t in range(len(pe)):
        if Fraction(totals.get(t, 0), denom) != Fraction(pe[t], zp):
            return False
    return True
