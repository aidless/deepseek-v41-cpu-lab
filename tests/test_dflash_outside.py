"""TDD first: outside-mass path of DFlash speculative sampling (x = -1).

The draft may assign mass to tokens outside the model vocabulary
(deepinfer/.../random_sampling.py:237, `:253`, `:262`).  That mass can never
be accepted (p has no weight there) and can never be sampled from the
residual (p-q)^+ either.  These tests pin that semantics before implementation.
"""
import unittest
from fractions import Fraction

from v41lab.dflash import (
    DflashError,
    acceptance_probability,
    expected_acceptance,
    marginal_equals_target,
    rejection_token,
    residual_distribution,
)


class DflashOutsideMassTests(unittest.TestCase):
    P, Q = [5, 2, 3], [1, 4, 5]

    def test_x_minus_one_never_accepted(self):
        self.assertEqual(
            acceptance_probability(self.P, self.Q, -1, outside=2), Fraction(0)
        )

    def test_expected_acceptance_uses_extended_zq(self):
        got = expected_acceptance(self.P, self.Q, outside=2)
        want = Fraction(
            sum(min(a, b) for a, b in zip(self.P + [0], self.Q + [2])),
            sum(self.Q) + 2,
        )
        self.assertEqual(got, want)

    def test_residual_never_returns_outside_token(self):
        # outside token index == len(p); residual mass there is 0
        r = residual_distribution(self.P, self.Q, outside=2)
        self.assertEqual(r[-1], Fraction(0))
        self.assertEqual(sum(r), Fraction(1))

    def test_rejection_token_on_x_minus_one(self):
        zp, zq = sum(self.P), sum(self.Q) + 2
        for s in range(zp * 2):  # all draws in [0, Zp*outside)
            token = rejection_token(self.P, self.Q, -1, s, outside=2)
            self.assertIn(token, range(len(self.P)))  # never the outside token

    def test_marginal_identity_holds_with_outside(self):
        self.assertTrue(marginal_equals_target(self.P, self.Q, outside=2))
        self.assertTrue(marginal_equals_target([1, 9], [9, 1], outside=7))

    def test_negative_outside_rejected(self):
        with self.assertRaises(DflashError):
            expected_acceptance(self.P, self.Q, outside=-1)


if __name__ == "__main__":
    unittest.main()
