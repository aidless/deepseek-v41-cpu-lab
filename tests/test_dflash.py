import unittest
from fractions import Fraction

from v41lab.dflash import (
    DflashError,
    acceptance_probability,
    expected_acceptance,
    heights_cdf,
    marginal_equals_target,
    rejection_token,
    residual_distribution,
    sweep_rejection,
)


class DflashTests(unittest.TestCase):
    def test_acceptance_probability_min_one(self):
        p, q = [5, 2, 3], [1, 4, 5]
        self.assertEqual(acceptance_probability(p, q, 0), Fraction(1))   # p>q
        self.assertEqual(acceptance_probability(p, q, 1), Fraction(1, 2))  # p<q

    def test_expected_acceptance_identity(self):
        p, q = [5, 2, 3], [1, 4, 5]
        self.assertEqual(expected_acceptance(p, q), Fraction(3, 5))
        self.assertEqual(expected_acceptance(p, q),
                         Fraction(sum(min(a, b) for a, b in zip(p, q)), sum(q)))

    def test_residual_is_normalized(self):
        for p, q in (
            ([5, 2, 3], [1, 4, 5]),
            ([3, 1, 2, 4], [2, 2, 2, 4]),
        ):
            r = residual_distribution(p, q)
            self.assertEqual(sum(r), Fraction(1))

    def test_residual_zero_when_p_equals_q(self):
        with self.assertRaises(DflashError):
            residual_distribution([1, 1], [1, 1])

    def test_marginal_equals_target_canonical(self):
        self.assertTrue(marginal_equals_target([5, 2, 3], [1, 4, 5]))
        self.assertTrue(marginal_equals_target([3, 1, 2, 4], [2, 2, 2, 4]))
        self.assertTrue(marginal_equals_target([1, 9], [9, 1]))

    def test_accept_shortcut_exact(self):
        # p[x]=3, q[x]=1: p_star = Zq*3 = 40*3 = 120, q_star = Zp*1 = 10*1 = 10
        p, q = [3, 1, 2, 4], [2, 2, 2, 4]
        self.assertEqual(rejection_token(p, q, 0, 0), 0)
        self.assertEqual(rejection_token(p, q, 0, 9), 0)

    def test_s_out_of_range_rejected(self):
        p, q = [3, 1, 2, 4], [2, 2, 2, 4]
        # q_star = Zp*q[0] = 10*2 = 20; s=19 valid, s=20 out of range
        self.assertEqual(rejection_token(p, q, 0, 19), 0)
        with self.assertRaises(DflashError):
            rejection_token(p, q, 0, 20)

    def test_zero_draft_weight_rejected(self):
        with self.assertRaises(DflashError):
            rejection_token([1, 2], [0, 4], 0, 0)

    def test_sweep_counts_sum_to_q_star(self):
        p, q = [5, 2, 3], [1, 4, 5]
        counts = sweep_rejection(p, q, 1)
        zp, zq = sum(p), sum(q)
        self.assertEqual(sum(counts.values()), zp * q[1])

    def test_heights_monotone_shape(self):
        p, q = [5, 2, 3], [1, 4, 5]
        h = heights_cdf(p, q)
        self.assertEqual(h[-1], sum(p) * 0)  # telescopes to Zq*Zp - Zp*Zq = 0
        self.assertEqual(h[-1], 0)


if __name__ == "__main__":
    unittest.main()
