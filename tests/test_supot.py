import unittest
from fractions import Fraction as F

from supot.core import (Component, GMM, bures2_diag_approx, bures2_exact,
                        diag_cov, frac_sqrt, gmm_ot, ground_cost, margin,
                        matching_cost, nn_accuracy, ot_cost, point_cloud_ot2,
                        rank1_cov)


def make(s, n):
    return GMM([Component(F(1, 2), (s, n - 1), (F(1, 2), F(1, 2))),
                Component(F(1, 2), (s, n + 1), (F(1, 2), F(1, 2)))])


class TestGroundCost(unittest.TestCase):
    def test_zero_self(self):
        a = Component(F(1, 2), (1, -2), (F(1, 2), 2))
        self.assertEqual(ground_cost(a, a, [F(3), F(5)]), 0)

    def test_mean_and_std_terms(self):
        a = Component(1, (0, 0), (1, 1))
        b = Component(1, (3, 4), (2, 1))
        # w=(1,1): (9+1) + (16+0) = 26
        self.assertEqual(ground_cost(a, b, [F(1), F(1)]), 26)
        # killing coordinate 1 leaves only coordinate 0
        self.assertEqual(ground_cost(a, b, [F(1), F(0)]), 10)

    def test_metric_scale_linear(self):
        a = Component(1, (0,), (1,))
        b = Component(1, (2,), (3,))
        self.assertEqual(ground_cost(a, b, [F(7)]),
                         7 * ground_cost(a, b, [F(1)]))

    def test_negative_weight_rejected(self):
        a = Component(1, (0,), (1,))
        with self.assertRaises(ValueError):
            ground_cost(a, a, [F(-1)])


class TestOT(unittest.TestCase):
    def test_identity_zero(self):
        g = make(F(-1), F(2))
        self.assertEqual(gmm_ot(g, g, [F(1), F(1)])[0], 0)

    def test_symmetric(self):
        g, h = make(F(-1), F(-3)), make(F(1), F(1))
        self.assertEqual(gmm_ot(g, h, [F(2), F(1)])[0],
                         gmm_ot(h, g, [F(2), F(1)])[0])

    def test_coupling_marginals(self):
        g = GMM([Component(F(3, 4), (0,), (0,)),
                 Component(F(1, 4), (10,), (0,))])
        h = GMM([Component(F(1, 4), (0,), (0,)),
                 Component(F(3, 4), (10,), (0,))])
        cost, coupling = gmm_ot(g, h, [F(1)])
        self.assertEqual(cost, 50)
        rows = [sum(v for (i, _), v in coupling.items() if i == r)
                for r in range(2)]
        cols = [sum(v for (_, j), v in coupling.items() if j == c)
                for c in range(2)]
        self.assertEqual(rows, [F(3, 4), F(1, 4)])
        self.assertEqual(cols, [F(1, 4), F(3, 4)])

    def test_splitting_formula(self):
        for p in [F(i, 8) for i in range(1, 8)]:
            g = GMM([Component(p, (0,), (0,)),
                     Component(1 - p, (10,), (0,))])
            h = GMM([Component(1 - p, (0,), (0,)),
                     Component(p, (10,), (0,))])
            self.assertEqual(gmm_ot(g, h, [F(1)])[0], 100 * abs(2 * p - 1))
            # weight-blind matching reports zero for distinct mixtures
            self.assertEqual(matching_cost(g, h, [F(1)]), 0)

    def test_ot_cost_unequal_counts(self):
        cost, coupling = ot_cost([[F(0), F(9)], [F(9), F(0)], [F(4), F(4)]],
                                 [F(1, 2), F(1, 4), F(1, 4)],
                                 [F(1, 2), F(1, 2)])
        self.assertEqual(cost, 1)
        self.assertEqual(sum(coupling.values()), 1)

    def test_moment_collapse(self):
        mix = GMM([Component(F(1, 2), (-2,), (0,)),
                   Component(F(1, 2), (2,), (0,))])
        skewed = GMM([Component(F(1, 5), (-4,), (0,)),
                      Component(F(4, 5), (1,), (0,))])
        self.assertEqual(mix.moment_matched(), skewed.moment_matched())
        self.assertEqual(gmm_ot(mix, skewed, [F(1)])[0], 4)
        single = GMM([Component(1, (0,), (2,))])
        self.assertEqual(gmm_ot(mix, single, [F(1)])[0], 8)


class TestClassification(unittest.TestCase):
    def setUp(self):
        self.test = []
        for lab, centre in [("A", -1), ("B", 1)]:
            for j in [F(i, 2) for i in range(-3, 4)]:
                for n in range(-4, 5):
                    self.test.append((lab, make(centre + j, F(n))))

    def test_offset_grid_metric_helps(self):
        train = ([("A", make(F(-1), F(n))) for n in [-3, 1]]
                 + [("B", make(F(1), F(n))) for n in [-1, 3]])
        self.assertEqual(nn_accuracy(train, self.test, [F(1), F(1)]),
                         (92, 126))
        self.assertEqual(nn_accuracy(train, self.test, [F(1), F(0)]),
                         (99, 126))

    def test_same_grid_metric_irrelevant(self):
        train = ([("A", make(F(-1), F(n))) for n in [-2, 2]]
                 + [("B", make(F(1), F(n))) for n in [-2, 2]])
        for w in [(1, 1), (1, 0), (1, 4), (8, 1)]:
            self.assertEqual(
                nn_accuracy(train, self.test, [F(x) for x in w]), (99, 126))

    def test_margin_linear_in_u(self):
        train = ([("A", make(F(-1), F(n))) for n in [-3, 1]]
                 + [("B", make(F(1), F(n))) for n in [-1, 3]])
        values = [margin(train, [F(i, 10), 1 - F(i, 10)]) for i in range(11)]
        diffs = {values[i + 1] - values[i] for i in range(10)}
        self.assertEqual(len(diffs), 1)
        self.assertEqual(values[5], 0)  # Euclidean margin exactly zero

    def test_spurious_margin_optimum(self):
        train = ([("A", make(F(-1), F(n))) for n in [-3, -1]]
                 + [("B", make(F(1), F(n))) for n in [1, 3]])
        margins = [margin(train, [F(i, 10), 1 - F(i, 10)])
                   for i in range(11)]
        self.assertEqual(max(margins), margins[0])  # nuisance-only wins
        self.assertEqual(nn_accuracy(train, self.test, [F(0), F(1)]),
                         (63, 126))
        self.assertEqual(nn_accuracy(train, self.test, [F(1), F(0)]),
                         (99, 126))


class TestDiagonalApproximation(unittest.TestCase):
    def test_sign_flip_blind(self):
        s = ((F(25), F(24)), (F(24), F(25)))
        s_flip = ((F(25), F(-24)), (F(-24), F(25)))
        self.assertEqual(bures2_exact(s, s_flip), 72)
        self.assertEqual(bures2_diag_approx(s, s_flip), 0)

    def test_rotation_invariance_exact_not_diag(self):
        ident = diag_cov(1, 1)
        for u in [(1, 0), (F(3, 5), F(4, 5)), (F(5, 13), F(12, 13)),
                  (0, 1)]:
            self.assertEqual(bures2_exact(rank1_cov(5, u), ident), 17)
        self.assertEqual(
            bures2_diag_approx(rank1_cov(5, (F(3, 5), F(4, 5))), ident), 13)
        self.assertEqual(
            bures2_diag_approx(rank1_cov(5, (1, 0)), ident), 17)

    def test_diag_never_exceeds_exact_rank1_census(self):
        ref = rank1_cov(5, (F(3, 5), F(4, 5)))
        triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25),
                   (20, 21, 29), (12, 35, 37), (9, 40, 41)]
        count = 0
        for a, b, c in triples:
            for sx in (1, -1):
                for sy in (1, -1):
                    for swap in (False, True):
                        x, y = (b, a) if swap else (a, b)
                        t = rank1_cov(5, (F(sx * x, c), F(sy * y, c)))
                        self.assertLessEqual(bures2_diag_approx(ref, t),
                                             bures2_exact(ref, t))
                        count += 1
        self.assertEqual(count, 56)

    def test_diag_exact_when_already_diagonal(self):
        s, t = diag_cov(9, 1), diag_cov(1, 16)
        self.assertEqual(bures2_exact(s, t), bures2_diag_approx(s, t))
        self.assertEqual(bures2_exact(s, t), 13)


class TestHelpers(unittest.TestCase):
    def test_frac_sqrt(self):
        self.assertEqual(frac_sqrt(F(9, 25)), F(3, 5))
        with self.assertRaises(ValueError):
            frac_sqrt(F(2))

    def test_point_cloud_shift(self):
        xs = [F(-3), F(-1), F(1), F(3)]
        self.assertEqual(point_cloud_ot2(xs, [x + 1 for x in xs]), 1)
        self.assertEqual(point_cloud_ot2(xs, xs), 0)

    def test_representation_dependence(self):
        fit1 = GMM([Component(F(1, 2), (-2,), (1,)),
                    Component(F(1, 2), (2,), (1,))])
        fit2 = GMM([Component(F(1, 4), (x,), (0,)) for x in (-3, -1, 1, 3)])
        fit3 = GMM([Component(F(1, 2), (0,), (2,)),
                    Component(F(1, 2), (0,), (2,))])
        other = GMM([Component(F(1, 2), (-1,), (1,)),
                     Component(F(1, 2), (3,), (1,))])
        self.assertEqual(gmm_ot(fit1, other, [F(1)])[0], 1)
        self.assertEqual(gmm_ot(fit2, other, [F(1)])[0], 3)
        self.assertEqual(gmm_ot(fit3, other, [F(1)])[0], 6)

    def test_weights_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            GMM([Component(F(1, 2), (0,), (1,))])


if __name__ == "__main__":
    unittest.main()
