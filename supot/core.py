"""Exact toy model of supervised optimal transport between Gaussian mixtures.

Motivated by the abstract of arXiv:2612.37146 (Kuehn & Schaub, 2026):
supervised OT learns a ground metric so that the OT distance between
Gaussian mixture models reflects class structure; the ground cost between
components is a Generalized Bures-Wasserstein (GBW) distance under a
projection into a low-dimensional latent space, and a diagonal
approximation of the GBW metric cuts the covariance-comparison cost from
cubic to linear in the latent dimension.

Only the abstract was read.  Nothing here reproduces the authors' method,
benchmarks or numbers.  This module defines its own small model in which
every quantity is an exact ``fractions.Fraction``:

* A component is a weight, a mean vector and a *diagonal* covariance
  whose variances are perfect squares of rationals, so standard
  deviations are rational.
* A diagonal ground metric ``w`` (non-negative weights per coordinate)
  scales coordinate ``i`` by ``sqrt(w_i)``; the squared Bures-Wasserstein
  cost between two diagonal Gaussians under that metric is exactly
  ``sum_i w_i * ((m_i - m'_i)**2 + (s_i - s'_i)**2)``.
* The OT distance between two mixtures is the transportation LP over
  component couplings with those ground costs, solved exactly by
  enumerating vertices of the transportation polytope.
* A separate 2-D census handles *correlated* covariances, where the
  exact Bures term and its diagonal approximation are both rational for
  Pythagorean parameter choices, so the approximation error is exact.
"""

from fractions import Fraction
from itertools import combinations, permutations

F = Fraction


def frac_sqrt(x):
    """Exact square root of a non-negative Fraction that is a perfect square."""
    x = F(x)
    if x < 0:
        raise ValueError("sqrt of negative")
    rn = _isqrt_exact(x.numerator)
    rd = _isqrt_exact(x.denominator)
    if rn is None or rd is None:
        raise ValueError(f"{x} is not a perfect square rational")
    return F(rn, rd)


def _isqrt_exact(n):
    if n < 0:
        return None
    r = int(n ** 0.5)
    for cand in (r - 1, r, r + 1, r + 2):
        if cand >= 0 and cand * cand == n:
            return cand
    return None


class Component:
    """One Gaussian component: weight, mean tuple, std tuple (diagonal cov)."""

    __slots__ = ("weight", "mean", "std")

    def __init__(self, weight, mean, std):
        self.weight = F(weight)
        self.mean = tuple(F(v) for v in mean)
        self.std = tuple(F(v) for v in std)
        if len(self.mean) != len(self.std):
            raise ValueError("mean/std dimension mismatch")
        if self.weight < 0:
            raise ValueError("negative weight")
        if any(s < 0 for s in self.std):
            raise ValueError("negative std")

    @property
    def dim(self):
        return len(self.mean)

    def variance(self):
        return tuple(s * s for s in self.std)


class GMM:
    """A finite Gaussian mixture with diagonal covariances."""

    def __init__(self, components):
        self.components = list(components)
        if not self.components:
            raise ValueError("empty mixture")
        total = sum(c.weight for c in self.components)
        if total != 1:
            raise ValueError(f"weights sum to {total}, not 1")
        dims = {c.dim for c in self.components}
        if len(dims) != 1:
            raise ValueError("mixed dimensions")

    @property
    def dim(self):
        return self.components[0].dim

    def moment_matched(self):
        """Single Gaussian with the same mean and (diagonal) variance."""
        d = self.dim
        mean = [sum(c.weight * c.mean[i] for c in self.components)
                for i in range(d)]
        var = []
        for i in range(d):
            second = sum(c.weight * (c.std[i] ** 2 + c.mean[i] ** 2)
                         for c in self.components)
            var.append(second - mean[i] ** 2)
        return mean, var


def ground_cost(a, b, w):
    """Squared Bures-Wasserstein cost between diagonal Gaussians.

    ``w`` is the diagonal ground metric (one non-negative weight per
    coordinate).  Exact Fraction.
    """
    if a.dim != b.dim or len(w) != a.dim:
        raise ValueError("dimension mismatch")
    total = F(0)
    for i in range(a.dim):
        wi = F(w[i])
        if wi < 0:
            raise ValueError("negative metric weight")
        total += wi * ((a.mean[i] - b.mean[i]) ** 2
                       + (a.std[i] - b.std[i]) ** 2)
    return total


def cost_matrix(g, h, w):
    return [[ground_cost(a, b, w) for b in h.components]
            for a in g.components]


def _solve_linear(rows, rhs):
    """Solve a square Fraction linear system; None if singular."""
    n = len(rows)
    aug = [list(rows[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [v - factor * u for v, u in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def ot_cost(costs, supply, demand):
    """Exact transportation LP optimum by vertex enumeration.

    ``costs`` is an m x n matrix, ``supply``/``demand`` Fraction vectors
    with equal totals.  A vertex has at most m + n - 1 positive entries,
    so enumerating supports of that size and solving the marginal
    equations (one redundant row dropped) finds the optimum exactly.
    Returns (optimal cost, one optimal coupling as dict (i, j) -> mass).
    """
    m = len(costs)
    n = len(costs[0])
    supply = [F(s) for s in supply]
    demand = [F(d) for d in demand]
    if sum(supply) != sum(demand):
        raise ValueError("supply/demand totals differ")
    cells = [(i, j) for i in range(m) for j in range(n)]
    k = m + n - 1
    best = None
    best_coupling = None
    # Constraint rows: m supply rows + (n - 1) demand rows (last redundant).
    for support in combinations(cells, k):
        rows = []
        rhs = []
        for i in range(m):
            rows.append([F(1) if cell[0] == i else F(0) for cell in support])
            rhs.append(supply[i])
        for j in range(n - 1):
            rows.append([F(1) if cell[1] == j else F(0) for cell in support])
            rhs.append(demand[j])
        sol = _solve_linear(rows, rhs)
        if sol is None or any(v < 0 for v in sol):
            continue
        coupling = {cell: v for cell, v in zip(support, sol) if v > 0}
        # Verify the dropped demand row as well.
        col = [F(0)] * n
        row = [F(0)] * m
        for (i, j), v in coupling.items():
            row[i] += v
            col[j] += v
        if row != supply or col != demand:
            continue
        total = sum(costs[i][j] * v for (i, j), v in coupling.items())
        if best is None or total < best:
            best = total
            best_coupling = coupling
    if best is None:
        raise ValueError("no feasible coupling found")
    return best, best_coupling


def gmm_ot(g, h, w):
    """Squared supervised-OT distance between two mixtures under metric w."""
    costs = cost_matrix(g, h, w)
    supply = [c.weight for c in g.components]
    demand = [c.weight for c in h.components]
    return ot_cost(costs, supply, demand)


def matching_cost(g, h, w):
    """Best component-to-component permutation cost (equal counts only).

    This is what OT would cost if mass could not split; it uses the
    source weights on the matched pairs, so it is only a true coupling
    when the matched weights agree.  Returns None if counts differ.
    """
    if len(g.components) != len(h.components):
        return None
    costs = cost_matrix(g, h, w)
    best = None
    for perm in permutations(range(len(h.components))):
        total = sum(g.components[i].weight * costs[i][perm[i]]
                    for i in range(len(perm)))
        if best is None or total < best:
            best = total
    return best


def nn_accuracy(train, test, w):
    """1-NN classification accuracy of labelled GMMs under metric w.

    ``train``/``test`` are lists of (label, GMM).  Ties break toward the
    earliest training item.  Returns (correct, total).
    """
    correct = 0
    for label, g in test:
        best_label = None
        best_dist = None
        for tlabel, tg in train:
            dist, _ = gmm_ot(g, tg, w)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_label = tlabel
        if best_label == label:
            correct += 1
    return correct, len(test)


def margin(train, w):
    """Mean inter-class OT minus mean intra-class OT over training pairs."""
    intra = []
    inter = []
    for a in range(len(train)):
        for b in range(a + 1, len(train)):
            dist, _ = gmm_ot(train[a][1], train[b][1], w)
            if train[a][0] == train[b][0]:
                intra.append(dist)
            else:
                inter.append(dist)
    if not intra or not inter:
        raise ValueError("need both intra and inter pairs")
    return (sum(inter) / len(inter)) - (sum(intra) / len(intra))


# ---------------------------------------------------------------------------
# Correlated 2-D covariances: exact Bures term vs diagonal approximation.
#
# For 2x2 covariances S, T the squared Bures-Wasserstein covariance term is
#   tr(S) + tr(T) - 2 * sqrt(tr(S T) + 2 sqrt(det S det T)).
# The diagonal approximation replaces S, T by diag(S), diag(T), giving
#   sum_i (sqrt(S_ii) - sqrt(T_ii))**2.
# With Pythagorean parameter choices both are exact Fractions.
# ---------------------------------------------------------------------------

def bures2_exact(s, t):
    """Exact squared BW covariance term for 2x2 covariances s, t.

    ``s``/``t`` are ((a, c), (c, b)) tuples of Fractions.  Raises
    ValueError when the result is not a rational perfect-square chain.
    """
    (a1, c1), (_, b1) = s
    (a2, c2), (_, b2) = t
    a1, b1, c1, a2, b2, c2 = (F(a1), F(b1), F(c1), F(a2), F(b2), F(c2))
    det1 = a1 * b1 - c1 * c1
    det2 = a2 * b2 - c2 * c2
    tr_st = a1 * a2 + 2 * c1 * c2 + b1 * b2
    inner = tr_st + 2 * frac_sqrt(det1 * det2)
    return (a1 + b1) + (a2 + b2) - 2 * frac_sqrt(inner)


def bures2_diag_approx(s, t):
    """Diagonal approximation of the squared BW covariance term (2x2)."""
    (a1, _), (_, b1) = s
    (a2, _), (_, b2) = t
    return ((frac_sqrt(a1) - frac_sqrt(a2)) ** 2
            + (frac_sqrt(b1) - frac_sqrt(b2)) ** 2)


def rank1_cov(length, u):
    """Covariance of a rank-1 Gaussian: length^2 * u u^T, u a Fraction pair."""
    ux, uy = F(u[0]), F(u[1])
    l2 = F(length) ** 2
    return ((l2 * ux * ux, l2 * ux * uy), (l2 * ux * uy, l2 * uy * uy))


def diag_cov(a, b):
    return ((F(a), F(0)), (F(0), F(b)))


# ---------------------------------------------------------------------------
# 1-D point-cloud OT (exact, sorted coupling) for the compression census.
# ---------------------------------------------------------------------------

def point_cloud_ot2(xs, ys):
    """Squared W2 between two equal-size 1-D empirical distributions."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("need equal non-empty point sets")
    xs = sorted(F(x) for x in xs)
    ys = sorted(F(y) for y in ys)
    return sum((x - y) ** 2 for x, y in zip(xs, ys)) / len(xs)
