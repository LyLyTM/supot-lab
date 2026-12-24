"""Benchmark tables for supot-lab.  Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F

from supot.core import (Component, GMM, bures2_diag_approx, bures2_exact,
                        diag_cov, gmm_ot, margin, matching_cost, nn_accuracy,
                        point_cloud_ot2, rank1_cov)


def make(s, n):
    """2-component GMM: signal coordinate s, nuisance centre n."""
    return GMM([Component(F(1, 2), (s, n - 1), (F(1, 2), F(1, 2))),
                Component(F(1, 2), (s, n + 1), (F(1, 2), F(1, 2)))])


def test_set():
    out = []
    for lab, centre in [("A", -1), ("B", 1)]:
        for j in [F(i, 2) for i in range(-3, 4)]:
            for n in range(-4, 5):
                out.append((lab, make(centre + j, F(n))))
    return out


def pct(correct, total):
    return f"{correct}/{total} = {100.0 * correct / total:.2f}%"


def table1():
    print("== 1. Learned metric vs Euclidean: nuisance coverage in train ==")
    test = test_set()
    scenarios = [
        ("same nuisance grid both classes", [-2, 2], [-2, 2]),
        ("offset grids A{-3,1} B{-1,3}", [-3, 1], [-1, 3]),
        ("one train sample per class", [-2], [2]),
        ("sparse A / dense B", [-4, 4], [-2, 0, 2]),
    ]
    for name, an, bn in scenarios:
        train = ([("A", make(F(-1), F(n))) for n in an]
                 + [("B", make(F(1), F(n))) for n in bn])
        row = []
        for w in [(1, 1), (2, 1), (4, 1), (1, 0), (1, 2)]:
            row.append(f"w={w}: {pct(*nn_accuracy(train, test, [F(x) for x in w]))}")
        print(f"{name:38s} " + " | ".join(row))
    for h in [1, 2, 4, 8]:
        an = list(range(-4, 5, h))
        bn = [x + F(h, 2) for x in range(-4, 5, h)]
        train = ([("A", make(F(-1), F(n))) for n in an]
                 + [("B", make(F(1), F(n))) for n in bn if -4 <= n <= 4])
        print(f"train nuisance spacing {h} (n={len(train)}): "
              f"Euclidean {pct(*nn_accuracy(train, test, [F(1), F(1)]))}, "
              f"signal-only {pct(*nn_accuracy(train, test, [F(1), F(0)]))}")


def table2():
    print("\n== 2. Margin landscape w=(u,1-u), offset-grid train ==")
    test = test_set()
    train = ([("A", make(F(-1), F(n))) for n in [-3, 1]]
             + [("B", make(F(1), F(n))) for n in [-1, 3]])
    for i in range(11):
        u = F(i, 10)
        print(f"u={str(u):>4s} margin={str(margin(train, [u, 1 - u])):>6s} "
              f"test {pct(*nn_accuracy(train, test, [u, 1 - u]))}")


def table3():
    print("\n== 3. Spurious nuisance: margin objective picks the wrong axis ==")
    test = test_set()
    train = ([("A", make(F(-1), F(n))) for n in [-3, -1]]
             + [("B", make(F(1), F(n))) for n in [1, 3]])
    for i in range(11):
        u = F(i, 10)
        print(f"u={str(u):>4s} margin={str(margin(train, [u, 1 - u])):>5s} "
              f"test {pct(*nn_accuracy(train, test, [u, 1 - u]))}")
    for lam in [F(0), F(1), F(2), F(5), F(10), F(20)]:
        vals = [(margin(train, [F(i, 20), 1 - F(i, 20)])
                 - lam * (F(i, 20) ** 2 + (1 - F(i, 20)) ** 2), F(i, 20))
                for i in range(21)]
        best_val, best_u = max(vals)
        print(f"Frobenius-style reg lambda={lam}: best u={best_u} "
              f"(objective {best_val}), test "
              f"{pct(*nn_accuracy(train, test, [best_u, 1 - best_u]))}")
    print("scale invariance: margin w=(1,1) =",
          margin(train, [F(1), F(1)]), ", w=(10,10) =",
          margin(train, [F(10), F(10)]))


def table4():
    print("\n== 4. Mass splitting: OT vs weight-blind component matching ==")
    print("components at 0 and 10; source weights (p,1-p), target (1-p,p)")
    for p in [F(i, 8) for i in range(1, 8)]:
        g = GMM([Component(p, (0,), (0,)), Component(1 - p, (10,), (0,))])
        h = GMM([Component(1 - p, (0,), (0,)), Component(p, (10,), (0,))])
        print(f"p={str(p):>4s} OT={gmm_ot(g, h, [F(1)])[0]} "
              f"weight-blind matching={matching_cost(g, h, [F(1)])}")


def table5():
    print("\n== 5. Moment collapse hides mixture structure ==")
    mix = GMM([Component(F(1, 2), (-2,), (0,)),
               Component(F(1, 2), (2,), (0,))])
    single = GMM([Component(1, (0,), (2,))])
    skewed = GMM([Component(F(1, 5), (-4,), (0,)),
                  Component(F(4, 5), (1,), (0,))])
    for name, g, h in [("bimodal +-2 vs single N(0,4)", mix, single),
                       ("bimodal +-2 vs skewed same mean/var", mix, skewed)]:
        print(f"{name}: moments {g.moment_matched()} vs {h.moment_matched()}, "
              f"component OT={gmm_ot(g, h, [F(1)])[0]}")


def table6():
    print("\n== 6. Diagonal approximation: blind to correlation sign ==")
    ident = diag_cov(1, 1)
    print("rank-1 covariance length 5, direction u, vs identity "
          "(exact is rotation-invariant):")
    for u in [(1, 0), (F(3, 5), F(4, 5)), (F(5, 13), F(12, 13)),
              (F(8, 17), F(15, 17)), (F(20, 29), F(21, 29)), (0, 1)]:
        s = rank1_cov(5, u)
        print(f"  u={u}: exact={bures2_exact(s, ident)} "
              f"diag={bures2_diag_approx(s, ident)}")
    s = ((F(25), F(24)), (F(24), F(25)))
    s_flip = ((F(25), F(-24)), (F(-24), F(25)))
    print(f"corr +24/25 vs corr -24/25: exact={bures2_exact(s, s_flip)} "
          f"diag={bures2_diag_approx(s, s_flip)}")
    u = (F(3, 5), F(4, 5))
    ref = rank1_cov(5, u)
    pairs = []
    triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25),
               (20, 21, 29), (12, 35, 37), (9, 40, 41)]
    for a, b, c in triples:
        for sx in (1, -1):
            for sy in (1, -1):
                for swap in (False, True):
                    x, y = (b, a) if swap else (a, b)
                    v = (F(sx * x, c), F(sy * y, c))
                    t = rank1_cov(5, v)
                    pairs.append((bures2_exact(ref, t),
                                  bures2_diag_approx(ref, t)))
    blind = sum(1 for e, d in pairs if d == 0 and e > 0)
    flips = sum(1 for i in range(len(pairs)) for j in range(i + 1, len(pairs))
                if (pairs[i][0] - pairs[j][0])
                * (pairs[i][1] - pairs[j][1]) < 0)
    total = len(pairs) * (len(pairs) - 1) // 2
    print(f"census {len(pairs)} rank-1 candidates vs fixed reference: "
          f"diag=0 but exact>0 in {blind}, max error "
          f"{max(e - d for e, d in pairs)}, ranking flips {flips}/{total} "
          f"= {100.0 * flips / total:.2f}%")


def table7():
    print("\n== 7. Representation dependence and compression ==")
    fit1 = GMM([Component(F(1, 2), (-2,), (1,)),
                Component(F(1, 2), (2,), (1,))])
    fit2 = GMM([Component(F(1, 4), (x,), (0,)) for x in (-3, -1, 1, 3)])
    fit3 = GMM([Component(F(1, 2), (0,), (2,)),
                Component(F(1, 2), (0,), (2,))])
    other = GMM([Component(F(1, 2), (-1,), (1,)),
                 Component(F(1, 2), (3,), (1,))])
    print("same points {-3,-1,1,3}, three GMM representations; "
          "OT to a shifted mixture:")
    for name, fit in [("2 comps mean+-2 std1", fit1),
                      ("4 point comps", fit2),
                      ("2 comps mean0 std2", fit3)]:
        print(f"  {name}: OT={gmm_ot(fit, other, [F(1)])[0]}, "
              f"distance to first representation="
              f"{gmm_ot(fit, fit1, [F(1)])[0]}")
    print("point-cloud OT of the points vs themselves shifted by 1:",
          point_cloud_ot2([F(-3), F(-1), F(1), F(3)],
                          [F(-2), F(0), F(2), F(4)]))
    for n_points, k in [(100, 4), (1000, 8), (10000, 16)]:
        print(f"cost-matrix entries: {n_points} points -> {n_points ** 2}, "
              f"{k} components -> {k ** 2} "
              f"({n_points ** 2 // k ** 2}x fewer)")


def table8():
    print("\n== 8. Latent projection mixing and signal channels ==")
    test = test_set()
    train = ([("A", make(F(-1), F(n))) for n in [-3, 1]]
             + [("B", make(F(1), F(n))) for n in [-1, 3]])

    def proj(g, a):
        return GMM([Component(c.weight, (c.mean[0] + a * c.mean[1],),
                              (c.std[0],)) for c in g.components])

    for a in [F(0), F(1, 4), F(1, 2), F(1), F(2), F(-1, 2)]:
        acc = nn_accuracy([(l, proj(g, a)) for l, g in train],
                          [(l, proj(g, a)) for l, g in test], [F(1)])
        print(f"1-D projection signal + ({a})*nuisance: {pct(*acc)}")

    def make_std(sd, n):
        return GMM([Component(F(1, 2), (0, n - 1), (sd, F(1, 2))),
                    Component(F(1, 2), (0, n + 1), (sd, F(1, 2)))])

    tr = ([("A", make_std(F(1, 2), F(n))) for n in [-3, 1]]
          + [("B", make_std(F(2), F(n))) for n in [-1, 3]])
    te = [(lab, make_std(sd, F(n)))
          for lab, sd in [("A", F(1, 2)), ("B", F(2))] for n in range(-4, 5)]
    for w in [(1, 1), (1, 0), (0, 1)]:
        print(f"signal in component std only, w={w}: "
              f"{pct(*nn_accuracy(tr, te, [F(x) for x in w]))}")

    def make_wt(p, n):
        return GMM([Component(p, (-2, n), (F(1, 2), F(1, 2))),
                    Component(1 - p, (2, n), (F(1, 2), F(1, 2)))])

    tr = ([("A", make_wt(F(3, 4), F(n))) for n in [-3, 1]]
          + [("B", make_wt(F(1, 4), F(n))) for n in [-1, 3]])
    te = [(lab, make_wt(p, F(n)))
          for lab, p in [("A", F(3, 4)), ("B", F(1, 4))]
          for n in range(-4, 5)]
    for w in [(1, 1), (1, 0), (0, 1)]:
        print(f"signal in component weights only, w={w}: "
              f"{pct(*nn_accuracy(tr, te, [F(x) for x in w]))}")


if __name__ == "__main__":
    for table in [table1, table2, table3, table4, table5, table6,
                  table7, table8]:
        table()
