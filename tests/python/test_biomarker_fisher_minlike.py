"""Characterisation + oracle tests for the ``two-sided-minlike`` Fisher branch.

This branch is the one that has to agree with the outside world (R's ``fisher.test``,
:func:`scipy.stats.fisher_exact`), and its floating-point tie handling at the
"at most as likely as observed" boundary is where naive implementations go wrong. Three
independent pins:

* :data:`GOLDEN` — p-values captured from the implementation **before** the vectorisation
  rewrite, so the rewrite is a pure speed change. Matched to ``rel=1e-9, abs=1e-12``.
* an **exact-rational** brute force (``fractions.Fraction`` + ``math.comb``) over every
  small table — no floating point anywhere in the oracle, so the tie boundary is decided
  exactly. This is the strongest available check.
* :func:`scipy.stats.fisher_exact` on symmetric, skewed, zero-cell, tiny and very large
  margins.
"""
from fractions import Fraction
from math import comb

import numpy as np
import pytest
from scipy.stats import fisher_exact

from vdjtools.biomarker import stats

# (a, b, c, d, p) — p from the pre-rewrite implementation. Covers symmetric and skewed
# margins, zero cells, single-point supports, tiny counts, counts large enough that the
# observed table's likelihood underflows to 0.0, and near-tie tables one step either side
# of the mode.
GOLDEN = [
    # tiny / degenerate supports
    (0, 0, 0, 1, 1.0),
    (1, 0, 0, 0, 1.0),
    (0, 0, 4, 6, 0.9999999999999999),
    (0, 4, 0, 6, 1.0),
    (1, 1, 1, 1, 1.0),
    (2, 0, 0, 2, 0.3333333333333333),
    (0, 2, 2, 0, 0.3333333333333333),
    (1, 0, 0, 1, 1.0),
    (3, 0, 0, 7, 0.008333333333333333),
    (0, 3, 7, 0, 0.008333333333333333),
    # symmetric margins — the support carries exact ties, which the relative-error guard
    # must keep
    (5, 5, 5, 5, 1.0),
    (6, 4, 4, 6, 0.6562817986966594),
    (8, 2, 2, 8, 0.02301413756522116),
    (10, 0, 0, 10, 1.082508822446903e-05),
    (7, 3, 3, 7, 0.1788954079975752),
    (20, 20, 20, 20, 0.9999999999999998),
    (25, 15, 15, 25, 0.04350955419442063),
    (30, 10, 10, 30, 1.4874803071085416e-05),
    # skewed margins
    (8, 1, 2, 9, 0.005477494641581329),
    (1, 8, 9, 2, 0.005477494641581329),
    (12, 7, 40, 60, 0.07888298719049361),
    (3, 17, 45, 35, 0.0009992990074029762),
    (2, 40, 60, 3, 6.025781739374682e-23),
    (15, 5, 100, 200, 0.0003800020935155491),
    (1, 1, 999, 1, 0.003990021954093811),
    (1, 999, 1, 1, 0.003990021954093811),
    # moderate
    (50, 30, 30, 50, 0.0025535999240571426),
    (50, 31, 30, 50, 0.0027163498463733194),
    (100, 900, 120, 880, 0.17440710410433727),
    (7, 993, 20, 980, 0.018369735856899883),
    (250, 250, 260, 240, 0.5691584133790845),
    (13, 187, 25, 175, 0.059511324154373615),
    (400, 100, 380, 120, 0.146835773069458),
    # large counts, incl. the paired-dynamics shape (near-equal but unequal library sizes)
    (5000, 5000, 5000, 5000, 1.0),
    (5000, 5000, 5100, 4900, 0.16146929150845846),
    (20, 40, 199980, 199960, 0.013482386410682933),
    (40, 0, 199960, 201200, 8.05217790303996e-13),
    (20, 20, 199980, 201180, 0.9999999999645013),
    (0, 40, 200000, 201160, 1.8281402012069143e-12),
    (1200, 800, 55000, 56000, 1.6708788707077273e-20),
    (900, 1100, 27000, 26728, 4.1534399254151145e-06),
    # k-mer x k-mer grid shape: n = 55728, both margins unequal
    (37, 812, 1301, 53578, 0.0006079647601294092),
    (5, 1200, 900, 53623, 0.00018260157894039336),
    (0, 1500, 1400, 52828, 3.102069055550957e-17),
    (1500, 0, 0, 54228, 0.0),          # the observed likelihood underflows to 0.0
    (700, 700, 700, 53628, 0.0),       # ditto, deep in the tail
    # one step either side of the mode
    (14, 26, 26, 14, 0.013407788853497506),
    (13, 27, 27, 13, 0.0033887101527464653),
    (20, 20, 21, 19, 0.9999999999999999),
    (20, 20, 19, 21, 1.0),
]

_GA, _GB, _GC, _GD, _GP = (np.array(x) for x in zip(*GOLDEN))


def _minlike_exact(a, b, c, d) -> Fraction:
    """Brute-force minimum-likelihood two-sided p in exact rational arithmetic.

    Sums P(X=k) over every k in the support whose probability is ``<=`` the observed
    table's, comparing ``Fraction``s — so the "at most as likely" boundary is decided
    exactly and no tolerance enters the oracle.
    """
    n, n_pos, present = a + b + c + d, a + c, a + b
    if n == 0:
        return Fraction(1)
    denom = comb(n, present)

    def p(k):
        return Fraction(comb(n_pos, k) * comb(n - n_pos, present - k), denom)

    lo, hi = max(0, present - (n - n_pos)), min(n_pos, present)
    p_obs = p(a)
    probs = [p(k) for k in range(lo, hi + 1)]
    return sum((q for q in probs if q <= p_obs), Fraction(0))


def test_minlike_pins_pre_rewrite_values():
    """The vectorisation must be a pure speed change: same p-values, rel 1e-9."""
    got = stats.fisher_p(_GA, _GB, _GC, _GD, alternative="two-sided-minlike")
    for i, (a, b, c, d, _) in enumerate(GOLDEN):
        assert got[i] == pytest.approx(_GP[i], rel=1e-9, abs=1e-12), (a, b, c, d)


def test_minlike_matches_scipy_on_the_golden_grid():
    got = stats.fisher_p(_GA, _GB, _GC, _GD, alternative="two-sided-minlike")
    for i, (a, b, c, d, _) in enumerate(GOLDEN):
        exp = fisher_exact([[a, b], [c, d]], alternative="two-sided").pvalue
        assert got[i] == pytest.approx(exp, rel=1e-9, abs=1e-12), (a, b, c, d)


@pytest.mark.parametrize("m", [4, 7, 9])
def test_minlike_matches_exact_rational_brute_force(m):
    """Every 2x2 table with cells in ``0..m`` against the exact-rational oracle.

    Exhaustive, so it sweeps zero cells, empty margins, perfectly symmetric margins
    (where the support carries exact ties that must be summed in) and everything between.
    """
    cells = np.arange(m + 1)
    a, b, c, d = (x.ravel() for x in np.meshgrid(cells, cells, cells, cells, indexing="ij"))
    keep = (a + b + c + d) > 0
    a, b, c, d = a[keep], b[keep], c[keep], d[keep]
    got = stats.fisher_p(a, b, c, d, alternative="two-sided-minlike")
    for i in range(a.size):
        exp = float(_minlike_exact(int(a[i]), int(b[i]), int(c[i]), int(d[i])))
        assert got[i] == pytest.approx(exp, rel=1e-12, abs=1e-15), (a[i], b[i], c[i], d[i])


def test_minlike_keeps_the_exact_tie_at_the_boundary():
    """Perfectly symmetric margins: ``pmf(k) == pmf(present - k)`` exactly.

    The mirror of the observed table is *exactly* as likely, so it must be summed in.
    Dropping it would halve p — the failure mode the relative-error guard exists to stop.
    Checked against the exact-rational oracle, which needs no guard at all.
    """
    ks = np.arange(0, 21)
    a, b, c, d = ks, 40 - ks, 40 - ks, ks          # n = 80, both margins exactly 40
    got = stats.fisher_p(a, b, c, d, alternative="two-sided-minlike")
    lower = stats.fisher_p(a, b, c, d, alternative="less")      # P(X <= a)
    for i, k in enumerate(ks):
        exp = float(_minlike_exact(int(k), 40 - int(k), 40 - int(k), int(k)))
        assert got[i] == pytest.approx(exp, rel=1e-12), k
    # Symmetric margins mirror k -> 40 - k, so the qualifying set is exactly
    # [0, k] u [40 - k, 40] and p must be *twice* the lower tail. Losing the tie at the
    # boundary would halve it.
    assert np.allclose(got[:20], 2.0 * lower[:20], rtol=1e-12)
    assert got[20] == pytest.approx(1.0)                        # observed table is the mode


@pytest.mark.parametrize("n", [1_000, 55_728, 1_000_000])
def test_minlike_keeps_the_exact_tie_on_a_wide_support(n):
    """The tie must survive a support wide enough to accumulate rounding.

    The pmf is built by cumulatively summing log term-ratios, so its error grows with the
    *support width*, not with ``n`` directly. Worst case is exactly symmetric margins
    (``n_pos = present = n/2``), which both maximise the support and put the observed table's
    mirror at the far end of it. There the answer is analytically ``2 * P(X <= a)``, so any
    lost tie shows up as a factor of 2. Measured drift is 1.2e-10 at n = 55,728 and 5e-9 at
    n = 2e7 (10-million-point support) — 20x inside the 1e-7 tie tolerance at worst.
    """
    half = n // 2
    a = np.unique((np.linspace(0.0, 0.499, 24) * half).astype(np.int64))
    b = c = half - a
    d = n - a - b - c
    p = stats.fisher_p(a, b, c, d, alternative="two-sided-minlike")
    lower = stats.fisher_p(a, b, c, d, alternative="less")
    live = lower > 0                       # deep-tail tables underflow to 0 in float64
    assert live.any()
    assert np.allclose(p[live], 2.0 * lower[live], rtol=1e-6)
    assert np.all(p[~live] == 0.0)         # and underflow stays consistent, not spurious


@pytest.mark.parametrize("n", [1_000, 55_728, 400_000])
def test_minlike_matches_scipy_on_random_tables(n):
    """Random tables at three totals, including the n = 55728 k-mer-grid scale."""
    rng = np.random.default_rng(n)
    n_pos = rng.integers(1, n, 120)
    present = rng.integers(1, n, 120)
    lo = np.maximum(0, present - (n - n_pos))
    hi = np.minimum(n_pos, present)
    a = lo + (rng.random(120) * (hi - lo + 1)).astype(np.int64)
    a = np.minimum(a, hi)
    b, c = present - a, n_pos - a
    d = n - a - b - c
    got = stats.fisher_p(a, b, c, d, alternative="two-sided-minlike")
    for i in range(a.size):
        exp = fisher_exact([[a[i], b[i]], [c[i], d[i]]], alternative="two-sided").pvalue
        assert got[i] == pytest.approx(exp, rel=1e-9, abs=1e-12), (a[i], b[i], c[i], d[i])


def test_minlike_preserves_input_shape():
    """Scalars stay scalars, 2-D grids stay 2-D — the kernel is shape-preserving."""
    assert stats.fisher_p(8, 1, 2, 9, alternative="two-sided-minlike").shape == ()
    grid = np.arange(6).reshape(2, 3)
    out = stats.fisher_p(grid, 6 - grid, grid + 1, 9 - grid,
                         alternative="two-sided-minlike")
    assert out.shape == (2, 3)
    assert np.all((out >= 0) & (out <= 1))


def test_minlike_is_bounded_and_brackets_the_observed_tail():
    """p in [0, 1], and never below the observed table's own one-sided tail.

    minlike always contains the whole tail on the observed side plus whatever the opposite
    side contributes, so ``min(p_greater, p_less) <= p_minlike <= 1``. It is *not* bounded
    by the doubled smaller tail: on skewed margins the opposite side can contribute more
    mass than the observed tail, which is exactly why the two conventions differ.
    """
    rng = np.random.default_rng(7)
    a, b, c, d = (rng.integers(0, 200, 3000) for _ in range(4))
    ml = stats.fisher_p(a, b, c, d, alternative="two-sided-minlike")
    pg = stats.fisher_p(a, b, c, d, alternative="greater")
    pl = stats.fisher_p(a, b, c, d, alternative="less")
    assert np.all((ml >= 0.0) & (ml <= 1.0))
    assert np.all(ml >= np.minimum(pg, pl) * (1 - 1e-9) - 1e-300)
