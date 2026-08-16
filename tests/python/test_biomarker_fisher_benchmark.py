"""Fisher ``two-sided-minlike`` throughput on a k-mer x k-mer contingency screen.

Guarded; off by default. Run with::

    RUN_BENCHMARK=1 pytest tests/python/test_biomarker_fisher_benchmark.py -s

The grid screen is the case that made this branch unusable: every cell has its own
``(n, a+c, a+b)`` triple, so the per-support pmf is never amortised. The pre-optimisation
kernel is carried inline (verbatim, using ``scipy.stats.hypergeom.pmf``) so both run in one
process on identical tables and the speedup is a measurement rather than a recollection.

Wall time via ``time.perf_counter``, peak RSS via ``resource.getrusage``. Kept small enough
that the legacy kernel — which is the slow half — stays inside the fast-benchmark budget.
"""
import os
import resource
import time

import numpy as np
import pytest
from scipy.stats import hypergeom

pytestmark = pytest.mark.skipif(not os.getenv("RUN_BENCHMARK"),
                                reason="set RUN_BENCHMARK=1 to run")

from vdjtools.biomarker.stats import _MINLIKE_RELERR, fisher_p  # noqa: E402
from vdjtools.biomarker.stats import _two_sided_minlike as _new  # noqa: E402

GRIDS = [(20, 20), (40, 40), (67, 67)]      # 400 / 1600 / 4489 cells
N_TOTAL = 55_728


def _legacy_minlike(a, n, n_pos, present):
    """The kernel as of 3.9.1: one ``hypergeom.pmf`` over each group's whole support."""
    out = np.zeros(a.shape, dtype=np.float64)
    flat_a, flat_out = a.reshape(-1), out.reshape(-1)
    keys = np.stack([n.reshape(-1), n_pos.reshape(-1), present.reshape(-1)], axis=-1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    for g, (gn, gk, gd) in enumerate(uniq):
        sel = inv == g
        lo, hi = max(0, gd - (gn - gk)), min(gk, gd)
        pmf = hypergeom.pmf(np.arange(lo, hi + 1), gn, gk, gd)
        order = np.argsort(pmf, kind="stable")
        cum = np.cumsum(pmf[order])
        idx = np.searchsorted(pmf[order], hypergeom.pmf(flat_a[sel], gn, gk, gd)
                              * _MINLIKE_RELERR, side="right")
        flat_out[sel] = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0.0)
    return np.minimum(out, 1.0)


def _grid(n_row, n_col, n, seed=0):
    """A k-mer x k-mer co-occurrence grid flattened to one 2x2 table per cell."""
    rng = np.random.default_rng(seed)
    joint = rng.multinomial(n, np.outer(rng.dirichlet(np.full(n_row, 0.7)),
                                        rng.dirichlet(np.full(n_col, 0.7))).ravel())
    joint = joint.reshape(n_row, n_col)
    a = joint
    b = joint.sum(axis=1, keepdims=True) - a
    c = joint.sum(axis=0, keepdims=True) - a
    return (a.ravel(), b.ravel(), c.ravel(), (n - a - b - c).ravel())


def _timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return time.perf_counter() - t0, out


def test_minlike_grid_throughput():
    rows = []
    for n_row, n_col in GRIDS:
        a, b, c, d = _grid(n_row, n_col, N_TOTAL)
        n, n_pos, present = a + b + c + d, a + c, a + b
        t_old, p_old = _timed(_legacy_minlike, a, n, n_pos, present)
        t_new, p_new = _timed(_new, a, n, n_pos, present)
        t_ts, _ = _timed(lambda: fisher_p(a, b, c, d, alternative="two-sided"))
        dev = np.max(np.abs(p_new - p_old) / np.maximum(p_old, 1e-300))
        rows.append((n_row * n_col, t_old, t_new, t_old / t_new, t_ts, dev))
        assert dev < 1e-9, f"{n_row}x{n_col} grid: minlike drifted from the 3.9.1 kernel"
        assert t_new < t_old

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"\nfisher_p two-sided-minlike, k-mer x k-mer grid, n = {N_TOTAL}")
    print(f"{'cells':>7} {'3.9.1 (s)':>10} {'now (s)':>9} {'speedup':>8} "
          f"{'two-sided (s)':>14} {'max rel dev':>12}")
    for cells, t_old, t_new, sp, t_ts, dev in rows:
        print(f"{cells:>7} {t_old:>10.2f} {t_new:>9.3f} {sp:>7.0f}x "
              f"{t_ts:>14.3f} {dev:>12.1e}")
    print(f"peak RSS {peak_mb:.0f} MB")
