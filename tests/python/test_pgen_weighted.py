"""Weighted-emission Pgen: the two exactness identities, and what they are worth.

A one-hot weight matrix collapses the sum over ancestral junctions onto one sequence, so it must
reproduce :func:`vdjtools.model.pgen.pgen_nt`. A flat matrix of ones weights every ancestor
equally, so it must reproduce the all-``X`` degenerate Pgen. Between them the two pin every place
a nucleotide is placed in the DP: miss one template segment or one insertion step and the first
identity comes back too large, miss a mask and the second does.
"""
from __future__ import annotations

import numpy as np
import pytest

from vdjtools._core import pgen_aa_degenerate as _degenerate
from vdjtools._core import pgen_nt as _core_pgen_nt
from vdjtools.model import (
    BASES,
    load_bundled,
    native,
    pgen_weighted,
    pgen_weighted_batch,
    substitution_weights,
)
from vdjtools.model.generate import generate

# TRB/IGH/TRD: ``pgen_nt`` itself runs this transfer-matrix DP on an in-frame junction, so the
# agreement is bitwise. TRA/TRG: ``pgen_nt`` runs the explicit scenario enumeration instead, a
# different summation order, so the two agree to the last couple of ULPs and no further. That
# gap is between two pre-existing algorithms, not something the weights introduce.
VDJ_LOCI = ("TRB", "IGH", "TRD")
VJ_LOCI = ("TRA", "TRG")


def _one_hot(junction: str) -> np.ndarray:
    weights = np.zeros((len(junction), 4))
    for position, base in enumerate(junction):
        weights[position, BASES.index(base)] = 1.0
    return weights


def _sample(locus: str, n: int = 24):
    model = load_bundled(locus)
    packed, v_index, j_index = native.pack(model)
    rows = []
    for row in generate(model, 4 * n, productive_only=True, seed=11).iter_rows(named=True):
        junction = row["junction_nt"]
        if len(junction) % 3 or set(junction) - set(BASES):
            continue
        rows.append((junction, row["v_call"], row["j_call"]))
        if len(rows) == n:
            break
    return model, packed, v_index, j_index, rows


@pytest.mark.parametrize("locus", VDJ_LOCI)
def test_one_hot_weights_reproduce_pgen_nt_bitwise(locus):
    model, packed, v_index, j_index, rows = _sample(locus)
    assert rows
    for junction, v_call, j_call in rows:
        reference = _core_pgen_nt(
            packed,
            native._encode_observed(junction),
            native._gene_idx(v_index, v_call, "V"),
            native._gene_idx(j_index, j_call, "J"),
        )
        got = pgen_weighted(model, _one_hot(junction), v_call, j_call, stop_free=False)
        assert got == reference, (locus, junction, got, reference)


@pytest.mark.parametrize("locus", VJ_LOCI)
def test_one_hot_weights_reproduce_pgen_nt_to_the_last_ulps(locus):
    model, packed, v_index, j_index, rows = _sample(locus)
    assert rows
    for junction, v_call, j_call in rows:
        reference = _core_pgen_nt(
            packed,
            native._encode_observed(junction),
            native._gene_idx(v_index, v_call, "V"),
            native._gene_idx(j_index, j_call, "J"),
        )
        got = pgen_weighted(model, _one_hot(junction), v_call, j_call, stop_free=False)
        assert got == pytest.approx(reference, rel=1e-13), (locus, junction)


@pytest.mark.parametrize("locus", VDJ_LOCI + VJ_LOCI)
def test_flat_weights_reproduce_the_degenerate_pgen_bitwise(locus):
    model = load_bundled(locus)
    packed, _, _ = native.pack(model)
    for length in (12, 14):
        flat = np.ones((3 * length, 4))
        assert pgen_weighted(model, flat) == _degenerate(packed, ["X"] * length, -1, -1)


def test_a_stop_free_junction_does_not_care_which_convention_is_asked_for():
    model = load_bundled("TRB")
    _, _, _, _, rows = _sample("TRB", n=8)
    for junction, v_call, j_call in rows:
        strict = pgen_weighted(model, _one_hot(junction), v_call, j_call, stop_free=True)
        loose = pgen_weighted(model, _one_hot(junction), v_call, j_call, stop_free=False)
        assert strict == loose


def test_the_sum_is_linear_in_one_positions_weights():
    """The DP contracts a sum of products, so splitting one position's row must split the total."""
    model = load_bundled("TRB")
    _, _, _, _, rows = _sample("TRB", n=1)
    junction, v_call, j_call = rows[0]
    base = _one_hot(junction)
    other = np.zeros_like(base)
    other[:, :] = base
    other[3] = np.roll(base[3], 1)  # the same junction with one position's base moved
    mixed = np.array(base)
    mixed[3] = 0.25 * base[3] + 0.75 * other[3]
    expected = 0.25 * pgen_weighted(model, base, v_call, j_call, stop_free=False) + \
        0.75 * pgen_weighted(model, other, v_call, j_call, stop_free=False)
    assert pgen_weighted(model, mixed, v_call, j_call, stop_free=False) == pytest.approx(
        expected, rel=1e-12
    )


def test_a_zero_distance_substitution_model_is_the_exact_junction():
    model = load_bundled("IGH")
    _, _, _, _, rows = _sample("IGH", n=4)
    for junction, v_call, j_call in rows:
        assert pgen_weighted(model, substitution_weights(junction, 0.0, 1.0), v_call, j_call) == \
            pgen_weighted(model, _one_hot(junction), v_call, j_call)


def test_the_true_ancestor_is_inside_the_smeared_sum_and_outside_the_exact_one():
    """A hypermutated junction is not the junction recombination produced, so scoring it with an
    exact Pgen asks the model for a sequence it never generated. The smeared sum contains the
    ancestor's own term by construction -- that is the whole point -- and strictly exceeds it,
    because every other ancestor contributes too."""
    model = load_bundled("IGH")
    _, _, _, _, rows = _sample("IGH", n=6)
    rng = np.random.default_rng(3)
    for ancestor, v_call, j_call in rows:
        observed = list(ancestor)
        for position in rng.choice(len(ancestor), size=4, replace=False):
            observed[position] = rng.choice([b for b in BASES if b != observed[position]])
        observed = "".join(observed)
        weights = substitution_weights(observed, 0.06, 1.0)
        smeared = pgen_weighted(model, weights, v_call, j_call, stop_free=False)
        ancestor_weight = float(
            np.prod([weights[q, BASES.index(b)] for q, b in enumerate(ancestor)])
        )
        exact = pgen_weighted(model, _one_hot(ancestor), v_call, j_call, stop_free=False)
        assert smeared > exact * ancestor_weight > 0.0


def test_the_batch_is_the_serial_loop_at_every_thread_count():
    model = load_bundled("TRB")
    _, _, _, _, rows = _sample("TRB", n=12)
    mats = [substitution_weights(junction, 0.03, 1.0) for junction, _, _ in rows]
    v_calls = [v for _, v, _ in rows]
    j_calls = [j for _, _, j in rows]
    serial = [pgen_weighted(model, w, v, j) for w, v, j in zip(mats, v_calls, j_calls)]
    for threads in (0, 1, 4):
        assert pgen_weighted_batch(model, mats, v_calls, j_calls, threads=threads) == serial


def test_an_out_of_frame_weight_matrix_is_refused_rather_than_rounded():
    model = load_bundled("TRB")
    with pytest.raises(ValueError, match="not in frame"):
        pgen_weighted(model, np.ones((20, 4)))


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_a_weight_that_is_not_a_finite_nonnegative_number_is_refused(bad):
    model = load_bundled("TRB")
    weights = np.ones((12, 4))
    weights[2, 1] = bad
    with pytest.raises(Exception):
        pgen_weighted(model, weights)


def test_an_unknown_call_raises_rather_than_marginalizing():
    """The ``-1`` trap: an unrecognised V must never silently become the V/J-agnostic answer,
    which on this model is 2.38x the true value and carries no error."""
    model = load_bundled("TRB")
    with pytest.raises(KeyError):
        pgen_weighted(model, np.ones((36, 4)), "TRBV999*01", "TRBJ2-3*01")
    marginal = pgen_weighted(model, np.ones((36, 4)))
    pinned = pgen_weighted(model, np.ones((36, 4)), "TRBV9*01", "TRBJ2-3*01")
    assert marginal > pinned > 0.0
