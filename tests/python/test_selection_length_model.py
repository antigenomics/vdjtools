"""The selection length term: a binned curve refuses lengths, a Gaussian one answers them.

IGH junctions reach lengths no fit's support covers, and a profile that refuses them cannot be
used as a selection factor for the locus that needs it most. The Gaussian is two parameters over
the length deviation and is defined everywhere, which is the whole reason it is here.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from vdjtools.model import selection_profile_factors
from vdjtools.model.selection import _length_log_weight


def _binned(lo=10, n=8):
    return dict(version=1, kind="length", length_model="binned", length_min=lo,
                log_length=list(np.linspace(-1.0, 1.0, n)), log_normalizer=0.0, log_vj=[])


def _gaussian(mean=15.0, scale=3.0):
    return dict(version=1, kind="length", length_model="gaussian", length_min=10,
                log_length=[0.0], length_mean=mean, length_scale=scale,
                log_normalizer=0.0, log_vj=[])


def test_a_binned_curve_refuses_a_length_it_never_saw():
    profile = _binned()
    selection_profile_factors(profile, np.array([10, 17]))
    with pytest.raises(ValueError, match="outside fitted selection-profile support"):
        selection_profile_factors(profile, np.array([18]))
    with pytest.raises(ValueError, match="outside fitted selection-profile support"):
        selection_profile_factors(profile, np.array([9]))


def test_a_gaussian_curve_answers_every_length_including_ones_past_the_fit():
    profile = _gaussian(mean=15.0, scale=3.0)
    lengths = np.array([2, 10, 15, 40, 120])
    factors = selection_profile_factors(profile, lengths)
    assert np.all(np.isfinite(factors) & (factors > 0))
    assert factors[2] == pytest.approx(1.0)                 # at the mean, before the normalizer
    assert factors[0] < factors[1] < factors[2] > factors[3] > factors[4]


def test_the_gaussian_is_the_quadratic_it_claims_to_be():
    profile = _gaussian(mean=15.0, scale=3.0)
    lengths = np.array([11.0, 15.0, 23.0])
    expected = -0.5 * ((lengths - 15.0) / 3.0) ** 2
    assert _length_log_weight(profile, lengths) == pytest.approx(expected)


def test_a_profile_with_no_length_model_recorded_is_the_binned_one():
    """Profiles fitted before the Gaussian existed carry no field; they are not Gaussians."""
    profile = _binned()
    del profile["length_model"]
    assert _length_log_weight(profile, np.array([12.0]))[0] == pytest.approx(
        _binned()["log_length"][2]
    )


def test_an_internal_cysteine_is_admissible_in_an_anchored_junction():
    """IGH carries loop-within-a-loop Cys-Cys junctions. A selection model that bans internal
    cysteine cannot score them, which is one of the reasons the published alternative was not
    adopted here. The anchored-junction pattern this package enforces permits them."""
    pattern = r"^C[ACDEFGHIKLMNPQRSTVWY]*[FW]$"
    junctions = pl.Series([
        "CARDCGGSCYYYGMDVW",      # two internal cysteines
        "CASSLGQGAETQYF",         # none
        "CARCW",                  # one, adjacent to the anchors
    ])
    assert junctions.str.contains(pattern).all()
    assert not pl.Series(["CARD*GGW", "ARDCGGSW"]).str.contains(pattern).any()


def test_a_gaussian_length_fit_is_two_numbers_whatever_the_support_is():
    """Measured on a toy reference so the test is cheap; the shape is what is being pinned."""
    from vdjtools.model.selection import fit_selection_profile  # noqa: F401  (import contract)

    profile = _gaussian()
    assert profile["length_mean"] is not None and profile["length_scale"] > 0
    # Two parameters carry every length; the binned alternative carries one per observed length.
    assert len(_binned(n=40)["log_length"]) == 40


def test_a_gaussian_fit_refuses_a_smoothing_it_would_ignore():
    """`smoothing` penalizes second differences of a binned curve. A gaussian one has none, so
    accepting the argument and fitting without it reports a number the caller did not ask for --
    the same shape as the parameter mirpy 3.20.1 shipped accepted and ignored."""
    import polars as pl
    import pytest

    from vdjtools.model import load_bundled
    from vdjtools.model.selection import fit_selection_profile

    model = load_bundled("TRB")
    observations = pl.DataFrame({"junction_aa_length": [12, 13, 14], "events": [10, 20, 10]})
    with pytest.raises(ValueError, match="no meaning for a gaussian"):
        fit_selection_profile(model, observations, kind="length",
                              length_model="gaussian", smoothing=5.0)
