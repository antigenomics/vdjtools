"""Selection: the expectation, the sign, and what it refuses to report."""
from __future__ import annotations

import math

import polars as pl
import pytest

from vdjtools.lineage.mutations import profile
from vdjtools.lineage.selection import expected_replacement, selection
from vdjtools.lineage.targeting import TargetingModel


def frame(pairs):
    return pl.DataFrame({
        "sequence_id": [f"s{i}" for i in range(len(pairs))],
        "sequence_alignment": [o for o, _ in pairs],
        "germline_alignment": [g for _, g in pairs],
    })


def test_expected_replacement_is_the_nonsynonymous_share_of_the_three_substitutions():
    # ATG (Met) has no synonymous alternative anywhere, so every substitution is a replacement.
    t = profile(frame([("ATGATG", "ATGATG")]), regions=None)
    e = expected_replacement(t["opportunities"])
    assert set(e["p_replacement"].to_list()) == {1.0}


def test_a_fourfold_degenerate_position_expects_no_replacement():
    # CTG third position: CTA/CTC/CTT are all Leu, so all three substitutions are silent.
    t = profile(frame([("CTGCTG", "CTGCTG")]), regions=None)
    e = expected_replacement(t["opportunities"])
    by_pos = dict(zip(e["position"].to_list(), e["p_replacement"].to_list()))
    assert by_pos[3] == pytest.approx(0.0)
    assert by_pos[6] == pytest.approx(0.0)
    assert by_pos[1] == pytest.approx(2 / 3)     # CTG -> TTG/ATG/GTG: TTG is Leu, two are not


def test_without_a_model_every_position_weighs_the_same():
    t = profile(frame([("ATGCTG", "ATGCTG")]), regions=None)
    assert set(expected_replacement(t["opportunities"])["weight"].to_list()) == {1.0}


def test_a_model_reweights_positions_and_an_uncovered_context_is_dropped_from_the_expectation():
    germ = "AAACCCGGGTTTAAACCCGGGTTT"
    t = profile(frame([(germ, germ)]), regions=None)
    model = TargetingModel(name="tiny",
                           mutability=pl.DataFrame({"context_5mer": ["CGGGT"],
                                                    "mutability": [3.0]}),
                           substitution=pl.DataFrame(schema={"context_5mer": pl.String,
                                                             "to_base": pl.String}))
    e = expected_replacement(t["opportunities"], model)
    assert set(e.filter(pl.col("context_5mer") == "CGGGT")["weight"].to_list()) == {3.0}
    assert e.filter(pl.col("context_5mer") == "AAACC")["weight"].null_count() > 0


def test_sigma_is_zero_when_observed_replacement_odds_match_the_expectation():
    # Build a germline where exactly half of all substitutions are replacements, then observe
    # mutations in that same proportion. Expectation and observation agree, so sigma is 0.
    germ = "CTGCTGCTGCTGCTGCTGCTGCTG"
    t_opp = profile(frame([(germ, germ)]), regions=None)
    e = expected_replacement(t_opp["opportunities"])
    pe = (e["p_replacement"] * e["weight"]).sum() / e["weight"].sum()
    assert 0 < pe < 1
    rows = []
    n = 400
    n_r = round(n * pe)
    for i in range(n):
        obs = list(germ)
        # position 1 of a CTG codon is a replacement (CTG->CCG, Pro); position 3 is silent.
        obs[1 if i < n_r else 2] = "C" if i < n_r else "A"
        rows.append(("".join(obs), germ))
    t = profile(frame(rows), regions=None)
    s = selection(t, by=())
    assert s.height == 1
    assert s["sigma"][0] == pytest.approx(0.0, abs=0.06)
    assert s["sigma_low"][0] < 0 < s["sigma_high"][0]


def test_sigma_is_positive_when_replacements_exceed_the_expectation():
    germ = "CTGCTGCTGCTGCTGCTGCTGCTG"
    rows = []
    for i in range(100):
        obs = list(germ)
        obs[1] = "C"                      # always a replacement
        if i < 10:
            obs[2] = "A"                  # a few silent ones so the odds are finite
        rows.append(("".join(obs), germ))
    s = selection(profile(frame(rows), regions=None), by=())
    assert s["sigma"][0] > 0
    assert s["sigma_low"][0] > 0


def test_sigma_is_negative_when_replacements_are_rarer_than_expected():
    germ = "CTGCTGCTGCTGCTGCTGCTGCTG"
    rows = []
    for i in range(100):
        obs = list(germ)
        obs[2] = "A"                      # silent
        if i < 5:
            obs[1] = "C"                  # a few replacements
        rows.append(("".join(obs), germ))
    s = selection(profile(frame(rows), regions=None), by=())
    assert s["sigma"][0] < 0
    assert s["sigma_high"][0] < 0


def test_a_group_with_no_silent_mutations_gets_a_null_sigma_not_an_infinity():
    germ = "CTGCTGCTGCTGCTGCTGCTGCTG"
    rows = []
    for _ in range(20):
        obs = list(germ); obs[1] = "C"
        rows.append(("".join(obs), germ))
    s = selection(profile(frame(rows), regions=None), by=())
    assert s["observed_s"][0] == 0
    assert s["sigma"][0] is None
    # The group must still be present -- a group that vanishes cannot be noticed.
    assert s["observed_r"][0] == 20


def test_grouping_by_region_reports_each_region_separately():
    germ = "CTG" * 120                       # 360 nt, spans several IMGT V regions
    rows = []
    for i in range(30):
        obs = list(germ); obs[1] = "C"; obs[200] = "A"
        rows.append(("".join(obs), germ))
    s = selection(profile(frame(rows)), by=("region",))
    assert "fwr1" in s["region"].to_list()
    assert s.height > 1
    assert (s["observed_r"] + s["observed_s"]).sum() > 0


def test_an_unknown_grouping_key_is_refused_by_name():
    t = profile(frame([("CTGCTG", "CTGCTG")]), regions=None)
    with pytest.raises(ValueError, match="nonsuch"):
        selection(t, by=("nonsuch",))


def test_the_expectation_reports_how_much_the_model_could_not_weight():
    germ = "AAACCCGGGTTTAAACCCGGGTTT"
    obs = list(germ); obs[7] = "A"
    t = profile(frame([("".join(obs), germ)]), regions=None)
    model = TargetingModel(name="tiny",
                           mutability=pl.DataFrame({"context_5mer": ["CGGGT"],
                                                    "mutability": [3.0]}),
                           substitution=pl.DataFrame(schema={"context_5mer": pl.String,
                                                             "to_base": pl.String}))
    s = selection(t, model=model, by=())
    assert s["n_positions_unweighted"][0] > 0
    assert s["n_positions"][0] > 0


def test_sigma_is_the_log_odds_ratio_it_claims_to_be():
    germ = "CTGCTGCTGCTGCTGCTGCTGCTG"
    rows = []
    for i in range(60):
        obs = list(germ)
        obs[1] = "C"
        if i % 3 == 0:
            obs[2] = "A"
        rows.append(("".join(obs), germ))
    t = profile(frame(rows), regions=None)
    s = selection(t, by=())
    r, sil, pe = s["observed_r"][0], s["observed_s"][0], s["expected_r_fraction"][0]
    assert s["sigma"][0] == pytest.approx(math.log((r / sil) / (pe / (1 - pe))))


def test_a_model_fitted_on_these_very_sequences_is_refused():
    # The docstring promises this; a docstring describing behaviour the code lacks is the bug
    # this repo keeps paying for, so the promise is pinned here.
    from vdjtools.lineage.targeting import fit_targeting
    germ = "CTGCTGCTGCTGCTGCTGCTGCTG"
    rows = []
    for i in range(40):
        obs = list(germ); obs[1] = "C"
        if i % 2:
            obs[2] = "A"
        rows.append(("".join(obs), germ))
    t = profile(frame(rows), regions=None)
    m = fit_targeting(t, synonymous_only=False)
    with pytest.raises(ValueError, match="fitted on these very sequences"):
        selection(t, model=m, by=())
    # ... and the escape hatch works, because a demonstration is a legitimate use.
    assert selection(t, model=m, by=(), allow_circular=True).height == 1


def test_a_model_fitted_on_other_sequences_is_accepted():
    from vdjtools.lineage.targeting import fit_targeting
    germ = "CTGCTGCTGCTGCTGCTGCTGCTG"

    def build(prefix, n):
        rows = []
        for i in range(n):
            obs = list(germ); obs[1] = "C"
            if i % 2:
                obs[2] = "A"
            rows.append(("".join(obs), germ))
        f = frame(rows)
        return f.with_columns(("%s_" % prefix + pl.col("sequence_id")).alias("sequence_id"))

    train = profile(build("train", 40), regions=None)
    test = profile(build("test", 40), regions=None)
    m = fit_targeting(train, synonymous_only=False)
    assert selection(test, model=m, by=()).height == 1


def test_a_loaded_model_with_no_provenance_is_not_blocked():
    # A model read from a file records no fingerprint, so it cannot be known to be circular and
    # must not be refused on suspicion.
    model = TargetingModel(name="external",
                           mutability=pl.DataFrame({"context_5mer": ["CTGCT"],
                                                    "mutability": [1.0]}),
                           substitution=pl.DataFrame(schema={"context_5mer": pl.String,
                                                             "to_base": pl.String}))
    assert model.fitted_on == ""
    germ = "CTGCTGCTGCTGCTGCTGCTGCTG"
    rows = []
    for i in range(10):
        obs = list(germ); obs[1] = "C"
        if i % 2:
            obs[2] = "A"
        rows.append(("".join(obs), germ))
    assert selection(profile(frame(rows), regions=None), model=model, by=()).height == 1
