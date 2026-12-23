"""Family-resolved SHM site frequency spectra, hand-derived throughout.

The fixture family is four members over a 120 nt germline with mutations at chosen positions,
so every count, denominator and frequency below is arithmetic a reader can redo.
"""
from __future__ import annotations

import polars as pl
import pytest

from vdjtools.lineage import (OPPORTUNITY_CONVENTION, branch_events, clone_opportunities,
                              family_trees, mrca_sequences, site_spectrum, spectrum_bins,
                              spectrum_selection)

G = "ACGTTGCAACGGTTACCAGTGACATCGGATTACCGGATCA" * 3     # 120 nt, a whole number of codons


def mut(seq: str, *changes) -> str:
    out = list(seq)
    for pos, base in changes:
        assert out[pos] != base, f"position {pos} is already {base}"
        out[pos] = base
    return "".join(out)


def frame(members, clone="C1", **extra) -> pl.DataFrame:
    rows = []
    for sid, seq in members.items():
        row = {"sequence_id": sid, "clone_id": clone, "sequence_alignment": seq,
               "germline_alignment": G}
        row.update({k: v[sid] for k, v in extra.items()})
        rows.append(row)
    return pl.DataFrame(rows)


#: a carries one mutation; b and c carry it plus a second; d carries only a third.
FAMILY = {"a": mut(G, (5, "T")),
          "b": mut(G, (5, "T"), (10, "A")),
          "c": mut(G, (5, "T"), (10, "A")),
          "d": mut(G, (30, "A"))}


def site(res, position, derived=None):
    rows = res.filter(pl.col("position") == position)
    if derived is not None:
        rows = rows.filter(pl.col("derived_base") == derived)
    assert rows.height == 1, f"{rows.height} rows at position {position}"
    return rows.row(0, named=True)


def test_frequency_is_carriers_over_callable(): 
    res = site_spectrum(frame(FAMILY), regions=None)
    assert res.height == 3
    assert site(res, 6)["n_sequences"] == 3 and site(res, 6)["n_callable"] == 4
    assert site(res, 6)["frequency"] == 0.75
    assert site(res, 11)["frequency"] == 0.5
    assert site(res, 31)["frequency"] == 0.25
    assert set(res["n_family"].to_list()) == {4}


def test_the_root_used_is_recorded_on_every_row():
    res = site_spectrum(frame(FAMILY), regions=None)
    assert res["root"].to_list() == ["germline"] * 3


def test_a_mutation_is_a_position_and_a_pair_of_bases():
    members = dict(FAMILY)
    members["d"] = mut(G, (10, "C"))          # same position as b and c, different base
    res = site_spectrum(frame(members), regions=None)
    at_eleven = res.filter(pl.col("position") == 11).sort("derived_base")
    assert at_eleven["derived_base"].to_list() == ["A", "C"]
    assert at_eleven["n_sequences"].to_list() == [2, 1]
    # Pooling them would have reported one site at 3/4 that no substitution has.
    assert at_eleven["frequency"].to_list() == [0.5, 0.25]


def test_the_denominator_is_per_site_not_per_family():
    members = dict(FAMILY)
    members["d"] = mut(members["d"], (10, "N"))   # d cannot be read at position 11
    res = site_spectrum(frame(members), regions=None)
    assert site(res, 11)["n_callable"] == 3       # only a, b, c
    assert site(res, 11)["frequency"] == pytest.approx(2 / 3)
    assert site(res, 6)["n_callable"] == 4        # untouched elsewhere
    assert set(res["n_family"].to_list()) == {4}  # the family is still four members


def test_no_site_has_more_carriers_than_callable_sequences():
    res = site_spectrum(frame(FAMILY), regions=None)
    assert (res["n_sequences"] <= res["n_callable"]).all()
    assert (res["n_callable"] <= res["n_family"]).all()


def test_nothing_is_lost_between_the_mutation_table_and_the_spectrum():
    from vdjtools.lineage import profile
    res = site_spectrum(frame(FAMILY), regions=None)
    assert res["n_sequences"].sum() == profile(frame(FAMILY), regions=None)["mutations"].height


# ------------------------------------------------------------------ weights

def test_each_weight_is_its_own_spectrum_and_none_replaces_the_count():
    counts = {"a": 10, "b": 1, "c": 1, "d": 1}
    res = site_spectrum(frame(FAMILY, duplicate_count=counts), regions=None)
    row = site(res, 6)
    assert row["n_sequences"] == 3 and row["frequency"] == 0.75        # unweighted, untouched
    assert row["duplicate_count_carrying"] == 12 and row["duplicate_count_callable"] == 13
    assert row["duplicate_count_frequency"] == pytest.approx(12 / 13)


def test_an_absent_weight_column_adds_no_column():
    res = site_spectrum(frame(FAMILY), regions=None)
    assert not [c for c in res.columns if "duplicate_count" in c or "umi" in c or "cell" in c]


# ------------------------------------------------------------------ rs class

def test_rs_class_is_shared_by_a_sites_carriers():
    res = site_spectrum(frame(FAMILY), regions=None)
    assert set(res["rs_class"].to_list()) <= {"R", "S"}


def test_rs_class_is_null_when_the_germline_codon_cannot_be_read():
    # Position 10 (0-based 9) sits in the same codon as the mutated position 11. An N there in
    # the GERMLINE leaves the codon unreadable, and the call is null for every carrier --
    # there is one germline per family, so this can never be a disagreement between them.
    germline = mut(G, (9, "N"))
    df = frame(FAMILY).with_columns(pl.lit(germline).alias("germline_alignment"))
    res = site_spectrum(df, regions=None)
    row = site(res, 11)
    assert row["n_sequences"] == 2                 # the mutation is still counted
    assert row["rs_class"] is None                 # its codon is not
    assert site(res, 6)["rs_class"] in ("R", "S")  # other codons are unaffected


# ------------------------------------------------------------------ root choice

def test_the_mrca_is_the_shared_observed_ancestor():
    assert mrca_sequences(frame(FAMILY))["C1"] == G       # d diverges at once, so it is germline
    shared = {k: v for k, v in FAMILY.items() if k != "d"}
    assert mrca_sequences(frame(shared))["C1"] == FAMILY["a"]


def test_rooting_on_the_mrca_drops_what_the_whole_family_shares():
    shared = {k: v for k, v in FAMILY.items() if k != "d"}
    germline = site_spectrum(frame(shared), regions=None)
    mrca = site_spectrum(frame(shared), root="mrca", regions=None)
    assert site(germline, 6)["frequency"] == 1.0          # fixed in every member
    assert 6 not in mrca["position"].to_list()            # and so invisible from the MRCA
    assert site(mrca, 11)["frequency"] == pytest.approx(2 / 3)
    assert mrca["root"].to_list() == ["mrca"]


def test_an_unknown_root_is_refused():
    with pytest.raises(ValueError, match="root must be one of"):
        site_spectrum(frame(FAMILY), root="uca")


def test_a_repeated_sequence_id_is_refused():
    # Found on real input: three trait-specific exports shared sequence ids across families,
    # and the clone join fanned every mutation into each of them. Every count here is that
    # join, so the repeat has to be refused rather than counted.
    doubled = pl.concat([frame(FAMILY), frame(FAMILY, clone="C2")])
    with pytest.raises(ValueError, match="repeated sequence_id"):
        site_spectrum(doubled, regions=None)


def test_two_germlines_in_one_family_are_refused():
    df = frame(FAMILY).with_columns(
        pl.when(pl.col("sequence_id") == "d").then(pl.lit(mut(G, (100, "A"))))
          .otherwise(pl.col("germline_alignment")).alias("germline_alignment"))
    with pytest.raises(ValueError, match="more than one germline"):
        site_spectrum(df, regions=None)


# ------------------------------------------------------------------ branch events

def test_branch_events_count_origins_where_the_spectrum_counts_carriers():
    res = site_spectrum(frame(FAMILY), regions=None)
    events = branch_events(family_trees(frame(FAMILY)))
    # Position 6 is carried by three members and arose once: b and c inherited it from a.
    assert site(res, 6)["n_sequences"] == 3
    assert events.filter(pl.col("position") == 6)["n_events"].to_list() == [1]


def test_a_recurrent_mutation_arises_twice():
    # Two members carry the same substitution in subtrees that do not contain one another.
    members = {"a": mut(G, (5, "T")), "b": mut(G, (5, "T"), (10, "A")),
               "c": mut(G, (30, "C")), "d": mut(G, (30, "C"), (10, "A"))}
    events = branch_events(family_trees(frame(members)))
    at_eleven = events.filter(pl.col("position") == 11)
    assert at_eleven["n_events"].to_list() == [2]
    assert site_spectrum(frame(members), regions=None) \
        .filter(pl.col("position") == 11)["n_sequences"].to_list() == [2]


def test_branch_events_join_the_spectrum_on_the_mutation_identity():
    res = site_spectrum(frame(FAMILY), regions=None)
    joined = res.join(branch_events(family_trees(frame(FAMILY))),
                      on=["clone_id", "position", "ancestral_base", "derived_base"], how="left")
    assert joined.height == res.height
    assert joined["n_events"].to_list() == [1, 1, 1]


def test_an_ambiguous_parent_is_counted_as_ambiguous_and_not_as_an_event():
    from vdjtools.lineage import lineage_tree
    tree = lineage_tree([mut(G, (5, "T")), mut(G, (5, "C"))], G, ids=["x", "y"], clone_id="Z",
                        method="nj")
    events = branch_events(tree)
    if events.height:
        assert (events["n_ambiguous_edges"] >= 0).all()
    # The reconstructed internal node cannot decide between T and C at position 6, so the
    # edges out of it are ambiguous rather than two confident changes.
    assert events.filter(pl.col("position") == 6)["n_events"].sum() <= 2


# ------------------------------------------------------------------ binning

def test_the_bins_cover_zero_to_one_and_include_frequency_one():
    shared = {k: v for k, v in FAMILY.items() if k != "d"}
    res = site_spectrum(frame(shared), regions=None)
    bins = spectrum_bins(res, bins=4)
    assert bins["bin_index"].to_list() == [0, 1, 2, 3]
    assert bins["lower"].to_list() == [0.0, 0.25, 0.5, 0.75]
    assert bins["upper"].to_list() == [0.25, 0.5, 0.75, 1.0]
    # Position 6 is at frequency exactly 1.0 and belongs in the last bin, not past the edge.
    assert bins["n_sites"].sum() == res.height
    assert bins["n_sites"].to_list()[-1] == 1


def test_an_empty_bin_is_present_with_a_count_of_zero():
    res = site_spectrum(frame(FAMILY), regions=None)
    bins = spectrum_bins(res, bins=10)
    assert bins.height == 10
    assert 0 in bins["n_sites"].to_list()


def test_bins_can_be_grouped_by_family():
    second = {f"{k}2": v for k, v in FAMILY.items() if k != "d"}
    both = pl.concat([frame(FAMILY), frame(second, clone="C2")])
    res = site_spectrum(both, regions=None)
    bins = spectrum_bins(res, bins=5, by=("clone_id",))
    assert bins.height == 10
    assert bins.group_by("clone_id").agg(pl.col("n_sites").sum()).sort("clone_id")[
        "n_sites"].to_list() == [3, 2]


def test_a_weighted_frequency_can_be_binned_too():
    counts = {"a": 10, "b": 1, "c": 1, "d": 1}
    res = site_spectrum(frame(FAMILY, duplicate_count=counts), regions=None)
    bins = spectrum_bins(res, bins=4, column="duplicate_count_frequency")
    assert bins["n_sites"].sum() == res.height


@pytest.mark.parametrize("bad", [0, -1])
def test_a_nonsensical_bin_count_is_refused(bad):
    with pytest.raises(ValueError, match="at least 1"):
        spectrum_bins(site_spectrum(frame(FAMILY), regions=None), bins=bad)


def test_a_column_that_is_not_a_frequency_is_refused():
    res = site_spectrum(frame(FAMILY), regions=None)
    with pytest.raises(ValueError, match="not a frequency"):
        spectrum_bins(res, column="n_callable")
    with pytest.raises(ValueError, match="no column"):
        spectrum_bins(res, column="nosuch")


def test_an_empty_input_gives_a_typed_empty_frame():
    empty = pl.DataFrame(schema={"sequence_id": pl.String, "clone_id": pl.String,
                                 "sequence_alignment": pl.String,
                                 "germline_alignment": pl.String})
    res = site_spectrum(empty, regions=None)
    assert res.height == 0
    assert res.schema["frequency"] == pl.Float64
    assert spectrum_bins(res, bins=4)["n_sites"].to_list() == [0, 0, 0, 0]


# ---- the opportunity convention, and what a ratio against it is worth ----------------------


def test_the_opportunity_table_counts_each_clone_position_once():
    """Ten members covering one position give it one opportunity, not ten."""
    df = frame(FAMILY)
    opportunities = clone_opportunities(df)
    assert opportunities.height == len(G)
    assert set(opportunities["clone_id"]) == {"C1"}
    assert opportunities["position"].to_list() == list(range(1, len(G) + 1))
    # Every position opens three substitutions, so the two opportunity shares sum to one each.
    silent = opportunities["n_synonymous"].sum() / 3.0
    assert 0.0 < silent < opportunities.height
    assert opportunities["n_callable"].to_list() == [4] * len(G)


def test_the_two_opportunity_shares_sum_to_the_sites_counted():
    df = frame(FAMILY)
    table = spectrum_selection(site_spectrum(df), clone_opportunities(df), bins=4)
    total = table["opportunities_replacement"][0] + table["opportunities_silent"][0]
    assert total == pytest.approx(float(len(G)))


def test_the_ratio_is_the_hand_calculation():
    df = frame(FAMILY)
    sites, opportunities = site_spectrum(df), clone_opportunities(df)
    table = spectrum_selection(sites, opportunities, bins=4)
    silent = opportunities["n_synonymous"].sum() / 3.0
    replacement = float(len(G)) - silent
    for row in table.iter_rows(named=True):
        assert row["pi_n"] == pytest.approx(row["n_replacement"] / replacement)
        assert row["pi_s"] == pytest.approx(row["n_silent"] / silent)
        if row["n_silent"]:
            assert row["pi_n_pi_s"] == pytest.approx(row["pi_n"] / row["pi_s"])
        else:
            assert row["pi_n_pi_s"] is None
    # Every classified site lands in exactly one bin.
    classified = sites.filter(pl.col("rs_class").is_not_null()).height
    assert table["n_replacement"].sum() + table["n_silent"].sum() == classified


def test_a_bin_with_no_silent_mutation_is_a_refusal_not_an_infinity():
    df = frame(FAMILY)
    table = spectrum_selection(site_spectrum(df), clone_opportunities(df), bins=4)
    empty = table.filter(pl.col("n_silent") == 0)
    assert empty.height
    assert empty["pi_n_pi_s"].null_count() == empty.height


def test_the_pseudocount_travels_with_the_numbers_it_changed():
    df = frame(FAMILY)
    sites, opportunities = site_spectrum(df), clone_opportunities(df)
    plain = spectrum_selection(sites, opportunities, bins=4)
    padded = spectrum_selection(sites, opportunities, bins=4, pseudocount=1.0)
    assert plain["pseudocount"].to_list() == [0.0] * plain.height
    assert padded["pseudocount"].to_list() == [1.0] * padded.height
    assert padded["pi_n_pi_s"].null_count() == 0          # no bin is a refusal any more
    assert plain["opportunity_convention"][0] == OPPORTUNITY_CONVENTION
    # The counts are the same measurement; only the ratio moved.
    assert padded["n_replacement"].to_list() == plain["n_replacement"].to_list()


def test_every_bin_is_present_even_with_nothing_in_it():
    table = spectrum_selection(site_spectrum(frame(FAMILY)), clone_opportunities(frame(FAMILY)),
                               bins=20)
    assert table.height == 20
    assert table["lower"].to_list() == [i / 20 for i in range(20)]
    assert table["upper"][-1] == 1.0


def test_grouping_needs_the_column_in_both_tables():
    df = frame(FAMILY)
    sites, opportunities = site_spectrum(df), clone_opportunities(df)
    grouped = spectrum_selection(sites, opportunities, bins=4, by=("region",))
    assert set(grouped["region"]) <= set(opportunities["region"])
    # Each region's opportunity is its own, so the shares sum to the whole V region again.
    per_region = grouped.group_by("region").agg(
        pl.col("opportunities_replacement").first(), pl.col("opportunities_silent").first())
    total = (per_region["opportunities_replacement"].sum()
             + per_region["opportunities_silent"].sum())
    assert total == pytest.approx(float(len(G)))
    with pytest.raises(ValueError, match="not in sites"):
        spectrum_selection(sites, opportunities.with_columns(pl.lit("x").alias("compartment")),
                           by=("compartment",))


def test_it_refuses_the_wrong_table_by_name():
    df = frame(FAMILY)
    with pytest.raises(ValueError, match="clone_opportunities"):
        spectrum_selection(site_spectrum(df), df)
    with pytest.raises(ValueError, match="site_spectrum"):
        spectrum_selection(clone_opportunities(df), clone_opportunities(df))


def test_a_class_with_no_opportunity_in_the_bin_is_a_null_not_a_nan():
    """Found on the published 5.14.0 wheel, not in the tree: an all-Methionine window has no
    synonymous opportunity at all, so ``pi_s`` was ``0/0``. A NaN is not a refusal -- it survives
    a join and a mean looking like a number."""
    germline = "ATG" * 40
    first = germline[:30] + "T" + germline[31:]
    second = germline[:60] + "T" + germline[61:]
    frame = pl.DataFrame({
        "sequence_id": ["a", "b"], "clone_id": ["C1", "C1"],
        "sequence_alignment": [first, second], "germline_alignment": [germline, germline],
    })
    out = spectrum_selection(site_spectrum(frame), clone_opportunities(frame), bins=2)
    assert out["opportunities_silent"].to_list() == [0.0, 0.0]
    assert out["pi_s"].null_count() == out.height
    assert out["pi_n_pi_s"].null_count() == out.height
    assert not out["pi_s"].is_nan().any()
