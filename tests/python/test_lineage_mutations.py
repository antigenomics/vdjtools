"""Hand-derived SHM profile arithmetic.

Every expectation here is worked out by hand in the test itself, on sequences written in the
test file. No fixture file, no real read: the point of this tier is that a reader can verify the
expected number without running anything, and that nothing internal is in the repository.

The germline used throughout is ``ATGGCCTTT`` = Met-Ala-Phe, so the codon boundaries are at
positions 1-3, 4-6 and 7-9 and every classification below is checkable against the standard
genetic code by eye.
"""
from __future__ import annotations

import polars as pl
import pytest

from vdjtools.lineage.mutations import (IMGT_V_LENGTH, IMGT_V_REGIONS, profile,
                                      profile_summary, region_map)

GERMLINE = "ATGGCCTTT"          # Met Ala Phe


def frame(observed: str, germline: str = GERMLINE, sid: str = "s1") -> pl.DataFrame:
    return pl.DataFrame({"sequence_id": [sid], "sequence_alignment": [observed],
                         "germline_alignment": [germline]})


def test_identical_sequences_have_no_mutations_and_full_denominator():
    t = profile(frame(GERMLINE), regions=None)
    assert t["mutations"].height == 0
    assert t["opportunities"]["callable"].sum() == 9
    assert t["opportunities"]["mask_reason"].null_count() == 9


def test_a_silent_third_position_change_is_classified_S():
    # GCC -> GCT: both alanine, so position 6 is silent.
    t = profile(frame("ATGGCTTTT"), regions=None)
    m = t["mutations"]
    assert m.height == 1
    row = m.row(0, named=True)
    assert row["position"] == 6
    assert (row["germline_base"], row["observed_base"]) == ("C", "T")
    assert (row["codon_index"], row["codon_position"]) == (1, 2)
    assert row["rs_class"] == "S"
    assert row["codon_n_mutations"] == 1


def test_a_first_position_change_that_alters_the_residue_is_classified_R():
    # GCC (Ala) -> CCC (Pro): position 4 is a replacement.
    t = profile(frame("ATGCCCTTT"), regions=None)
    row = t["mutations"].row(0, named=True)
    assert row["position"] == 4
    assert row["rs_class"] == "R"
    assert row["codon_index"] == 1 and row["codon_position"] == 0


def test_two_changes_in_one_codon_are_classified_independently_and_counted():
    # GCC -> CCT. Position 4 alone gives CCC (Pro) = R; position 6 alone gives GCT (Ala) = S.
    # The per-mutation class must not depend on its neighbour, and both must know the codon
    # carries two changes so a caller can regroup under a joint convention if it wants one.
    t = profile(frame("ATGCCTTTT"), regions=None)
    m = t["mutations"].sort("position")
    assert m["position"].to_list() == [4, 6]
    assert m["rs_class"].to_list() == ["R", "S"]
    assert m["codon_n_mutations"].to_list() == [2, 2]


def test_an_observed_ambiguity_is_removed_from_numerator_and_denominator():
    # The canonical reader would have rewritten this N to an A, inventing a G->A transition.
    t = profile(frame("ATGNCCTTT"), regions=None)
    assert t["mutations"].height == 0, "an ambiguity is uncertainty, not a substitution"
    opp = t["opportunities"]
    assert opp["callable"].sum() == 8, "and it is not an opportunity either"
    masked = opp.filter(~pl.col("callable")).row(0, named=True)
    assert masked["position"] == 4 and masked["mask_reason"] == "observed_ambiguous"


def test_a_germline_gap_is_not_callable_and_reports_its_own_reason():
    t = profile(frame("ATGACCTTT", germline="ATG.CCTTT"), regions=None)
    assert t["mutations"].height == 0
    opp = t["opportunities"]
    assert opp["callable"].sum() == 8
    assert opp.filter(~pl.col("callable"))["mask_reason"].to_list() == ["germline_gap"]


def test_a_read_that_stops_short_reports_not_covered_rather_than_germline():
    t = profile(frame("ATGGC"), regions=None)
    opp = t["opportunities"]
    assert opp["callable"].sum() == 5
    assert set(opp.filter(~pl.col("callable"))["mask_reason"]) == {"not_covered"}
    assert t["mutations"].height == 0, "absent coverage is not evidence of germline identity"


def test_context_is_the_germline_5mer_and_is_null_at_the_edges():
    t = profile(frame("CTGGCCTTT"), regions=None)       # position 1 mutated: no left context
    assert t["mutations"].row(0, named=True)["context_5mer"] is None
    t = profile(frame("ATGCCCTTT"), regions=None)       # position 4: full window available
    assert t["mutations"].row(0, named=True)["context_5mer"] == "TGGCC"


def test_context_is_null_when_the_window_holds_an_ambiguous_germline_base():
    t = profile(frame("ATGCCCTTT", germline="ANGGCCTTT"), regions=None)
    assert t["mutations"].row(0, named=True)["context_5mer"] is None


#: The region extents read out of shazam's ``IMGT_V_BY_REGIONS`` on 2026-12-17 (seqLength 312).
#: Transcribed here as literals rather than shipped as a fixture: this package takes no
#: third-party code or data, and shazam is AGPL-3 against vdjtools' ISALGO LAB Academic and
#: Non-Commercial license. SOURCES.md records how to re-derive these.
SHAZAM_V_EXTENTS = (("fwr1", 1, 78), ("cdr1", 79, 114), ("fwr2", 115, 165),
                    ("cdr2", 166, 195), ("fwr3", 196, 312))


@pytest.mark.parametrize("position,region", [
    (1, "fwr1"), (78, "fwr1"), (79, "cdr1"), (114, "cdr1"), (115, "fwr2"), (165, "fwr2"),
    (166, "cdr2"), (195, "cdr2"), (196, "fwr3"), (312, "fwr3"),
])
def test_imgt_region_boundaries_fall_where_the_numbering_says(position, region):
    assert region_map(312, IMGT_V_REGIONS)[position - 1] == region


def test_our_region_map_reproduces_shazam_position_for_position():
    # All 312 positions were compared against the real object on 2026-12-17 and agreed. This
    # test pins the agreement so a later edit to the constant cannot drift away from it.
    assert IMGT_V_REGIONS == SHAZAM_V_EXTENTS
    assert IMGT_V_LENGTH == 312
    ours = region_map(312, IMGT_V_REGIONS)
    for name, start, end in SHAZAM_V_EXTENTS:
        assert set(ours[start - 1:end]) == {name}


def test_the_v_region_mask_has_no_cdr3():
    # shazam's V definition stops at 312. A V alignment running past it is in the junction, and
    # labelling that cdr3 inside a V mask puts junctional nucleotides in a framework denominator.
    assert all(name != "cdr3" for name, _, _ in IMGT_V_REGIONS)
    assert region_map(360, IMGT_V_REGIONS)[312] == "unknown"
    assert region_map(360, IMGT_V_REGIONS)[359] == "unknown"


def test_every_region_break_falls_on_a_codon_break():
    for _, start, end in IMGT_V_REGIONS:
        assert (start - 1) % 3 == 0, "a region starting mid-codon splits a codon in two"
        assert end % 3 == 0


def test_empty_input_returns_typed_empty_frames_not_null_columns():
    empty = pl.DataFrame(schema={"sequence_id": pl.String, "sequence_alignment": pl.String,
                                 "germline_alignment": pl.String})
    t = profile(empty)
    assert t["mutations"].height == 0 and t["opportunities"].height == 0
    assert t["mutations"].schema["position"] == pl.Int64
    assert t["opportunities"].schema["callable"] == pl.Boolean


def test_the_arda_mutation_route_refuses_rather_than_aliasing_the_alignment_route():
    # Silently falling back would re-create the exact confusion arda measured: diffing its
    # scaffold strings attributes 20.1 % of mismatches to a germline that is not there.
    with pytest.raises(NotImplementedError, match="N-pad"):
        profile(frame(GERMLINE), source="mutations")
    with pytest.raises(ValueError, match="alignment"):
        profile(frame(GERMLINE), source="nonsense")


def test_missing_columns_raise_naming_what_is_missing():
    with pytest.raises(ValueError, match="germline_alignment"):
        profile(pl.DataFrame({"sequence_id": ["s"], "sequence_alignment": ["ACGT"]}))


def test_summary_divides_by_callable_positions_not_alignment_length():
    t = profile(frame("ATGNCTTTT"), regions=None)      # N at 4, silent change at 6
    s = profile_summary(t)
    row = s.row(0, named=True)
    assert row["n_callable"] == 8 and row["n_mutations"] == 1
    assert row["n_silent"] == 1 and row["n_replacement"] == 0
    assert row["mu_freq"] == pytest.approx(1 / 8)


def test_summary_reports_null_frequency_when_nothing_was_callable():
    t = profile(frame("---------", germline="ATGGCCTTT"), regions=None)
    s = profile_summary(t)
    assert s.row(0, named=True)["n_callable"] == 0
    assert s.row(0, named=True)["mu_freq"] is None, "no usable position is not zero mutation"


def test_two_sequences_keep_their_own_denominators():
    df = pl.concat([frame("ATGGCTTTT", sid="a"), frame("ATGGC", sid="b")])
    s = profile_summary(profile(df, regions=None)).sort("sequence_id")
    assert s["n_callable"].to_list() == [9, 5]
    assert s["n_mutations"].to_list() == [1, 0]
