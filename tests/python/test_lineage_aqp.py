"""The candidate emitter: the contract it has to satisfy, and the four things it refuses.

Fixtures are synthetic throughout. The real-data check is a separate validation run on the
published lineage families, recorded in SOURCES.md -- a unit test cannot pin an IMGT-gapped
alignment convention it also invented.
"""
from __future__ import annotations

import importlib.util

import polars as pl
import pytest

from vdjtools.lineage import (CANDIDATE_SOURCES, CONTRACT_COLUMNS, JUNCTION_START, REGION_IDS,
                              candidates, discriminating_residues, family_trees)

# A germline that satisfies the convention the emitter checks: 309 nt of V before the junction,
# the junction opening on the conserved Cys104 codon, then FR4. Codon-aligned throughout, and
# free of stop codons so a translated candidate reads as a protein.
_V_CODONS = ["GCT", "ACC", "GGT", "TTA", "AGC", "CAG", "GTG", "AAG", "CTG", "GAA"]
V = "".join(_V_CODONS[i % len(_V_CODONS)] for i in range(103))      # 309 nt
JUNCTION = "TGTGCGAGAGAACGTTCGTCCTATAGCTGGTTCGACCCCTGG"             # 42 nt, C ... W
FR4 = "GGCCAAGGGACCACGGTCACCGTCTCCTCA"                              # 30 nt
GERMLINE = V + JUNCTION[:3] + "N" * (len(JUNCTION) - 6) + JUNCTION[-3:] + FR4
SEQUENCE = V + JUNCTION + FR4
ALIGNED = len(SEQUENCE)


def mutate(seq: str, sites) -> str:
    out = list(seq)
    for pos, base in sites:
        out[pos] = base
    return "".join(out)


def frame(members, *, germline: str = GERMLINE, junction: str = JUNCTION,
          family: str = "F1", **extra) -> pl.DataFrame:
    rows = []
    for sid, sites in members.items():
        rows.append({"sequence_id": sid, "clone_id": family,
                     "sequence_alignment": mutate(SEQUENCE, sites),
                     "germline_alignment": germline, "junction": junction,
                     "v_call": "IGHV3-23*01", "j_call": "IGHJ5*02", "c_call": "IGHG1",
                     "locus": "IGH", "duplicate_count": "3", **extra})
    return pl.DataFrame(rows)


#: Three members: one germline-like, one with a replacement at residue 10, one with that plus a
#: second at residue 20. `A` at codon position 0 of `GCT` (Ala) gives `CCT` (Pro) and `ACC`
#: (Thr) gives `CCC` (Pro) -- both replacements, so the residues really do separate members.
MEMBERS = {"m1": (), "m2": ((30, "C"),), "m3": ((30, "C"), (60, "C"))}


def built(members=MEMBERS, *, method="nj", **kw):
    df = frame(members, **kw)
    return family_trees(df, method=method, min_size=2), df


# ------------------------------------------------------------------ the contract

def test_the_contract_columns_come_first_and_in_the_contracts_own_names():
    trees, df = built()
    out = candidates(trees, df)
    assert tuple(out.columns[:len(CONTRACT_COLUMNS)]) == CONTRACT_COLUMNS


def test_every_candidate_satisfies_the_contracts_own_invariants():
    trees, df = built()
    out = candidates(trees, df)
    assert out.height > 0
    assert out["clone_id"].n_unique() == out.height
    assert out["clone_id"].null_count() == 0
    assert out.schema["cdr3_start"].is_integer() and out.schema["cdr3_end"].is_integer()
    assert out.schema["region_ids"] == pl.List(pl.Int64)
    for row in out.iter_rows(named=True):
        assert row["clone_id"] and row["seq"]
        assert len(row["region_ids"]) == len(row["seq"])
        assert all(0 <= r <= 8 for r in row["region_ids"])
        assert 0 <= row["cdr3_start"] < row["cdr3_end"] <= len(row["seq"])
        assert row["seq"][row["cdr3_start"]:row["cdr3_end"]] == row["cdr3_seq"]
        assert row["cdr3_seq"]


def test_the_nucleotide_sequence_translates_to_the_amino_acid_one():
    from arda.refbuild.translate import translate

    trees, df = built()
    out = candidates(trees, df)
    assert out["nt_seq"].null_count() == 0
    for row in out.iter_rows(named=True):
        nt, aa = row["nt_seq"], row["seq"]
        assert set(nt) <= set("ACGT")
        assert 3 * len(aa) <= len(nt) < 3 * len(aa) + 3
        assert translate(nt) == aa


def test_the_junction_lands_where_the_contract_says_and_keeps_its_anchors():
    trees, df = built()
    row = candidates(trees, df).row(0, named=True)
    assert row["cdr3_start"] == JUNCTION_START // 3 == 103
    assert row["cdr3_end"] - row["cdr3_start"] == len(JUNCTION) // 3
    assert row["cdr3_seq"][0] == "C" and row["cdr3_seq"][-1] in "FW"


def test_regions_follow_imgt_in_v_and_the_germline_inside_the_junction():
    trees, df = built()
    row = candidates(trees, df).row(0, named=True)
    ids = row["region_ids"]
    assert ids[:26] == [REGION_IDS["fwr1"]] * 26
    assert ids[26:38] == [REGION_IDS["cdr1"]] * 12
    assert ids[65:103] == [REGION_IDS["fwr3"]] * 38
    junction = ids[row["cdr3_start"]:row["cdr3_end"]]
    # One templated codon at each end of this germline, N across the middle.
    assert junction[0] == junction[-1] == REGION_IDS["cdr3"]
    assert set(junction[1:-1]) == {REGION_IDS["ndn"]}
    assert ids[row["cdr3_end"]:] == [REGION_IDS["fwr4"]] * (len(ids) - row["cdr3_end"])


def test_no_residue_is_ever_labelled_constant():
    trees, df = built()
    out = candidates(trees, df)
    assert all(REGION_IDS["constant"] not in ids for ids in out["region_ids"].to_list())


# ------------------------------------------------------------------ sources

def test_every_source_is_emitted_and_named():
    trees, df = built()
    out = candidates(trees, df)
    assert set(out["candidate_source"]) == set(CANDIDATE_SOURCES)
    assert out.filter(pl.col("candidate_source") == "observed").height == len(MEMBERS)
    assert out.filter(pl.col("candidate_source") == "family_consensus").height == 1
    assert out.filter(pl.col("candidate_source") == "inferred_ancestor").height >= 1


def test_excluding_the_inferred_leaves_the_observed_rows_untouched():
    trees, df = built()
    everything = candidates(trees, df)
    observed_only = candidates(trees, df, include=("observed",))
    assert set(observed_only["candidate_source"]) == {"observed"}
    assert observed_only.equals(everything.filter(pl.col("candidate_source") == "observed"))


def test_an_mst_emits_no_inferred_ancestor_because_every_node_is_observed():
    trees, df = built(method="mst")
    out = candidates(trees, df)
    assert out.filter(pl.col("candidate_source") == "inferred_ancestor").height == 0
    assert out.filter(pl.col("candidate_source") == "observed").height == len(MEMBERS)


def test_an_unknown_source_is_named_rather_than_silently_dropped():
    trees, df = built()
    with pytest.raises(ValueError, match="unknown candidate source"):
        candidates(trees, df, include=("observed", "guessed"))


def test_an_inferred_candidate_carries_no_isotype():
    trees, df = built()
    out = candidates(trees, df)
    inferred = out.filter(pl.col("candidate_source") != "observed")
    assert inferred.height >= 2
    assert inferred["c_name"].null_count() == inferred.height
    assert out.filter(pl.col("candidate_source") == "observed")["c_name"].to_list() \
        == ["IGHG1"] * len(MEMBERS)


def test_the_family_travels_as_its_own_column_so_nothing_parses_an_id():
    trees, df = built()
    out = candidates(trees, df)
    assert set(out["lineage_family_id"]) == {"F1"}
    assert out["clone_id"].to_list() != out["lineage_family_id"].to_list()
    observed = out.filter(pl.col("candidate_source") == "observed")
    assert set(observed["node_id"]) == set(MEMBERS)
    assert out.filter(pl.col("candidate_source") == "family_consensus")["node_id"][0] is None


# ------------------------------------------------------------------ what it refuses

_ABUNDANCE = ("duplicate_count", "consensus_count", "umi_count", "cell_count", "reads",
              "n_observations", "abundance", "intensity", "frequency")


def test_no_abundance_column_crosses_the_boundary():
    trees, df = built()
    out = candidates(trees, df)
    assert "duplicate_count" in df.columns
    assert not set(out.columns) & set(_ABUNDANCE)


def test_an_alignment_whose_junction_is_not_at_the_imgt_position_is_refused_by_name():
    # Shift every sequence one nucleotide right: a perfectly plausible alignment whose region
    # labels would all be wrong, with nothing in the numbers saying so.
    df = frame(MEMBERS)
    df = df.with_columns(("A" + pl.col("sequence_alignment")).alias("sequence_alignment"),
                         ("A" + pl.col("germline_alignment")).alias("germline_alignment"))
    trees = family_trees(df, method="mst", min_size=2)
    with pytest.raises(ValueError, match="not IMGT-gapped"):
        candidates(trees, df)


def test_an_out_of_frame_junction_is_refused():
    junction = JUNCTION[:-1]
    germline = V + junction[:3] + "N" * (len(junction) - 6) + junction[-3:] + FR4
    df = frame({"m1": (), "m2": ((30, "C"),)}, junction=junction, germline=germline)
    df = df.with_columns(
        pl.col("sequence_alignment").str.slice(0, len(V))
        + pl.lit(junction) + pl.lit(FR4))
    trees = family_trees(df, method="mst", min_size=2)
    with pytest.raises(ValueError, match="not a multiple of 3"):
        candidates(trees, df)


def test_an_insertion_relative_to_germline_is_refused_rather_than_dropped():
    germline = GERMLINE[:30] + "." + GERMLINE[31:]
    df = frame(MEMBERS, germline=germline)
    trees = family_trees(df, method="mst", min_size=2)
    with pytest.raises(ValueError, match="insertion"):
        candidates(trees, df)


def test_a_missing_junction_column_is_named_rather_than_discovered_downstream():
    trees, df = built()
    with pytest.raises(ValueError, match="junction"):
        candidates(trees, df.drop("junction"))


def _with_mutated_junction(df, who="m2", at=10, keep_column_consistent=True):
    """``who``'s alignment carries a substitution inside the junction, as SHM would leave it."""
    align = df.filter(pl.col("sequence_id") == who)["sequence_alignment"][0]
    pos = JUNCTION_START + at
    swapped = "C" if align[pos] != "C" else "A"
    alt = align[:pos] + swapped + align[pos + 1:]
    junction = alt[JUNCTION_START:JUNCTION_START + len(JUNCTION)]
    pick = pl.col("sequence_id") == who
    out = df.with_columns(
        pl.when(pick).then(pl.lit(alt)).otherwise(pl.col("sequence_alignment"))
        .alias("sequence_alignment"))
    if keep_column_consistent:
        out = out.with_columns(
            pl.when(pick).then(pl.lit(junction)).otherwise(pl.col("junction")).alias("junction"))
    return out


def test_a_member_whose_junction_is_mutated_is_accepted():
    """A clone shares its junction LENGTH, not its junction sequence.

    Hypermutation reaches the junction like anywhere else, and `clonal_families` joins members
    whose junctions differ by up to the threshold -- so requiring one junction sequence made
    this function unable to consume its own package's clonal assignment at any non-zero
    threshold. It refused the published example database at family 'C19'.
    """
    df = _with_mutated_junction(frame(MEMBERS))
    assert df["junction"].n_unique() == 2
    out = candidates(family_trees(df, method="mst", min_size=2), df)
    assert out.height > 0
    # Each candidate carries its OWN junction, which is what a mass spectrum would be searched
    # against -- not the family's.
    assert out["cdr3_seq"].n_unique() > 1


def test_members_disagreeing_about_the_junction_length_are_refused():
    df = frame(MEMBERS)
    df = df.with_columns(pl.when(pl.col("sequence_id") == "m2")
                         .then(pl.lit(JUNCTION + "TTT")).otherwise(pl.col("junction"))
                         .alias("junction"))
    trees = family_trees(df, method="mst", min_size=2)
    with pytest.raises(ValueError, match="distinct junction lengths"):
        candidates(trees, df)


def test_a_junction_column_contradicting_its_own_alignment_is_refused():
    """The register check is what says the alignment really is IMGT-gapped.

    Same length, so the length guard cannot see it: the column simply does not match what sits
    at IMGT position 313 of that member's own alignment, and every coordinate derived from the
    alignment would be wrong with nothing saying so.
    """
    df = _with_mutated_junction(frame(MEMBERS), keep_column_consistent=False)
    trees = family_trees(df, method="mst", min_size=2)
    with pytest.raises(ValueError, match="IMGT position"):
        candidates(trees, df)


def test_the_frame_the_trees_were_not_built_from_is_refused():
    trees, df = built()
    other = df.with_columns((pl.col("sequence_id") + "_x").alias("sequence_id"))
    with pytest.raises(ValueError, match="not the one the trees were built from"):
        candidates(trees, other)


# ------------------------------------------------------------------ germline is never filled

def test_an_undecided_state_becomes_x_and_never_the_germline_residue():
    # Two members, two bases, nothing to choose between them: the consensus is a real IUPAC
    # ambiguity, and `GCT` under an `A`-or-`C` first base is Thr or Pro -- indeterminate.
    assert SEQUENCE[30:33] == "GCT", "fixture drifted; residue 10 is no longer this codon"
    members = {"m1": ((30, "A"),), "m2": ((30, "C"),)}
    trees, df = built(members, method="mst")
    out = candidates(trees, df)
    row = out.filter(pl.col("candidate_source") == "family_consensus").row(0, named=True)
    assert row["n_ambiguous_residues"] == 1 == row["seq"].count("X")
    assert row["seq"][10] == "X"
    # The germline is Ala here. An undecided state is never resolved to it.
    assert candidates(trees, df, include=("observed",))["seq"][0][10] in "TP"
    assert "A" != row["seq"][10]
    # An ambiguous residue has no coding sequence to report, and none is invented.
    assert row["nt_seq"] is None
    assert out.filter(pl.col("candidate_source") == "observed")["nt_seq"].null_count() == 0


def test_an_ambiguity_that_is_still_determinate_in_protein_is_translated():
    from vdjtools.lineage.aqp import _translate

    assert _translate("CTN") == "L"          # every leucine codon
    assert _translate("GCN") == "A"
    assert _translate("ARG") == "X"          # AAG lysine or AGG arginine
    assert _translate("TGT.CC") == "CX"      # a gap is absence, not a base


# ------------------------------------------------------------------ discriminating residues

def test_discriminating_residues_are_the_replacements_and_nothing_else():
    trees, df = built()
    out = candidates(trees, df, include=("observed",))
    sep = discriminating_residues(out)
    assert set(sep["residue"]) == {10, 20}
    assert set(sep["lineage_family_id"]) == {"F1"}
    assert sep.height == 2 * len(MEMBERS)
    at10 = dict(zip(sep.filter(pl.col("residue") == 10)["clone_id"],
                    sep.filter(pl.col("residue") == 10)["aa"]))
    assert at10 == {"F1|m1": "A", "F1|m2": "P", "F1|m3": "P"}
    assert set(sep["region_id"]) == {REGION_IDS["fwr1"]}


def test_a_synonymous_difference_discriminates_nothing():
    from vdjtools.lineage import discriminating_positions

    # `TTA` and `TTG` are both leucine: a real nucleotide difference, no protein difference.
    members = {"m1": (), "m2": ((11, "G"),)}
    assert SEQUENCE[9:12] == "TTA"
    trees, df = built(members, method="mst")
    out = candidates(trees, df, include=("observed",))
    nucleotide = discriminating_positions([s for s in df["sequence_alignment"]],
                                          df["sequence_id"].to_list())
    assert nucleotide.height > 0, "the members really do differ in nucleotide"
    assert discriminating_residues(out).height == 0


def test_an_uncalled_residue_is_absence_rather_than_a_state():
    members = {"m1": ((30, "A"),), "m2": ((30, "C"),)}
    trees, df = built(members, method="mst")
    out = candidates(trees, df)
    sep = discriminating_residues(out)
    at10 = sep.filter(pl.col("residue") == 10)
    assert dict(zip(at10["clone_id"], at10["aa"])) == {
        "F1|m1": "T", "F1|m2": "P", "F1|consensus": "X"}
    # Three candidates, two called states: the X is reported, and counts for nothing.
    assert set(at10["n_distinct"]) == {2}

    # And an X alone never makes a residue discriminating: residue 11 is `ACC` in every
    # candidate, so nothing is reported there however the consensus was built.
    assert sep.filter(pl.col("residue") == 11).height == 0


def test_the_discriminating_set_follows_the_emitted_set():
    trees, df = built()
    everything = discriminating_residues(candidates(trees, df))
    observed = discriminating_residues(candidates(trees, df, include=("observed",)))
    assert set(observed["clone_id"]) <= set(everything["clone_id"])
    assert set(observed["clone_id"]) == {f"F1|{m}" for m in MEMBERS}


def test_a_family_of_one_candidate_yields_a_typed_empty_frame():
    trees, df = built()
    out = candidates(trees, df, include=("family_consensus",))
    sep = discriminating_residues(out)
    assert sep.height == 0
    assert sep.columns == ["lineage_family_id", "residue", "region_id", "clone_id", "aa",
                           "n_distinct"]


def test_two_families_keep_their_candidates_and_their_residues_apart():
    a = frame(MEMBERS, family="A")
    b = frame({"n1": (), "n2": ((33, "C"),)}, family="B").with_columns(
        (pl.col("sequence_id")).alias("sequence_id"))
    df = pl.concat([a, b])
    trees = family_trees(df, method="mst", min_size=2)
    out = candidates(trees, df)
    assert set(out["lineage_family_id"]) == {"A", "B"}
    sep = discriminating_residues(out)
    assert set(sep.filter(pl.col("lineage_family_id") == "A")["residue"]) == {10, 20}
    assert set(sep.filter(pl.col("lineage_family_id") == "B")["residue"]) == {11}


def test_nothing_emitted_still_has_the_full_schema():
    trees, df = built()
    empty = candidates(trees, df, include=())
    assert empty.height == 0
    assert tuple(empty.columns[:len(CONTRACT_COLUMNS)]) == CONTRACT_COLUMNS


# ------------------------------------------------------------------ the real reader

@pytest.mark.skipif(importlib.util.find_spec("vdjaqp") is None,
                    reason="vdjaqp is not installed; the contract is pinned by the invariant "
                           "tests above and by the recorded validation run")
def test_round_trip_through_the_real_reader():
    from vdjaqp.adapter import from_airr_compatible, to_airr_compatible

    trees, df = built()
    out = candidates(trees, df)
    interchange = to_airr_compatible(out, source_format="vdjtools.lineage.candidates")
    assert "sequence_aa" in interchange.columns and "junction_aa" in interchange.columns
    restored = from_airr_compatible(interchange)
    assert restored.select(CONTRACT_COLUMNS).equals(out.select(CONTRACT_COLUMNS))
    assert set(restored["candidate_source"]) == set(CANDIDATE_SOURCES)


@pytest.mark.skipif(importlib.util.find_spec("vdjaqp") is None, reason="vdjaqp is not installed")
def test_the_region_vocabulary_is_theirs_rather_than_a_copy_of_it():
    """Pinned against the real object, because a copied vocabulary is a vocabulary that drifts."""
    import numpy as np
    from vdjaqp.alphabet import encode_frame
    from vdjaqp.data import REGION_NAMES

    assert set(REGION_IDS.values()) == set(REGION_NAMES)
    # The ids are the contract; the names are each side's own. We use the AIRR spellings
    # (`fwr1`), they use `FR1`, and `constant` is their `C`.
    assert {k: REGION_NAMES[v] for k, v in REGION_IDS.items()} == {
        "fwr1": "FR1", "cdr1": "CDR1", "fwr2": "FR2", "cdr2": "CDR2", "fwr3": "FR3",
        "cdr3": "CDR3", "ndn": "NDN", "fwr4": "FR4", "constant": "C"}

    trees, df = built()
    out = candidates(trees, df)
    # The two checks `capture_tables` makes on supplied region labels, against their encoder.
    code, _, length = encode_frame(out["seq"])
    region = np.concatenate(out["region_ids"].to_list()).astype(int)
    assert np.array_equal(out["region_ids"].list.len().to_numpy(), length)
    assert len(region) == len(code)
    assert np.isin(region, list(REGION_NAMES)).all()


def test_a_codon_straddling_the_templated_boundary_rounds_to_the_non_templated_core():
    """The exonuclease does not stop on a codon boundary; the label must not claim it did."""
    # Germline reaches one nucleotide into the junction's second codon, so that codon is
    # 1/3 templated. It must be `ndn`, never `cdr3`: the scorer anchors a `cdr3` residue to an
    # exact germline position, and this residue does not occupy one.
    germline = (V + JUNCTION[:4] + "N" * (len(JUNCTION) - 7) + JUNCTION[-3:] + FR4)
    assert len(germline) == len(GERMLINE)
    trees, df = built(germline=germline, method="mst")
    row = candidates(trees, df, include=("observed",)).row(0, named=True)
    junction = row["region_ids"][row["cdr3_start"]:row["cdr3_end"]]
    assert junction[0] == REGION_IDS["cdr3"]          # fully templated
    assert junction[1] == REGION_IDS["ndn"]           # one of three bases templated
    assert junction[-1] == REGION_IDS["cdr3"]


def test_a_mixed_codon_outside_the_junction_is_still_refused():
    from vdjtools.lineage.aqp import _residue_labels

    import numpy as np
    mixed = np.array([REGION_IDS["fwr1"], REGION_IDS["fwr1"], REGION_IDS["cdr1"]])
    with pytest.raises(ValueError, match="no one region id"):
        _residue_labels(mixed, "F1")
    both = np.array([REGION_IDS["cdr3"], REGION_IDS["ndn"], REGION_IDS["ndn"]])
    assert _residue_labels(both, "F1").tolist() == [REGION_IDS["ndn"]]
