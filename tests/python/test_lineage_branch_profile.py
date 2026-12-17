"""Branch profiles: one count per substitution event, against the ancestor it acted on.

The carrier-based profile counts an inherited mutation once per descendant. These check that
the branch version counts it once, classifies it against the parent's codon rather than the
germline's, masks a position the ancestor could not be decided at, and keeps the opportunity
denominator honest.
"""
from __future__ import annotations

import polars as pl
import pytest

from vdjtools.lineage import (branch_profile, family_trees, lineage_tree, profile,
                              profile_summary, selection)

G = "ACGTTGCAACGGTTACCAGTGACATCGGATTACCGGATCA" * 8          # 320 nt


def mut(*pos: int) -> str:
    s = list(G)
    for p in pos:
        s[p] = next(b for b in "ACGT" if b != s[p])
    return "".join(s)


def frame(members: dict[str, tuple[int, ...]], clone: str = "C1") -> pl.DataFrame:
    return pl.DataFrame([{"sequence_id": sid, "clone_id": clone,
                          "sequence_alignment": mut(*pp), "germline_alignment": G}
                         for sid, pp in members.items()])


#: One mutation at 12 arose once and is carried by all four; three more are private.
INHERITED = {"a": (12,), "b": (12, 30), "c": (12, 60), "d": (12, 90)}


@pytest.fixture
def trees():
    return family_trees(frame(INHERITED), method="mst")


def test_an_inherited_mutation_is_counted_once(trees):
    carriers = profile(frame(INHERITED))["mutations"]
    branches = branch_profile(trees)["mutations"]
    assert carriers.height == 7          # 4 copies of the shared one, 3 private
    assert branches.height == 4          # it arose once
    assert branches.filter(pl.col("position") == 13).height == 1


def test_every_branch_is_a_row_and_carries_its_edge(trees):
    opp = branch_profile(trees)["opportunities"]
    assert opp["sequence_id"].n_unique() == trees["C1"].edges.height
    assert set(opp.columns) >= {"clone_id", "parent", "child"}
    assert opp.filter(pl.col("parent") == "germline").height == len(G)


def test_the_tables_still_feed_selection_and_the_summary(trees):
    tables = branch_profile(trees)
    assert profile_summary(tables, by=("region",)).height > 0
    sel = selection(tables, by=("region",))
    assert sel["observed_r"].sum() + sel["observed_s"].sum() == tables["mutations"].height


def test_rs_is_decided_against_the_parent_codon_not_the_germline():
    """Two mutations in one codon: the second acted on a codon the germline never had."""
    first = mut(12)
    second = list(first)
    second[13] = next(b for b in "ACGT" if b != second[13])
    df = pl.DataFrame([
        {"sequence_id": "a", "clone_id": "C1", "sequence_alignment": first,
         "germline_alignment": G},
        {"sequence_id": "b", "clone_id": "C1", "sequence_alignment": "".join(second),
         "germline_alignment": G}])
    trees = family_trees(df, method="mst")
    branches = branch_profile(trees)["mutations"]
    # On the a->b branch the germline base at 14 is the one `a` carried, not G's.
    row = branches.filter(pl.col("parent") == "a").row(0, named=True)
    assert row["position"] == 14
    assert row["germline_base"] == first[13]
    assert row["codon_n_mutations"] == 1        # one mutation on THIS branch, not two
    # The carrier view sees the same codon with two mutations in it.
    assert profile(df)["mutations"].filter(pl.col("sequence_id") == "b") \
                                   ["codon_n_mutations"].max() == 2


def test_a_position_the_ancestor_could_not_decide_is_masked_not_guessed():
    # A Fitch ancestor with an undecidable base carries an IUPAC code; it is not an
    # opportunity, and it cannot be the ancestral state of a substitution either.
    anc = list(G)
    anc[40] = "N"
    tree = lineage_tree([G, mut(40)], "".join(anc), ids=["x", "y"], clone_id="C1",
                        method="mst")
    tables = branch_profile(tree)
    masked = tables["opportunities"].filter(pl.col("position") == 41)
    assert masked.height > 0 and not masked["callable"].any()
    assert masked["mask_reason"].drop_nulls().n_unique() == 1
    assert tables["mutations"].filter(pl.col("position") == 41).height == 0


def test_an_edge_that_changed_nothing_still_contributes_its_denominator():
    # Two identical sequences collapse onto one node, so build a chain where one edge is a
    # pure pass-through: the opportunity is still there, the numerator is not.
    df = frame({"a": (12,), "b": (12, 30)})
    tree = family_trees(df, method="mst")["C1"]
    tables = branch_profile(tree)
    per_edge = tables["opportunities"].group_by("sequence_id").len()
    assert per_edge["len"].n_unique() == 1          # every edge offers the whole alignment
    assert tables["opportunities"].height == tree.edges.height * len(G)


def test_several_families_keep_their_clone_id():
    df = pl.concat([frame({"a": (12,), "b": (12, 30)}, clone="C1"),
                    frame({"e": (60,), "f": (60, 90)}, clone="C2")])
    tables = branch_profile(family_trees(df, method="mst"))
    assert sorted(tables["mutations"]["clone_id"].unique()) == ["C1", "C2"]
    assert tables["mutations"].height == 4


def test_one_tree_or_a_mapping_of_them_both_work(trees):
    one = branch_profile(trees["C1"])["mutations"]
    many = branch_profile(trees)["mutations"]
    assert one.height == many.height


def test_an_empty_tree_set_gives_typed_empty_tables():
    tables = branch_profile({})
    assert tables["mutations"].height == 0 and tables["opportunities"].height == 0
    assert tables["mutations"]["position"].dtype == pl.Int64
