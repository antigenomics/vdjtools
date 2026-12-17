"""Compartment occupancy, position in the tree and persistence across ordered samples.

Every expected number below is derived by hand from a four-observation family whose topology
is forced (the minimum spanning tree over its distances is unique), so a failure here is a
change in the statistic rather than in the tree builder.
"""
from __future__ import annotations

import polars as pl
import pytest

from vdjtools.lineage import (OCCUPANCY_STATUS, PERSISTENCE_STATUS, compartment_summary,
                              lineage_tree, node_labels, node_observations,
                              persistence)

#: 40 nt, no repeats that could make two mutations ambiguous.
G = "ACGTTGCAACGGTTACCAGTGACATCGGATTACCGGATCA"


def _mut(pos: int, base: str | None = None, seq: str = G) -> str:
    if base is None:
        base = next(b for b in "ACGT" if b != seq[pos])
    assert seq[pos] != base
    return seq[:pos] + base + seq[pos + 1:]


M1 = _mut(10, "A")              # one mutation
M3 = _mut(20, "T", M1)          # M1 plus a second: a child of M1
M4 = _mut(30, "C")              # a different single mutation: a sibling of M1


@pytest.fixture
def tree():
    # s1 and s2 are the SAME sequence from two compartments; they collapse onto one node.
    return lineage_tree([M1, M1, M3, M4], G, ids=["s1", "s2", "s3", "s4"], clone_id="c1")


@pytest.fixture
def labels():
    return {"s1": "blood", "s2": "tumour", "s3": "tumour", "s4": "blood"}


def test_the_topology_the_hand_derived_numbers_rest_on(tree):
    edges = {(p, c) for p, c in zip(tree.edges["parent"], tree.edges["child"])}
    assert edges == {("germline", "s1|s2"), ("s1|s2", "s3"), ("germline", "s4")}


def test_occupancy_counts_observations_not_nodes(tree, labels):
    res = compartment_summary(tree, labels)
    assert res["compartment"].to_list() == ["blood", "tumour"]
    assert res["n_observations"].to_list() == [2, 2]
    assert res["n_nodes"].to_list() == [2, 2]
    assert res["occupancy"].to_list() == [0.5, 0.5]
    assert res["n_labelled"].to_list() == [4, 4]


def test_a_node_two_compartments_share_is_counted_under_both(tree, labels):
    # The whole point of tumour-blood work: one sequence seen in two places is the observation,
    # not a conflict to resolve to one label.
    res = compartment_summary(tree, labels)
    assert res["n_shared_nodes"].to_list() == [1, 1]


def test_tip_and_internal_counts_split_the_nodes(tree, labels):
    res = compartment_summary(tree, labels)
    assert res["n_tip_nodes"].to_list() == [1, 1]
    assert res["n_internal_nodes"].to_list() == [1, 1]
    for tip, internal, total in zip(res["n_tip_nodes"], res["n_internal_nodes"], res["n_nodes"]):
        assert tip + internal == total


def test_depth_says_where_in_the_tree_each_compartment_sits(tree, labels):
    res = compartment_summary(tree, labels)
    blood, tumour = res.row(0, named=True), res.row(1, named=True)
    assert (blood["min_depth"], blood["max_depth"], blood["mean_depth"]) == (1, 1, 1.0)
    assert (tumour["min_depth"], tumour["max_depth"], tumour["mean_depth"]) == (1, 2, 1.5)
    assert blood["min_distance_from_root"] == tumour["min_distance_from_root"] == 1


def test_observations_are_conserved_across_the_summary(tree, labels):
    res = compartment_summary(tree, labels)
    assert res["n_observations"].sum() == res["n_labelled"][0] == len(labels)


def test_an_unlabelled_observation_enters_no_denominator(tree):
    res = compartment_summary(tree, {"s1": "blood", "s3": "tumour"})
    assert res["n_labelled"].to_list() == [2, 2]
    assert res["n_observations"].to_list() == [1, 1]


def test_a_polytomy_and_an_internal_observed_node_are_handled(tree, labels):
    # Three single mutations at distinct positions: all three are children of the germline, so
    # the root has a polytomy, and a fourth sequence makes one of them an observed internal node.
    p1, p2, p3 = _mut(3), _mut(13), _mut(23)
    p4 = _mut(33, seq=p1)
    poly = lineage_tree([p1, p2, p3, p4], G, ids=["a", "b", "c", "d"], clone_id="poly")
    kids = [c for p, c in zip(poly.edges["parent"], poly.edges["child"]) if p == "germline"]
    assert len(kids) == 3                       # a polytomy at the root
    res = compartment_summary(poly, {"a": "blood", "b": "blood", "c": "tumour", "d": "tumour"})
    blood = res.filter(pl.col("compartment") == "blood").row(0, named=True)
    # "a" is observed AND internal: it is the parent of "d".
    assert blood["n_nodes"] == 2 and blood["n_internal_nodes"] == 1
    assert res["n_observations"].sum() == 4


# ------------------------------------------------------------------ availability

def test_a_declared_compartment_with_nothing_in_it_is_not_detected(tree, labels):
    res = compartment_summary(tree, labels, compartments=["blood", "tumour", "lymph"])
    row = res.filter(pl.col("compartment") == "lymph").row(0, named=True)
    assert row["status"] == "not_detected"
    assert row["n_observations"] == 0 and row["n_nodes"] == 0
    assert row["occupancy"] == 0.0
    assert row["min_depth"] is None


def test_an_undeclared_compartment_is_availability_unknown_not_a_zero(tree, labels):
    # With no design declared the universe is whatever was observed somewhere, so another
    # clone's compartment appears here with no claim that it was looked for.
    other = lineage_tree([_mut(5, "T")], G, ids=["s9"], clone_id="c2")
    res = compartment_summary([tree, other], {**labels, "s9": "lymph"})
    row = res.filter((pl.col("clone_id") == "c1") & (pl.col("compartment") == "lymph")) \
             .row(0, named=True)
    assert row["status"] == "availability_unknown"
    assert row["n_observations"] is None
    assert row["n_nodes"] is None
    assert row["occupancy"] is None


def test_not_sampled_and_not_detected_are_different_values(tree, labels):
    res = compartment_summary(tree, labels, compartments=["blood", "tumour", "lymph", "marrow"],
                              sampled={"c1": ["blood", "tumour", "lymph"]})
    status = dict(zip(res["compartment"].to_list(), res["status"].to_list()))
    assert status == {"blood": "observed", "tumour": "observed",
                      "lymph": "not_detected", "marrow": "not_sampled"}
    marrow = res.filter(pl.col("compartment") == "marrow").row(0, named=True)
    assert marrow["n_observations"] is None and marrow["occupancy"] is None


def test_every_status_emitted_is_in_the_declared_vocabulary(tree, labels):
    res = compartment_summary(tree, labels, compartments=["blood", "tumour", "lymph", "marrow"],
                              sampled={"c1": ["blood", "tumour", "lymph"]})
    assert set(res["status"].to_list()) <= set(OCCUPANCY_STATUS)


def test_an_observed_compartment_outside_the_declared_set_is_refused(tree, labels):
    with pytest.raises(ValueError, match="outside the design"):
        compartment_summary(tree, labels, compartments=["blood"])


def test_a_clone_missing_from_sampled_is_refused(tree, labels):
    with pytest.raises(ValueError, match="not in `sampled`"):
        compartment_summary(tree, labels, compartments=["blood", "tumour"], sampled={})


def test_a_repeated_compartment_is_refused(tree, labels):
    with pytest.raises(ValueError, match="repeats"):
        compartment_summary(tree, labels, compartments=["blood", "tumour", "blood"])


def test_several_trees_give_one_row_per_clone_and_compartment(tree, labels):
    other = lineage_tree([M1, M3], G, ids=["t1", "t2"], clone_id="c2")
    res = compartment_summary([tree, other], {**labels, "t1": "blood", "t2": "blood"},
                              compartments=["blood", "tumour"])
    assert res.height == 4
    assert res.filter((pl.col("clone_id") == "c2") &
                      (pl.col("compartment") == "tumour"))["status"][0] == "not_detected"


def test_a_dict_of_trees_is_accepted_like_family_trees_returns(tree, labels):
    res = compartment_summary({"c1": tree}, labels)
    assert res["clone_id"].to_list() == ["c1", "c1"]


# ------------------------------------------------------------------ persistence

def test_persistence_spans_the_ordered_samples(tree):
    res = persistence(tree, {"s1": "d0", "s3": "d28"}, order=["d0", "d14", "d28"])
    row = res.row(0, named=True)
    assert row["status"] == "ok"
    assert (row["first_timepoint"], row["last_timepoint"]) == ("d0", "d28")
    assert (row["first_ordinal"], row["last_ordinal"]) == (0, 2)
    assert row["n_timepoints_occupied"] == 2
    assert row["span"] == 3
    assert row["contiguous"] is False          # absent from the middle sample


def test_a_family_in_every_sample_is_contiguous(tree):
    res = persistence(tree, {"s1": "d0", "s3": "d14", "s4": "d28"},
                      order=["d0", "d14", "d28"])
    assert res["contiguous"][0] is True
    assert res["span"][0] == 3 and res["n_timepoints_occupied"][0] == 3


def test_the_order_is_taken_from_the_argument_not_from_sorting(tree):
    # "late" sorts before "mid"; the declared order is what counts.
    res = persistence(tree, {"s1": "early", "s3": "late"}, order=["early", "mid", "late"])
    assert res["last_timepoint"][0] == "late" and res["last_ordinal"][0] == 2


def test_a_timepoint_outside_the_order_is_refused(tree):
    with pytest.raises(ValueError, match="not in the declared order"):
        persistence(tree, {"s1": "d0", "s3": "d99"}, order=["d0", "d14"])


def test_a_repeated_timepoint_in_the_order_is_refused(tree):
    with pytest.raises(ValueError, match="repeats a timepoint"):
        persistence(tree, {"s1": "d0"}, order=["d0", "d0"])


def test_one_timepoint_cannot_establish_persistence(tree):
    res = persistence(tree, {"s1": "d0", "s3": "d0"}, order=["d0"])
    row = res.row(0, named=True)
    assert row["status"] == "not_identifiable_from_design"
    assert row["n_timepoints_occupied"] is None
    assert row["span"] is None and row["contiguous"] is None
    assert row["n_labelled"] == 2        # what was measured is still reported


def test_every_persistence_status_is_in_the_declared_vocabulary(tree):
    emitted = {persistence(tree, {"s1": "d0"}, order=["d0", "d14"])["status"][0],
               persistence(tree, {}, order=["d0", "d14"])["status"][0],
               persistence(tree, {"s1": "d0"}, order=["d0"])["status"][0]}
    assert emitted == set(PERSISTENCE_STATUS)


def test_a_clone_with_no_labelled_observation_says_so(tree):
    res = persistence(tree, {}, order=["d0", "d14"])
    assert res["status"][0] == "unlabelled"
    assert res["n_labelled"][0] == 0 and res["first_timepoint"][0] is None


def test_persistence_reports_no_direction_or_elapsed_time(tree):
    res = persistence(tree, {"s1": "d0", "s3": "d28"}, order=["d0", "d28"])
    for banned in ("direction", "days", "elapsed", "rate", "migration"):
        assert not any(banned in c for c in res.columns)


# ------------------------------------------------------------------ node helpers

def test_node_observations_recovers_the_merged_ids(tree):
    assert node_observations("s1|s2") == ["s1", "s2"]
    assert node_observations("s3") == ["s3"]


def test_node_labels_omits_a_node_whose_observations_disagree(tree, labels):
    resolved = node_labels(tree, labels)
    assert "s1|s2" not in resolved           # blood and tumour: no single state
    assert resolved == {"s3": "tumour", "s4": "blood"}
