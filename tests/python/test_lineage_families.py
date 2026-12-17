"""Clonal families: the buckets, the threshold, and what cannot be compared."""
from __future__ import annotations

import polars as pl
import pytest

from vdjtools.lineage.families import (clonal_families, clone_germline,
                                       distance_to_nearest, gene_of)


def frame(rows):
    """rows: (sequence_id, junction_nt, v_call, j_call)"""
    return pl.DataFrame(rows, orient="row",
                        schema={"sequence_id": pl.String, "junction_nt": pl.String,
                                "v_call": pl.String, "j_call": pl.String})


def ids_by_clone(out):
    g = {}
    for sid, cid in zip(out["sequence_id"], out["clone_id"]):
        g.setdefault(cid, set()).add(sid)
    return {frozenset(v) for v in g.values()}


def test_gene_drops_the_allele_and_takes_the_first_of_an_ambiguous_call():
    df = pl.DataFrame({"v_call": ["IGHV1-2*02", "IGHV3-23*01,IGHV3-23*04", "IGHV4-34"]})
    assert df.select(gene_of(pl.col("v_call")))["v_call"].to_list() == \
        ["IGHV1-2", "IGHV3-23", "IGHV4-34"]


def test_identical_junctions_in_one_bucket_form_one_family():
    out = clonal_families(frame([
        ("a", "ACGTACGTACGTACGTACGTACGT", "IGHV1-2*01", "IGHJ4*02"),
        ("b", "ACGTACGTACGTACGTACGTACGT", "IGHV1-2*02", "IGHJ4*01"),
    ]))
    assert ids_by_clone(out) == {frozenset({"a", "b"})}
    assert set(out["clone_size"].to_list()) == {2}


def test_a_different_junction_length_is_a_different_family_however_similar():
    # Different length means a different rearrangement, so the comparison is not merely
    # expensive, it is meaningless -- these must never join.
    out = clonal_families(frame([
        ("a", "ACGTACGTACGTACGTACGTACGT", "IGHV1-2*01", "IGHJ4*02"),
        ("b", "ACGTACGTACGTACGTACGTACG", "IGHV1-2*01", "IGHJ4*02"),
    ]))
    assert ids_by_clone(out) == {frozenset({"a"}), frozenset({"b"})}


def test_a_different_v_gene_is_a_different_family():
    out = clonal_families(frame([
        ("a", "ACGTACGTACGTACGTACGTACGT", "IGHV1-2*01", "IGHJ4*02"),
        ("b", "ACGTACGTACGTACGTACGTACGT", "IGHV3-23*01", "IGHJ4*02"),
    ]))
    assert ids_by_clone(out) == {frozenset({"a"}), frozenset({"b"})}


def test_the_threshold_is_a_fraction_of_junction_length():
    # 24 nt at 0.15 rounds to 4 substitutions: 4 apart joins, 5 apart does not.
    base = "ACGTACGTACGTACGTACGTACGT"
    four = "TGCA" + base[4:]
    five = "TGCAT" + base[5:]
    assert sum(a != b for a, b in zip(base, four)) == 4
    assert sum(a != b for a, b in zip(base, five)) == 5
    out = clonal_families(frame([("a", base, "IGHV1-2*01", "IGHJ4*02"),
                                 ("b", four, "IGHV1-2*01", "IGHJ4*02")]))
    assert ids_by_clone(out) == {frozenset({"a", "b"})}
    out = clonal_families(frame([("a", base, "IGHV1-2*01", "IGHJ4*02"),
                                 ("b", five, "IGHV1-2*01", "IGHJ4*02")]))
    assert ids_by_clone(out) == {frozenset({"a"}), frozenset({"b"})}


def test_the_applied_threshold_is_reported_in_substitutions():
    out = clonal_families(frame([("a", "ACGTACGTACGTACGTACGTACGT", "IGHV1-2*01", "IGHJ4*02"),
                                 ("b", "ACGTACGTACGTACGTACGTACGT", "IGHV1-2*01", "IGHJ4*02")]))
    # A fraction becomes a different integer in every length bucket, and the integer is what
    # decided the call -- so the integer is what gets reported.
    assert set(out["junction_threshold"].to_list()) == {4}


def test_linkage_is_single_so_a_chain_is_one_family():
    # a-b and b-c are each within threshold while a-c is not. Single linkage joins all three;
    # a complete-linkage rule would not, and the docstring says which this is.
    base = "ACGTACGTACGTACGTACGTACGT"
    b = "TTTT" + base[4:]
    c = "TTTTGGGG" + base[8:]
    assert sum(x != y for x, y in zip(base, b)) <= 4
    assert sum(x != y for x, y in zip(b, c)) <= 4
    assert sum(x != y for x, y in zip(base, c)) > 4
    out = clonal_families(frame([("a", base, "IGHV1-2*01", "IGHJ4*02"),
                                 ("b", b, "IGHV1-2*01", "IGHJ4*02"),
                                 ("c", c, "IGHV1-2*01", "IGHJ4*02")]))
    assert ids_by_clone(out) == {frozenset({"a", "b", "c"})}


def test_a_null_junction_becomes_its_own_singleton_not_a_shared_bucket():
    # Uncomparable is not the same as compared-and-unrelated. Pooling them would merge every
    # uncallable row into one enormous family, which looks like a result.
    out = clonal_families(pl.DataFrame({
        "sequence_id": ["a", "b", "c"],
        "junction_nt": [None, None, "ACGTACGTACGTACGTACGTACGT"],
        "v_call": ["IGHV1-2*01", "IGHV1-2*01", "IGHV1-2*01"],
        "j_call": ["IGHJ4*02", "IGHJ4*02", "IGHJ4*02"]}))
    assert ids_by_clone(out) == {frozenset({"a"}), frozenset({"b"}), frozenset({"c"})}
    assert sorted(out["junction_threshold"].to_list()) == [-1, -1, 4]


def test_a_null_v_call_is_also_a_singleton():
    out = clonal_families(pl.DataFrame({
        "sequence_id": ["a", "b"],
        "junction_nt": ["ACGTACGTACGTACGTACGTACGT"] * 2,
        "v_call": [None, "IGHV1-2*01"],
        "j_call": ["IGHJ4*02", "IGHJ4*02"]}))
    assert ids_by_clone(out) == {frozenset({"a"}), frozenset({"b"})}


def test_an_oversized_bucket_is_refused_with_the_reason():
    rows = [(f"s{i}", "ACGTACGTACGTACGTACGTACGT", "IGHV1-2*01", "IGHJ4*02") for i in range(10)]
    with pytest.raises(ValueError, match="quadratic"):
        clonal_families(frame(rows), max_bucket=5)


def test_a_threshold_outside_zero_to_one_is_refused():
    with pytest.raises(ValueError, match="fraction of junction length"):
        clonal_families(frame([("a", "ACGT", "IGHV1-2*01", "IGHJ4*02")]), threshold=4)


def test_an_empty_frame_keeps_its_schema():
    out = clonal_families(frame([]))
    assert out.height == 0
    assert {"clone_id", "clone_size", "junction_threshold"} <= set(out.columns)


def test_missing_columns_are_named():
    with pytest.raises(ValueError, match="missing required columns"):
        clonal_families(pl.DataFrame({"sequence_id": ["a"]}))


# ------------------------------------------------- distance to nearest

def test_distance_to_nearest_is_the_closest_neighbour_in_the_bucket():
    def hamming(x, y):
        return sum(a != b for a, b in zip(x, y))

    base = "ACGTACGTACGTACGTACGTACGT"
    near = "T" + base[1:]
    far = "TTTTTTTT" + base[8:]
    # Nearest means nearest to ANY other sequence in the bucket, not to the first one: `far` is
    # 6 from `base` but only 5 from `near`, and 5 is the answer.
    assert hamming(base, near) == 1
    assert hamming(base, far) == 6
    assert hamming(near, far) == 5
    out = distance_to_nearest(frame([("a", base, "IGHV1-2*01", "IGHJ4*02"),
                                     ("b", near, "IGHV1-2*01", "IGHJ4*02"),
                                     ("c", far, "IGHV1-2*01", "IGHJ4*02")]))
    d = dict(zip(out["sequence_id"], out["distance_to_nearest"]))
    assert d["a"] == pytest.approx(1 / 24)
    assert d["b"] == pytest.approx(1 / 24)
    assert d["c"] == pytest.approx(5 / 24)


def test_a_sequence_alone_in_its_bucket_has_a_null_distance_not_a_large_one():
    out = distance_to_nearest(frame([("a", "ACGTACGTACGTACGTACGTACGT", "IGHV1-2*01", "IGHJ4*02"),
                                     ("b", "ACGTACGTACGTACGTACGTACGT", "IGHV3-23*01", "IGHJ4*02")]))
    assert out["distance_to_nearest"].null_count() == 2


def test_raw_distances_are_counts_not_fractions():
    base = "ACGTACGTACGTACGTACGTACGT"
    near = "T" + base[1:]
    out = distance_to_nearest(frame([("a", base, "IGHV1-2*01", "IGHJ4*02"),
                                     ("b", near, "IGHV1-2*01", "IGHJ4*02")]), normalise=False)
    assert set(out["distance_to_nearest"].to_list()) == {1.0}


# ------------------------------------------------------- automatic threshold

def _mutated(germ, *positions):
    s = list(germ)
    for p in positions:
        s[p] = "T" if germ[p] != "T" else "A"
    return "".join(s)


def _frame_at(mu_positions, n=12):
    """n sequences each carrying `mu_positions` mutations over a 300 nt alignment."""
    germ = "ACGTACGTAC" * 30
    rows = []
    for i in range(n):
        rows.append({"sequence_id": f"s{i}",
                     "sequence_alignment": _mutated(germ, *range(mu_positions)),
                     "germline_alignment": germ,
                     "junction_nt": "TGTGCGAGAGGG", "v_call": "IGHV1-2*01",
                     "j_call": "IGHJ4*02"})
    return pl.DataFrame(rows)


def test_the_measured_frequency_is_pooled_over_callable_positions():
    from vdjtools.lineage import mutation_frequency
    df = _frame_at(30)                      # 30 of 300 positions
    assert mutation_frequency(df) == pytest.approx(0.10, abs=0.01)


def test_no_alignment_columns_means_no_measurement():
    from vdjtools.lineage import mutation_frequency
    assert mutation_frequency(pl.DataFrame({"sequence_id": ["a"], "junction_nt": ["TGT"]})) is None


def test_the_auto_threshold_is_the_frequency_plus_the_offset():
    from vdjtools.lineage import AUTO_OFFSET, auto_threshold, mutation_frequency
    df = _frame_at(30)
    assert auto_threshold(df) == pytest.approx(mutation_frequency(df) + AUTO_OFFSET)


def test_auto_scales_with_the_divergence_it_measures():
    from vdjtools.lineage import auto_threshold
    assert auto_threshold(_frame_at(60)) > auto_threshold(_frame_at(6))


def test_auto_is_clamped_to_the_span_it_was_calibrated_on():
    from vdjtools.lineage import AUTO_BOUNDS, auto_threshold
    lo, hi = AUTO_BOUNDS
    assert auto_threshold(_frame_at(0)) >= lo
    assert auto_threshold(_frame_at(290)) <= hi


def test_auto_refuses_rather_than_falling_back_to_a_fixed_threshold():
    # An automatic threshold that quietly falls back reports a number it did not measure,
    # under a name that says it did.
    from vdjtools.lineage import auto_threshold
    with pytest.raises(ValueError, match="sequence_alignment"):
        auto_threshold(pl.DataFrame({"sequence_id": ["a"], "junction_nt": ["TGT"]}))


def test_clonal_families_takes_auto_and_records_what_it_applied():
    df = _frame_at(30)
    got = clonal_families(df, threshold="auto")
    assert "clone_id" in got.columns
    assert got["junction_threshold"].max() >= 1


def test_an_unknown_threshold_string_is_refused():
    with pytest.raises(ValueError, match="fraction or 'auto'"):
        clonal_families(_frame_at(30), threshold="valley")


def test_a_standard_airr_junction_column_is_accepted():
    """AIRR calls it ``junction``; this package's schema calls it ``junction_nt``.

    `read_lineage` keeps the column names a file came with, so demanding the internal spelling
    made the default argument wrong for standard AIRR input -- the published example database
    carries ``junction`` and nothing else, and `clonal_families` refused the very files it
    exists to read. Found by running the public API end to end over that database rather than
    over a fixture written to this package's own schema.
    """
    rows = {
        "sequence_id": ["a", "b", "c"],
        "v_call": ["IGHV1-2*01"] * 3,
        "j_call": ["IGHJ4*02"] * 3,
        "junction": ["TGTGCGAGAGGGTTT", "TGTGCGAGAGGGTTT", "TGTAAAAAACCCGGG"],
    }
    airr = pl.DataFrame(rows)
    out = clonal_families(airr, threshold=0.2)
    assert out["clone_id"][0] == out["clone_id"][1]
    assert out["clone_id"][2] != out["clone_id"][0]

    renamed = airr.rename({"junction": "junction_nt"})
    assert (clonal_families(renamed, threshold=0.2)["clone_id"].to_list()
            == out["clone_id"].to_list())
    near = distance_to_nearest(airr)["distance_to_nearest"].to_list()
    assert near[0] == 0.0 and near[1] == 0.0 and near[2] > 0.5


def test_one_germline_per_clone_makes_a_family_buildable():
    """The documented path could refuse its own output, and this is what closes it.

    `clonal_families` buckets on V gene, J gene and junction length, so two rows calling
    different *alleles* of one gene land in the same clone with different per-sequence
    germlines -- and `family_trees` refuses exactly that, correctly. Found by running
    read -> clonal_families -> family_trees over the published example database, where it
    stopped at clone 'C50'.
    """
    from vdjtools.lineage.trees import family_trees

    df = pl.DataFrame({
        "sequence_id": ["a", "b", "c"],
        "clone_id": ["C1", "C1", "C1"],
        "sequence_alignment": ["ACGTACGTAC", "ACGTACGTAG", "ACGTACGTAT"],
        "germline_alignment": ["ACGTACGTAC", "ACGTACGTAC", "ACGTACGTAA"],
    })
    with pytest.raises(ValueError, match="distinct germline"):
        family_trees(df)

    fixed = clone_germline(df)
    assert fixed["germline_alignment"].to_list() == ["ACGTACGTAC"] * 3   # the majority wins
    assert fixed["germline_variants"].to_list() == [2, 2, 2]
    assert fixed["germline_resolved"].to_list() == [True, True, True]
    assert len(family_trees(fixed)) == 1

    # A family that never disagreed is reported as such rather than silently normalised.
    agreed = clone_germline(df.with_columns(pl.lit("ACGTACGTAC").alias("germline_alignment")))
    assert agreed["germline_variants"].to_list() == [1, 1, 1]
    assert agreed["germline_resolved"].to_list() == [False, False, False]


def test_germlines_of_different_lengths_are_refused_by_name():
    """Substituting a germline of another length would shift every mutation call in those rows."""
    df = pl.DataFrame({
        "sequence_id": ["a", "b"],
        "clone_id": ["C1", "C1"],
        "germline_alignment": ["ACGTACGTAC", "ACGTACGT"],
    })
    with pytest.raises(ValueError, match="different lengths"):
        clone_germline(df)
