"""Lossless ingest and the germline-genotype gate."""
from __future__ import annotations

import polars as pl
import pytest

from vdjtools.lineage import profile
from vdjtools.lineage.read import (alignment_report, apply_genotype_mask, genotype_candidates,
                                   read_lineage)

G = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT" * 3


def mutate(base, *positions, to="T"):
    s = list(base)
    for p in positions:
        s[p] = to if base[p] != to else "A"
    return "".join(s)


def write(tmp_path, rows, name="in.tsv"):
    path = tmp_path / name
    pl.DataFrame(rows).write_csv(path, separator="\t")
    return path


# ------------------------------------------------------------------ lossless read

def test_reading_keeps_every_row(tmp_path):
    rows = [{"sequence_id": f"s{i}", "sequence_alignment": mutate(G, i),
             "germline_alignment": G, "v_call": "IGHV1-2*01", "junction": "TGTGCGAAA"}
            for i in range(5)]
    got = read_lineage(write(tmp_path, rows))
    assert got.height == 5
    assert got["junction"].n_unique() == 1          # identical junctions, five rows kept


def test_a_missing_required_column_is_named(tmp_path):
    path = write(tmp_path, [{"sequence_id": "a", "sequence_alignment": G}])
    with pytest.raises(ValueError, match="germline_alignment"):
        read_lineage(path)


def test_a_repeated_sequence_id_is_refused(tmp_path):
    rows = [{"sequence_id": "same", "sequence_alignment": G, "germline_alignment": G},
            {"sequence_id": "same", "sequence_alignment": mutate(G, 3),
             "germline_alignment": G}]
    with pytest.raises(ValueError, match="not unique"):
        read_lineage(write(tmp_path, rows))


def test_rows_without_an_alignment_go_and_are_counted(tmp_path):
    rows = [{"sequence_id": "a", "sequence_alignment": G, "germline_alignment": G},
            {"sequence_id": "b", "sequence_alignment": "", "germline_alignment": G},
            {"sequence_id": "c", "sequence_alignment": G, "germline_alignment": ""}]
    got = read_lineage(write(tmp_path, rows))
    assert got.height == 1
    assert got.lineage_dropped == 2


def test_keeping_them_is_possible(tmp_path):
    rows = [{"sequence_id": "a", "sequence_alignment": G, "germline_alignment": G},
            {"sequence_id": "b", "sequence_alignment": "", "germline_alignment": G}]
    assert read_lineage(write(tmp_path, rows), drop_empty_alignments=False).height == 2


def test_gene_calls_stay_strings_whatever_they_look_like(tmp_path):
    # A v_call column that happens to be all digits is not an integer column, and silently
    # becoming one breaks every join downstream.
    rows = [{"sequence_id": f"s{i}", "sequence_alignment": G, "germline_alignment": G,
             "v_call": "12345"} for i in range(3)]
    assert read_lineage(write(tmp_path, rows)).schema["v_call"] == pl.String


def test_n_rows_reaches_the_reader(tmp_path):
    rows = [{"sequence_id": f"s{i}", "sequence_alignment": G, "germline_alignment": G}
            for i in range(10)]
    assert read_lineage(write(tmp_path, rows), n_rows=4).height == 4


def test_parquet_reads_the_same(tmp_path):
    rows = [{"sequence_id": f"s{i}", "sequence_alignment": mutate(G, i),
             "germline_alignment": G} for i in range(5)]
    path = tmp_path / "in.parquet"
    pl.DataFrame(rows).write_parquet(path)
    assert read_lineage(path).height == 5


# ------------------------------------------------------------------ the gate

def cohort(n=20, shared=9, allele="IGHV1-2*01", subject="d1", one_clone=False):
    """n independent sequences on one allele: all share a difference, each has one private."""
    rows = []
    for i in range(n):
        rows.append({"sequence_id": f"{subject}_s{i}",
                     "sequence_alignment": mutate(G, shared, 30 + i),
                     "germline_alignment": G, "v_call": allele, "subject_id": subject,
                     "clone_id": f"{subject}_c0" if one_clone else f"{subject}_c{i}"})
    return pl.DataFrame(rows)


def test_a_position_every_sequence_carries_is_called_a_germline_difference():
    df = cohort()
    got = genotype_candidates(profile(df), calls=df, clone_column="clone_id")
    assert got.height == 1
    assert got["position"].item() == 10               # 1-based
    assert got["frequency"].item() == 1.0
    assert got["n_mutated"].item() == 20


def test_private_mutations_are_not_candidates():
    df = cohort()
    got = genotype_candidates(profile(df), calls=df, clone_column="clone_id")
    assert 31 not in got["position"].to_list()


def test_one_expanded_clone_manufactures_candidates_when_counting_sequences():
    # The trap the module exists to avoid. Members of one clone share mutations by DESCENT, so
    # counting sequences calls every shared position a germline difference; counting clones
    # leaves one observation and the floor removes them. The shared positions here are what
    # descent looks like -- without them the clone's members would be independent, which is the
    # very assumption being violated.
    df = pl.DataFrame([{"sequence_id": f"s{i}",
                        "sequence_alignment": mutate(G, 9, 15, 21, 30 + i),
                        "germline_alignment": G, "v_call": "IGHV1-2*01",
                        "clone_id": "one_big_clone"} for i in range(20)])
    by_seq = genotype_candidates(profile(df), calls=df)
    by_clone = genotype_candidates(profile(df), calls=df, clone_column="clone_id")
    assert by_seq.height == 3, "the sequence-counted run must show the inflation this guards"
    assert sorted(by_seq["position"].to_list()) == [10, 16, 22]
    assert by_clone.height == 0
    assert by_seq["counted"].unique().to_list() == ["sequences"]


def test_the_counting_basis_travels_with_the_numbers():
    df = cohort()
    assert genotype_candidates(profile(df), calls=df)["counted"].unique().item() == "sequences"
    assert genotype_candidates(profile(df), calls=df,
                               clone_column="clone_id")["counted"].unique().item() == "clones"


def test_the_observation_floor_holds():
    df = cohort(n=5)
    assert genotype_candidates(profile(df), calls=df, clone_column="clone_id").height == 0
    got = genotype_candidates(profile(df), calls=df, clone_column="clone_id",
                              min_observations=5)
    assert got.height == 1


def test_the_frequency_threshold_holds():
    rows = []
    for i in range(20):
        shared = [9] if i < 8 else []                 # 8 of 20 = 0.40
        rows.append({"sequence_id": f"s{i}", "sequence_alignment": mutate(G, *shared, 30 + i),
                     "germline_alignment": G, "v_call": "IGHV1-2*01", "clone_id": f"c{i}"})
    df = pl.DataFrame(rows)
    assert genotype_candidates(profile(df), calls=df, clone_column="clone_id").height == 0
    got = genotype_candidates(profile(df), calls=df, clone_column="clone_id",
                              min_frequency=0.35)
    assert got.height == 1
    assert got["frequency"].item() == pytest.approx(0.40)


def test_subjects_are_kept_apart():
    # A polymorphism is a property of a person. Pooling two subjects where only one carries it
    # halves the frequency and can hide it entirely.
    carrier = cohort(n=20, subject="d1")
    # 20 carriers against 30 non-carriers: 20/50 = 0.40, below the 0.5 threshold. Sized so the
    # carrier is a real minority rather than sitting exactly on the boundary.
    other = pl.DataFrame([{"sequence_id": f"d2_s{i}", "sequence_alignment": mutate(G, 30 + i),
                           "germline_alignment": G, "v_call": "IGHV1-2*01",
                           "subject_id": "d2", "clone_id": f"d2_c{i}"} for i in range(30)])
    df = pl.concat([carrier, other])
    pooled = genotype_candidates(profile(df), calls=df, clone_column="clone_id")
    split = genotype_candidates(profile(df), calls=df, clone_column="clone_id",
                                subject_column="subject_id")
    assert pooled.height == 0, "pooling must dilute it below the threshold"
    assert split.height == 1
    assert split["subject_id"].item() == "d1"


def test_different_alleles_are_kept_apart():
    a, b = cohort(n=12, allele="IGHV1-2*01", subject="d1"), cohort(n=12, allele="IGHV3-23*01",
                                                                  subject="d2")
    df = pl.concat([a, b])
    got = genotype_candidates(profile(df), calls=df, clone_column="clone_id",
                              min_observations=12)
    assert sorted(got["v_call"].to_list()) == ["IGHV1-2*01", "IGHV3-23*01"]


def test_calls_are_required_not_guessed():
    df = cohort()
    with pytest.raises(ValueError, match="needs `calls`"):
        genotype_candidates(profile(df))


def test_a_missing_calls_column_is_named():
    df = cohort()
    with pytest.raises(ValueError, match="subject"):
        genotype_candidates(profile(df), calls=df.drop("subject_id"),
                            subject_column="subject_id")


def test_an_impossible_frequency_is_refused():
    df = cohort()
    with pytest.raises(ValueError, match="min_frequency"):
        genotype_candidates(profile(df), calls=df, min_frequency=0)


def test_nothing_found_is_an_empty_frame_with_the_full_schema():
    df = cohort(n=3)
    got = genotype_candidates(profile(df), calls=df, clone_column="clone_id")
    assert got.height == 0
    assert "frequency" in got.columns and got.schema["position"] == pl.Int64


# ------------------------------------------------------------------ masking

def test_masking_moves_numerator_and_denominator_together():
    # Dropping the mutation alone would lower every rate by moving a real opportunity into
    # neither column; dropping the opportunity alone would strand a mutation with no denominator.
    df = cohort()
    tables = profile(df)
    cand = genotype_candidates(tables, calls=df, clone_column="clone_id")
    masked = apply_genotype_mask(tables, cand, calls=df)
    assert masked["mutations"].height == tables["mutations"].height - 20
    gated = masked["opportunities"].filter(pl.col("mask_reason") == "germline_genotype")
    assert gated.height == 20
    assert not gated["callable"].any()


def test_the_gated_positions_stay_readable_afterwards():
    df = cohort()
    tables = profile(df)
    masked = apply_genotype_mask(tables, genotype_candidates(tables, calls=df,
                                                             clone_column="clone_id"), calls=df)
    assert (masked["opportunities"].filter(pl.col("mask_reason") == "germline_genotype")
            ["position"].unique().to_list() == [10])


def test_masking_nothing_returns_the_tables_unchanged():
    df = cohort(n=3)
    tables = profile(df)
    empty = genotype_candidates(tables, calls=df, clone_column="clone_id")
    assert apply_genotype_mask(tables, empty, calls=df) is tables


def test_masking_leaves_other_sequences_alone():
    carrier = cohort(n=20, subject="d1")
    other = pl.DataFrame([{"sequence_id": f"d2_s{i}", "sequence_alignment": mutate(G, 9, 30 + i),
                           "germline_alignment": G, "v_call": "IGHV9-9*01",
                           "subject_id": "d2", "clone_id": f"d2_c{i}"} for i in range(20)])
    df = pl.concat([carrier, other])
    tables = profile(df)
    cand = genotype_candidates(tables, calls=df, clone_column="clone_id").filter(
        pl.col("v_call") == "IGHV1-2*01")
    masked = apply_genotype_mask(tables, cand, calls=df)
    survivors = masked["mutations"].filter(pl.col("sequence_id").str.starts_with("d2_"))
    assert (survivors["position"] == 10).sum() == 20   # the other allele is untouched


# ------------------------------------------------------------------ report

def test_the_report_counts_length_mismatches():
    df = pl.DataFrame([{"sequence_id": "a", "sequence_alignment": G, "germline_alignment": G},
                       {"sequence_id": "b", "sequence_alignment": G[:-3],
                        "germline_alignment": G}])
    got = alignment_report(df)
    assert got["n_sequences"].item() == 2
    assert got["n_length_mismatch"].item() == 1


def test_the_report_counts_gaps_and_clones():
    df = pl.DataFrame([{"sequence_id": "a", "sequence_alignment": "AC-T",
                        "germline_alignment": "ACGT", "clone_id": "c1"},
                       {"sequence_id": "b", "sequence_alignment": "ACGT",
                        "germline_alignment": "ACGT", "clone_id": "c1"}])
    got = alignment_report(df)
    assert got["n_with_gaps"].item() == 1
    assert got["n_clones"].item() == 1


# --- #251: a donor genotype arrives by one of three routes, and all three are the same thing ---


def _genotype_tsv(tmp_path):
    p = tmp_path / "genotype.tsv"
    p.write_text("allele\nIGHV1-2*02\nIGHV1-2*04\nIGHV3-23*01\n")
    return p


def test_the_three_genotype_routes_give_one_genotype(tmp_path):
    from vdjtools.lineage import genotype_digest, load_genotype

    names = load_genotype(["IGHV1-2*02", "IGHV1-2*04", "IGHV3-23*01"])
    from_file = load_genotype(_genotype_tsv(tmp_path))
    from_mapping = load_genotype(dict(names))
    assert names == from_file == from_mapping
    # The digest is over the alleles, so it cannot record which route was taken.
    assert genotype_digest(names) == genotype_digest(from_file) == genotype_digest(from_mapping)


def test_an_allele_the_reference_cannot_call_is_refused(tmp_path):
    from vdjtools.lineage import load_genotype

    with pytest.raises(ValueError, match="could never be called"):
        load_genotype(["IGHV1-2*02", "IGHV1-2*99"])
    # ... and the check is skippable for a caller working off another reference.
    assert "IGHV1-2" in load_genotype(["IGHV1-2*99"], organism=None)


def test_an_empty_genotype_is_refused_rather_than_restricting_nothing():
    from vdjtools.lineage import load_genotype

    with pytest.raises(ValueError, match="empty genotype"):
        load_genotype([])


def test_not_genotyped_and_unchanged_are_different_answers():
    from vdjtools.lineage import restrict_genotype

    df = pl.DataFrame({"v_call": ["IGHV1-2*01,IGHV1-2*02", "IGHV1-2*01", "IGHV3-23*01",
                                  "IGHV4-34*01"]})
    out = restrict_genotype(df, ["IGHV1-2*02", "IGHV1-2*04", "IGHV3-23*01"])
    assert out["genotype_status"].to_list() == ["narrowed", "contradicted", "unchanged",
                                                "not_genotyped"]
    # A gene the genotype never named keeps its call; a gene it named and contradicts goes empty,
    # as a value rather than a dropped row.
    assert out["v_call_genotyped"].to_list() == ["IGHV1-2*02", "", "IGHV3-23*01", "IGHV4-34*01"]
    assert out.height == df.height
    # The aligner's own call survives beside the restricted one.
    assert out["v_call"].to_list() == df["v_call"].to_list()


def test_a_restriction_that_removes_nothing_is_byte_identical():
    from vdjtools.lineage import restrict_genotype

    df = pl.DataFrame({"v_call": ["IGHV1-2*04,IGHV1-2*02"]})
    out = restrict_genotype(df, ["IGHV1-2*02", "IGHV1-2*04"])
    assert out["v_call_genotyped"][0] == "IGHV1-2*04,IGHV1-2*02"
    assert out["genotype_status"][0] == "unchanged"


def test_restrict_genotype_names_a_missing_call_column():
    from vdjtools.lineage import restrict_genotype

    with pytest.raises(ValueError, match="missing column 'v_call'"):
        restrict_genotype(pl.DataFrame({"sequence_id": ["a"]}), ["IGHV1-2*02"])
