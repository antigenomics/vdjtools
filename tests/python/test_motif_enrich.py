"""VDJdb annotation enrichment: HLA parsing, the control null, and the tests built on it."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

pytest.importorskip("vdjmatch")

from vdjtools.motif.enrich import (  # noqa: E402
    annotate, collapse_families, epitope_enrichment, hla_enrichment, hla_matches, parse_hla,
)

AA = list("ACDEFGHIKLMNPQRSTVWY")


@pytest.fixture(scope="module")
def toy():
    """A database with one reachable-but-common epitope and one planted epitope."""
    rng = np.random.default_rng(7)
    pool = ["CASS" + "".join(rng.choice(AA, 6)) + "EQYF" for _ in range(400)]
    planted = ["CASSPL" + a + "NTEQYF" for a in AA]
    db = pl.DataFrame({
        "cdr3": pool + planted,
        "epitope": ["COMMON"] * len(pool) + ["PLANTED"] * len(planted),
        "mhc_a": ["HLA-B*07:02"] * len(pool) + ["HLA-A*02:01"] * len(planted),
        "mhc_b": ["B2M"] * (len(pool) + len(planted)),
        "mhc_class": ["MHCI"] * (len(pool) + len(planted)),
        "v": ["TRBV19"] * (len(pool) + len(planted)),
        "j": ["TRBJ2-7"] * (len(pool) + len(planted))})
    sample = pl.DataFrame({"junction_aa": list(rng.choice(pool, 250, replace=False)) + planted[:14],
                           "v_call": ["TRBV19"] * 264, "j_call": ["TRBJ2-7"] * 264})
    control = pl.DataFrame({"junction_aa": list(rng.choice(pool, 250, replace=False)),
                            "v_call": ["TRBV19"] * 250, "j_call": ["TRBJ2-7"] * 250})
    return db, sample, control


# ----------------------------------------------------------------------------------- HLA parsing

def test_hla_parsing_is_prefix_compatible_in_both_directions():
    assert parse_hla("HLA-A*02:01 B*07") == [("A", ("02", "01")), ("B", ("07",))]
    assert parse_hla(["A*02:01:01:02"]) == [("A", ("02", "01"))]   # truncated to two fields
    donor = parse_hla("A*02:01")
    assert hla_matches("HLA-A*02:01", donor)
    assert hla_matches("HLA-A*02", donor), "a coarser database restriction must still match"
    assert not hla_matches("HLA-A*03:01", donor)
    assert not hla_matches("HLA-B*02:01", donor), "the gene has to agree, not just the fields"


def test_non_hla_mhc_cells_never_match():
    """A class-I ``mhc_b`` is ``B2M`` for every record; if it matched, every hit would be HLA-matched."""
    donor = parse_hla("A*02:01 B*07:02")
    for cell in ("B2M", "H-2Db", "MHC class I", "", None):
        assert not hla_matches(cell, donor), cell


def test_a_cell_listing_several_alleles_matches_if_any_does():
    assert hla_matches("HLA-A*02:01,HLA-A*24:02", parse_hla("A*24:02"))


# ------------------------------------------------------------------------------------- annotate

def test_an_empty_database_raises_instead_of_annotating_nothing(toy):
    """`vdjmatch.db.load(species="human")` returns zero rows -- silently, until this guard."""
    db, sample, _ = toy
    with pytest.raises(ValueError, match="database is empty"):
        annotate(sample, db.clear())


def test_hla_restriction_filters_the_database_before_the_search(toy):
    db, sample, _ = toy
    hits = annotate(sample, db, hla="A*02:01")
    assert hits["epitope"].unique().to_list() == ["PLANTED"]
    assert annotate(sample, db, hla="B*07:02")["epitope"].unique().to_list() == ["COMMON"]


def test_gene_matching_requires_the_column_to_exist(toy):
    db, sample, _ = toy
    assert annotate(sample, db, match_v=True, match_j=True).height > 0
    with pytest.raises(ValueError, match="database has no"):
        annotate(sample, db.drop("v"), match_v=True)


# ----------------------------------------------------------------------------------- enrichment

def test_a_planted_epitope_is_enriched_and_a_shared_one_is_not(toy):
    db, sample, control = toy
    e = epitope_enrichment(annotate(sample, db), annotate(control, db), db=db)
    planted = e.filter(pl.col("epitope") == "PLANTED").row(0, named=True)
    assert planted["q_value"] < 0.01 and planted["log_odds"] > 2
    assert planted["log_odds_lo"] > 0, "the interval must exclude no-enrichment"
    common = e.filter(pl.col("epitope") == "COMMON")
    assert common.is_empty() or float(common["p_value"][0]) > 0.05


def test_the_beta_binomial_is_the_conservative_one(toy):
    """A zero control count is exactly where a plain Binomial invents certainty."""
    db, sample, control = toy
    h, ch = annotate(sample, db), annotate(control, db)
    bb = epitope_enrichment(h, ch, db=db, test="beta-binomial")
    bi = epitope_enrichment(h, ch, db=db, test="binomial")
    pb = bb.filter(pl.col("epitope") == "PLANTED")["p_value"][0]
    pi = bi.filter(pl.col("epitope") == "PLANTED")["p_value"][0]
    assert pi < pb, f"binomial {pi:.3g} should be more liberal than beta-binomial {pb:.3g}"


def test_both_sides_are_conditioned_on_having_matched(toy):
    """Depth must cancel: doubling the sample's unmatched clonotypes cannot change the answer."""
    db, sample, control = toy
    rng = np.random.default_rng(3)
    # Length 18, so it cannot match the length-14 pool by accident.
    junk = pl.DataFrame({"junction_aa": ["CASS" + "".join(rng.choice(AA, 10)) + "EQYF"
                                         for _ in range(3000)],
                         "v_call": ["TRBV19"] * 3000, "j_call": ["TRBJ2-7"] * 3000})
    ch = annotate(control, db)
    a = epitope_enrichment(annotate(sample, db), ch, db=db)
    b = epitope_enrichment(annotate(pl.concat([sample, junk]), db), ch, db=db)
    ra = a.filter(pl.col("epitope") == "PLANTED").row(0, named=True)
    rb = b.filter(pl.col("epitope") == "PLANTED").row(0, named=True)
    assert ra["n_matched"] == rb["n_matched"], "unmatched clonotypes must not enter the denominator"
    assert ra["p_value"] == pytest.approx(rb["p_value"])


def test_a_side_that_matched_nothing_raises(toy):
    db, sample, _ = toy
    empty = pl.DataFrame({"junction_aa": ["CAAAAAAAAAAF"], "v_call": ["TRBV19"],
                          "j_call": ["TRBJ2-7"]})
    with pytest.raises(ValueError, match="one side matched nothing"):
        epitope_enrichment(annotate(sample, db), annotate(empty, db), db=db)


def test_min_db_size_drops_groups_neither_side_can_estimate(toy):
    db, sample, control = toy
    h, ch = annotate(sample, db), annotate(control, db)
    assert epitope_enrichment(h, ch, db=db, min_db_size=10_000).height == 0


# -------------------------------------------------------------------------------- family collapse

def test_collapse_families_makes_one_convergent_family_one_unit(toy):
    """Fifty neighbours of one clonotype are one observation; counting them fifty times is the
    single largest source of false confidence in an annotation table."""
    db, sample, _ = toy
    h = collapse_families(annotate(sample, db))
    planted = h.filter(pl.col("epitope") == "PLANTED")
    assert planted["junction_aa"].n_unique() > 5
    assert planted["family_id"].n_unique() == 1, "the planted 1-substitution star is one family"
    assert h["family_id"].null_count() == 0


# ----------------------------------------------------------------------------------- HLA read-out

def test_hla_enrichment_reads_the_donors_own_alleles_off_an_unrestricted_hit_list(toy):
    db, sample, control = toy
    h, ch = annotate(sample, db), annotate(control, db)
    g = hla_enrichment(h, ch, hla="A*02:01").row(0, named=True)
    assert g["log_odds"] > 1 and g["p_value"] < 0.05
    # The donor who carries the COMMON restriction instead sees no enrichment.
    g2 = hla_enrichment(h, ch, hla="B*07:02").row(0, named=True)
    assert g2["log_odds"] < 0


def test_non_productive_junctions_are_dropped_not_fatal(toy):
    """`_` and `*` abort the seqtree index build; a real repertoire carries thousands of them."""
    db, sample, _ = toy
    dirty = pl.concat([sample, pl.DataFrame({"junction_aa": ["CASS_LGQ*EQYF", "CASSXXGQAEQYF"],
                                             "v_call": ["TRBV19"] * 2,
                                             "j_call": ["TRBJ2-7"] * 2})])
    with pytest.warns(UserWarning, match="non-productive"):
        hits = annotate(dirty, db)
    assert hits.height == annotate(sample, db).height
