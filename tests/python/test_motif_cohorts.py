"""Real-cohort validation of paratope motif discovery.

Heavy: these read multi-hundred-megabyte cohorts and run discovery over 0.4-4.6M clonotypes. They
are gated on ``RUN_COHORT=1`` (the repo's ``RUN_BENCHMARK`` pattern) except the VDJdb epitope check,
which is marked ``slow``.

Every threshold here is a **measured** number, recorded next to the assertion. When one moves, the
comment says what it was, so a regression is distinguishable from a data update.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("vdjmatch")

from vdjtools.io import read  # noqa: E402
from vdjtools.motif import discover, motif_frame, motif_logo, motif_pwm  # noqa: E402
from vdjtools.motif.pipeline import load_control  # noqa: E402
from vdjtools.overlap.tcrnet import build_grouped_control  # noqa: E402

TBEV = Path.home() / "hf/airr_tbev_vac/samples"
FLU = Path.home() / "hf/airr_flu_vac/samples"
ANKS = Path.home() / "hf/airr_ankspond/new"

cohort = pytest.mark.skipif(not os.getenv("RUN_COHORT"),
                            reason="set RUN_COHORT=1 to run the real-cohort validation")


def _need(p: Path):
    if not p.exists():
        pytest.skip(f"{p} not available locally")
    return p


def _n_meta(target, control, *, preset="indel", min_size=3):
    """Discover in ``target`` against ``control``; return (all, size>=5) paratope motif counts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gc = build_grouped_control(control, grouping="vj")
        _, s = discover(target, preset=preset, control=gc, locus="TRB", min_size=min_size)
    return s.height, s.filter(pl.col("size") >= 5).height, s


# --------------------------------------------------------------------------- VDJdb


@pytest.mark.slow
def test_paratope_motifs_are_epitope_pure_on_vdjdb():
    """Discovery run blind over ALL of VDJdb's human TRB records recovers epitope structure.

    Nothing tells `discover` about epitopes: it sees one pooled repertoire of 110k clonotypes over
    304 epitopes and clusters it against a healthy control. If the paratope motifs it returns are
    epitope-pure, the clustering is finding real specificity groups rather than sequence artefacts.

    Measured 2026-08-14 (VDJdb 2026-06-11-ZENODO): 7,101 members in 458 paratope motifs over 123
    epitopes, purity 0.9187, normalized_purity 0.8849, homogeneity 0.8920, against a size-matched
    label shuffle at 0.3343 +/- 0.0024 -- a delta of +0.584, above the shuffle maximum in 100/100.
    """
    pytest.importorskip("sklearn")
    import vdjmatch.db as db

    from vdjtools.sc.cluster_eval import cluster_eval

    v = db.load(asset="slim")
    v = (v.filter((pl.col("species") == "HomoSapiens") & (pl.col("gene") == "TRB"))
         .select(pl.col("cdr3").alias("junction_aa"),
                 pl.col("v").str.replace(r"\*.*$", "").alias("v_call"),
                 pl.col("j").str.replace(r"\*.*$", "").alias("j_call"), pl.col("epitope"))
         .drop_nulls().unique())
    big = v.group_by("epitope").len().filter(pl.col("len") >= 10)
    v = (v.join(big.select("epitope"), on="epitope")
         # One label per clonotype: a junction listed against two epitopes cannot be scored.
         .unique(subset=["junction_aa", "v_call", "j_call"], keep="first")
         .with_columns(pl.lit(1).alias("duplicate_count")))
    assert v.height > 50_000, f"only {v.height} VDJdb records; is the release stale?"

    try:
        ctl = load_control(species="human", locus="TRB")
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"control repertoire unavailable: {e}")

    _, _, _ = None, None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, s = discover(v, preset="strict",
                        control=build_grouped_control(ctl, grouping="vj"),
                        locus="TRB", min_size=3)
    lab = m.join(v, on=["junction_aa", "v_call", "j_call"], how="left").drop_nulls("epitope")
    assert lab.height > 3_000, f"only {lab.height} clustered members"

    truth = np.array(lab["epitope"].to_list())
    pred = np.array(lab["motif_id"].to_list())
    ev = cluster_eval(truth, pred)                      # NOTE: (true, pred), not (pred, true)
    assert ev["purity"] >= 0.85, ev                      # measured 0.9187
    assert ev["normalized_purity"] >= 0.55, ev           # measured 0.8849

    # The gate that does not depend on guessing an absolute: beat a size-matched label shuffle.
    rng = np.random.default_rng(0)
    null = np.array([cluster_eval(rng.permutation(truth), pred)["purity"] for _ in range(100)])
    assert ev["purity"] - null.mean() >= 0.25, (ev["purity"], null.mean())   # measured +0.584
    assert (ev["purity"] > null).all(), "purity did not beat every shuffle"


# --------------------------------------------------------------------------- TBE vaccination


@cohort
def test_tbev_response_exceeds_its_replicate_negative_control():
    """Donor IZ, TBE vaccination: post-vaccination timepoints yield paratope motifs, replicates none.

    The background is the donor's OWN day-0 repertoire, so this is the differential contrast --
    "what is convergent at day 15 that was not already convergent at day 0". The negative control is
    the second day-0 library of the same donor, which must yield nothing.

    Measured 2026-08-14, bulk F1 libraries: day7 0, day15 2, day60 4 paratope motifs, and the day-0
    F2 replicate 0. The direction cannot be a depth artefact: the negative control has MORE reads
    (910,571) than either positive (day15 622,120; day60 691,094), so if depth were driving this it
    would drive the control hardest.
    """
    _need(TBEV)
    d0 = read(TBEV / "IZ_0_bulk_F1.airr.tsv.gz", fmt="airr")
    neg = read(TBEV / "IZ_0_bulk_F2.airr.tsv.gz", fmt="airr")
    d15 = read(TBEV / "IZ_15_bulk_F1.airr.tsv.gz", fmt="airr")

    reads = {k: int(v["duplicate_count"].sum()) for k, v in
             (("d0", d0), ("neg", neg), ("d15", d15))}
    assert reads["neg"] > reads["d15"], (
        "the negative control must not be shallower than the positive, or a null there proves "
        f"nothing: {reads}")

    n_neg, _, _ = _n_meta(neg, d0)
    n_pos, big_pos, _ = _n_meta(d15, d0)
    assert n_neg == 0, f"the day-0 replicate yielded {n_neg} paratope motifs; expected 0"
    assert n_pos >= 1, f"day 15 yielded {n_pos}; measured 2"
    assert big_pos >= 1, f"day 15 yielded {big_pos} of size >= 5; measured 2"


# --------------------------------------------------------------------------- influenza


@cohort
def test_a_differential_contrast_must_be_depth_matched():
    """Donor YB, influenza: the raw day-5 excess is a sequencing-depth artefact.

    This is a *negative* result kept as a regression test, because it is the failure mode of the
    whole differential design. Raw, day 5 (887,146 clonotypes) against day 0 (464,357) gives 43
    paratope motifs while the day-0 F1-vs-F2 replicate control gives 7 -- which reads as a strong
    response. Downsample every arm to the day-0 read count and it evaporates: day5 10, day12 1,
    and the negative control 11. There is no excess over the control in this donor.

    So the differential (parent-sample) background is depth-sensitive and MUST be depth-matched.
    The TBE result above survives precisely because its control is the deeper library.
    """
    _need(FLU)
    from vdjtools.preprocess import downsample

    d0 = read(FLU / "YB14_0_F1.airr.tsv.gz", fmt="airr")
    n = int(d0["duplicate_count"].sum())
    raw = {name: read(FLU / f, fmt="airr")
           for name, f in (("d5", "YB14_5_F1.airr.tsv.gz"), ("neg", "YB14_0_F2.airr.tsv.gz"))}

    # Raw: the response looks large.
    n_raw_pos, _, _ = _n_meta(raw["d5"], d0)
    n_raw_neg, _, _ = _n_meta(raw["neg"], d0)
    assert n_raw_pos > 2 * n_raw_neg, (
        f"expected the raw contrast to look inflated ({n_raw_pos} vs {n_raw_neg}); measured 43 vs 7")

    # Depth-matched: it does not survive.
    ds = {k: (downsample(v, n, seed=0) if int(v["duplicate_count"].sum()) > n else v)
          for k, v in raw.items()}
    n_pos, _, _ = _n_meta(ds["d5"], d0)
    n_neg, _, _ = _n_meta(ds["neg"], d0)
    assert n_pos <= n_neg * 2, (
        f"depth-matched day5 {n_pos} vs control {n_neg}; measured 10 vs 11. If this now shows a "
        "real excess, the finding changed and should be reported, not silently passed.")


# --------------------------------------------------------------------------- ankylosing spondylitis


@cohort
def test_ankspond_b27_matched_contrast_recovers_the_published_motif():
    """The Komech TRBV9/TRBJ2-3 motif, found de novo in the only interpretable contrast.

    WARNING: B27 carriage is 26/27 confounded with AS in this cohort, so "AS vs healthy" cannot
    separate disease from carriage. Only the B27-MATCHED contrast can: AS/B27+ against *healthy*
    B27+. And only ``new/`` is loaded -- 38 of the 40 ``old/`` donors reappear here, so pooling the
    two folders double-counts.

    Measured 2026-08-14: all 10 published motif members are present across 16 of the 26 AS/B27+
    donors (``CASSVGLYSTDTQYF`` in 12 donors, 4,526 reads) against ONE row in one of the 12 HD/B27+
    donors. Discovery over the pooled 4.2M unique AS/B27+ clonotypes returns 304 paratope motifs, and
    the one containing ``CASSVGLYSTDTQYF`` is TRBV9/TRBJ2-3 with 19 members.
    """
    _need(ANKS)
    MOTIF = ["CASSVGLYSTDTQYF", "CASSVGLFSTDTQYF", "CASSVGVYSTDTQYF", "CASSVATYSTDTQYF",
             "CASSLGLFSTDTQYF", "CASSAGLFSTDTQYF", "CASSPGLFSTDTQYF", "CASSVGGFGDTQYF",
             "CASSAGLYSTDTQYF", "CASSVGTYSTDTQYF"]
    TARGET = "CASSVGLYSTDTQYF"

    md = pl.read_csv(ANKS / "metadata.tsv", separator="\t", infer_schema_length=10_000)

    def load(status, b27):
        sel = md.filter((pl.col("disease_status") == status) & (pl.col("b27") == b27))
        frames = [read(ANKS / f"{r['sample_name']}.tsv.gz", fmt="airr")
                  .with_columns(pl.lit(r["donor_id"]).alias("donor"))
                  for r in sel.iter_rows(named=True)
                  if (ANKS / f"{r['sample_name']}.tsv.gz").exists()]
        return pl.concat(frames, how="diagonal")

    as_pos, hd_pos = load("as", "pos"), load("hd", "pos")
    # Guardrail: `new/` only, and every donor distinct.
    assert as_pos["donor"].n_unique() >= 20, as_pos["donor"].n_unique()
    assert hd_pos["donor"].n_unique() >= 10, hd_pos["donor"].n_unique()

    in_as = as_pos.filter(pl.col("junction_aa").is_in(pl.Series(MOTIF).implode()))
    in_hd = hd_pos.filter(pl.col("junction_aa").is_in(pl.Series(MOTIF).implode()))
    assert in_as["donor"].n_unique() >= 10, in_as["donor"].n_unique()          # measured 16
    assert in_hd["donor"].n_unique() <= 3, (                                   # measured 1
        f"the motif appears in {in_hd['donor'].n_unique()} healthy B27+ donors; it is supposed to "
        "be near-absent there, and that is the whole claim")

    def collapse(df):
        return (df.group_by(["junction_aa", "v_call", "j_call"])
                .agg(pl.col("duplicate_count").sum()))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, _ = discover(collapse(as_pos), preset="strict",
                        control=build_grouped_control(collapse(hd_pos), grouping="vj"),
                        locus="TRB", min_size=3)
    hit = m.filter(pl.col("junction_aa") == TARGET)
    assert hit.height == 1, f"{TARGET} was not recovered de novo"
    fam = m.filter(pl.col("motif_id") == hit["motif_id"][0])
    assert fam.height >= 10, f"the family has {fam.height} members; measured 19"
    assert fam["v_call"].mode()[0] == "TRBV9"
    assert fam["j_call"].mode()[0] == "TRBJ2-3"

    # And the germline flanks must be flat once the background is matched.
    logo = motif_logo(motif_pwm(
        motif_frame(fam.with_columns(pl.lit(1.0).alias("weight"))),
        background=hd_pos, locus="TRB"))
    flank = logo.filter((pl.col("symbol") != "-")
                        & (pl.col("position").is_in(pl.Series([0, 1, 2, 3, 12, 13, 14]).implode())))
    assert float(flank["h_sel"].abs().max()) < 0.3, (
        "the germline CASS / TDTQYF flanks still carry selection; the background is not matching")
    core = logo.filter((pl.col("symbol") != "-")
                       & (pl.col("position") >= 4) & (pl.col("position") <= 8))
    assert float(core["h_sel"].max()) > 0.5, "no selection signal in the non-templated core"
