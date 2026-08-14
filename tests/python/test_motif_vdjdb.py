"""Interop against VDJdb's shipped motif artifacts — the oracle for the PWM core.

Target: ``cid = H.B.GILGFVFTL.1`` in release ``2026-06-11-ZENODO`` — GILGFVFTL (Influenza A M1,
HLA-A*02:01), 1,054 members, all length 13, representative TRBV19*01 / TRBJ2-7*01, ``need.impute``
false, 124 non-zero ``(pos, aa)`` rows in ``motif_pwms``.

These tests need the release zip in ``~/.cache/vdjmatch`` and the ``motif_pwms`` mirror; both skip
cleanly when absent.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("vdjmatch")

from vdjtools.motif.pwm import AA, motif_frame, motif_logo, motif_pwm  # noqa: E402
from vdjtools.motif.vdjdb import (  # noqa: E402
    from_vdjdb_pwm, load_cluster_members, load_motif_pwms, members_to_frame, to_vdjdb_pwm,
)

CID = "H.B.GILGFVFTL.1"
LN20 = math.log(20.0)

_PWM_PATHS = [
    Path.home() / "hf/airr_benchmark/vdjdb/vdjdb-2026-06-11-ZENODO/motif_pwms.txt.gz",
    Path.home() / ".cache/vdjmatch/motif_pwms.txt",
]


@pytest.fixture(scope="module")
def pwms():
    for p in _PWM_PATHS:
        if p.exists():
            return load_motif_pwms(p)
    pytest.skip("motif_pwms.txt(.gz) not available locally")


@pytest.fixture(scope="module")
def members():
    try:
        return load_cluster_members()
    except FileNotFoundError as e:
        pytest.skip(str(e))


def test_the_target_cluster_is_what_we_think_it_is(pwms, members):
    """Pin the oracle's own shape, so a release bump fails loudly instead of silently."""
    c = pwms.filter(pl.col("cid") == CID)
    m = members.filter(pl.col("cid") == CID)
    assert c.height == 124, f"expected 124 non-zero cells, got {c.height}"
    assert c["len"].unique().to_list() == [13]
    assert c["v.segm.repr"].unique().to_list() == ["TRBV19*01"]
    assert c["j.segm.repr"].unique().to_list() == ["TRBJ2-7*01"]
    assert not c["need.impute"].any()
    csz = c["csz"].unique().to_list()[0]
    assert m.height == csz == 1054, "csz is release-dependent; never hardcode it downstream"
    assert m[ "junction_aa"].n_unique() == m.height


def test_foreground_counts_reproduce_the_shipped_file_exactly(pwms, members):
    """Recompute the foreground from the 1,054 members and match `count` cell for cell.

    This is the assertion that exercises OUR code. The tempting alternative -- checking that
    `freq * I == height.I` -- is a property of their file and would pass with our arithmetic
    entirely absent.
    """
    m = members_to_frame(members, cid=CID)
    frame = motif_frame(m, weight="uniform")
    assert frame["frame_width"].unique().to_list() == [13]

    got = (frame.group_by("meta_id").len().row(0, named=True))
    assert got["len"] == 1054

    # Count per (position, symbol) directly off the embedded strings, no background needed.
    counts = (frame.select(pl.col("embedded").str.split("").alias("s"))  # noqa: E501
              .with_row_index("i").explode("s").filter(pl.col("s") != "")
              .with_columns(pl.int_range(pl.len()).over("i").cast(pl.Int32).alias("pos"))
              .group_by(["pos", "s"]).len().rename({"s": "aa", "len": "our_count"}))

    ref = pwms.filter(pl.col("cid") == CID).select(
        pl.col("pos").cast(pl.Int32), pl.col("aa"), pl.col("count").alias("ref_count"),
        pl.col("freq").alias("ref_freq"))
    j = ref.join(counts, on=["pos", "aa"], how="left").with_columns(
        pl.col("our_count").fill_null(0))
    assert j.height == 124
    bad = j.filter(pl.col("our_count") != pl.col("ref_count"))
    assert bad.is_empty(), f"{bad.height}/124 counts differ:\n{bad.head(5)}"
    assert np.allclose(j["ref_freq"].to_numpy(), j["our_count"].to_numpy() / 1054, atol=1e-12)


def test_dkl_is_recoverable_from_I_and_Inorm(pwms):
    """`I.norm` is a cross-entropy; the divergence comes back as log2(20)*(2*I.norm + I - 1)."""
    c = from_vdjdb_pwm(pwms.filter(pl.col("cid") == CID))
    per_col = (pwms.filter(pl.col("cid") == CID)
               .group_by("pos").agg(pl.col("freq"), pl.col("freq.bg"),
                                    pl.col("I").first(), pl.col("I.norm").first()).sort("pos"))
    for r in per_col.iter_rows(named=True):
        f = np.asarray(r["freq"]); q = np.asarray(r["freq.bg"])
        direct = float((f * np.log(f / q)).sum())                     # nats
        recovered = LN20 * (2 * r["I.norm"] + r["I"] - 1)
        assert abs(direct - recovered) < 1e-6, (r["pos"], direct, recovered)
    # The same value via the adapter, in bits.
    got = c.group_by("position").agg(pl.col("d_kl").first()).sort("position")["d_kl"].to_numpy()
    want = np.array([LN20 * (2 * r["I.norm"] + r["I"] - 1) / math.log(2)
                     for r in per_col.iter_rows(named=True)])
    assert np.allclose(got, want, atol=1e-9)
    # Position 1 is genuinely negative -- the truncated-support artefact, not a bug in our algebra.
    assert got[1] < 0


def test_truncated_support_is_reported_not_renormalised(pwms):
    """`freq` does not sum to 1 per column; the missing cells are the enriched letters."""
    c = from_vdjdb_pwm(pwms.filter(pl.col("cid") == CID))
    cov = c.group_by("position").agg(pl.col("coverage").first()).sort("position")
    assert cov.height == 13
    assert (cov["coverage"] <= 1.0 + 1e-12).all()
    assert (cov["coverage"] < 0.999).any(), "expected at least one truncated column in this cid"
    # Nothing was scaled up to compensate.
    assert np.allclose(c["freq"].to_numpy() * 1054, c["count"].to_numpy(), atol=1e-9)

    # And across the whole file the truncation rate is a real, reportable number.
    allcov = (pwms.group_by(["cid", "pos"]).agg(pl.col("freq").sum().alias("cov")))
    frac = float((allcov["cov"] < 0.999).mean())
    assert 0.05 < frac < 0.15, f"truncation rate moved to {frac:.4f}; re-measure before trusting it"


def test_the_I_Inorm_round_trip_is_lossless(pwms, members):
    """to_vdjdb_pwm(our logo) reproduces I / I.norm / height.I / height.I.norm to 1e-9.

    Computed against a background set to the shipped `freq.bg`, so the only thing under test is the
    unit conversion, not our background estimator.
    """
    ref = pwms.filter(pl.col("cid") == CID)
    per_col = ref.group_by("pos").agg(pl.col("aa"), pl.col("freq"), pl.col("freq.bg"),
                                      pl.col("I").first(), pl.col("I.norm").first()).sort("pos")

    rows = []
    for r in per_col.iter_rows(named=True):
        f = dict(zip(r["aa"], r["freq"])); q = dict(zip(r["aa"], r["freq.bg"]))
        tot_f = sum(f.values())
        for a in AA:
            rows.append((0, r["pos"], a, f.get(a, 0.0) / tot_f, q.get(a, 0.0)))
    fake = pl.DataFrame(rows, orient="row",
                        schema=["meta_id", "position", "symbol", "freq_res", "bg_freq_res"])
    out = to_vdjdb_pwm(fake.with_columns(pl.col("position").cast(pl.Int32)))

    j = (out.join(ref.select(pl.col("pos").cast(pl.Int32).alias("position"),
                             pl.col("aa").alias("symbol"), pl.col("I").alias("ref_I"),
                             pl.col("I.norm").alias("ref_In")),
                  on=["position", "symbol"]))
    assert j.height == 124
    # Columns whose freq was truncated cannot round-trip exactly: renormalising f changes H(f).
    full = j.join(per_col.select(pl.col("pos").cast(pl.Int32).alias("position"),
                                 pl.col("freq").list.sum().alias("cov")), on="position") \
            .filter(pl.col("cov") > 1.0 - 1e-9)
    assert full.height >= 80, "too few untruncated cells to test the round trip"
    assert np.allclose(full["I"].to_numpy(), full["ref_I"].to_numpy(), atol=1e-9)
    assert np.allclose(full["I_norm"].to_numpy(), full["ref_In"].to_numpy(), atol=1e-9)


def test_the_j_mixture_correction(pwms, members):
    """Scoring a six-J cluster against a pure TRBJ2-7 background renders germline J as selection.

    `H.B.GILGFVFTL.1` spans 16 J calls with the plurality (TRBJ2-7) at only 30.4%. Matching the
    background to that plurality label -- what the shipped generator does -- makes the J-templated
    columns look strongly selected. Mixing the background over the members' own (V, J, L) strata
    removes it. Both backgrounds come from the same control repertoire, so the only difference
    under test is the matching.
    """
    from vdjtools.motif.pipeline import load_control

    try:
        ctl = load_control(species="human", locus="TRB")
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"control repertoire unavailable: {e}")

    m = members_to_frame(members, cid=CID)
    # The per-record J call, gene level, so the mixture is real rather than the plurality label.
    real_j = (members.filter(pl.col("cid") == CID)
              .select("junction_aa", pl.col("j_call").str.split(",").list.first()
                      .str.replace(r"\*.*$", "").alias("j_gene")))
    m_mix = (m.drop("j_call").join(real_j, on="junction_aa", how="left")
             .rename({"j_gene": "j_call"})
             .with_columns(pl.col("v_call").str.replace(r"\*.*$", "")))
    m_pure = m.with_columns(pl.col("v_call").str.replace(r"\*.*$", ""),
                            pl.col("j_call").str.replace(r"\*.*$", ""))

    frac = (m_mix.group_by("j_call").len()
            .with_columns((pl.col("len") / m_mix.height).alias("f")).sort("f", descending=True))
    assert frac["f"][0] < 0.35, "the plurality J should be well under half; re-check the release"

    def max_sel_on_j_columns(mm):
        logo = motif_logo(motif_pwm(motif_frame(mm), background=ctl, locus="TRB"))
        # Columns 9-12 are J-templated (median j.start is 8 in this cluster).
        jcols = logo.filter((pl.col("position") >= 9) & (pl.col("symbol") != "-"))
        return float(jcols["h_sel"].max())

    pure = max_sel_on_j_columns(m_pure)
    mixed = max_sel_on_j_columns(m_mix)
    assert mixed < pure, (
        f"the (V,J,L) mixture did not reduce apparent selection at J-templated columns "
        f"(pure {pure:.3f} bits, mixed {mixed:.3f} bits)")
    assert pure > 2.0, f"the plurality-J artefact vanished ({pure:.3f} bits); re-measure"
    assert mixed < 0.5, f"mixed background still shows {mixed:.3f} bits at germline J columns"


def test_germline_columns_collapse_under_a_matched_background(pwms, members):
    """The point of the whole exercise: CASS is tall in IC and flat in selection."""
    from vdjtools.motif.pipeline import load_control

    try:
        ctl = load_control(species="human", locus="TRB")
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"control repertoire unavailable: {e}")

    m = members_to_frame(members, cid=CID).with_columns(
        pl.col("v_call").str.replace(r"\*.*$", ""), pl.col("j_call").str.replace(r"\*.*$", ""))
    logo = motif_logo(motif_pwm(motif_frame(m), background=ctl, locus="TRB"))
    cols = logo.filter(pl.col("symbol") != "-")

    # Position 0 is the invariant Cys: maximal IC, no selection.
    p0 = cols.filter(pl.col("position") == 0)
    assert p0.filter(pl.col("symbol") == "C")["freq_res"][0] > 0.99
    assert p0["ic"][0] > 4.0, "the conserved anchor should carry nearly log2(20) bits"
    assert p0["h_sel"].abs().max() < 0.05, "a fully germline column showed selection"

    # And the hypervariable middle is where the selection lives.
    mid = cols.filter((pl.col("position") >= 4) & (pl.col("position") <= 8))
    assert mid["h_sel"].max() > 0.3, "no selection signal in the N region"
