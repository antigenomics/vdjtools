"""PWM statistics: the identities, the bounds, and the small-sample behaviour."""
from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

pytest.importorskip("seqtree")

from vdjtools.io.schema import COUNT, JUNCTION_AA, J_CALL, V_CALL  # noqa: E402
from vdjtools.motif.pwm import (  # noqa: E402
    AA, GAP, LOG2_20, germline_source, motif_columns, motif_frame, motif_logo, motif_pwm,
    motif_scores,
)

RNG = np.random.default_rng(0)


def _rep(n=4000, lengths=(13,), v="TRBV19", j="TRBJ2-7", seed=0):
    rng = np.random.default_rng(seed)
    seqs = ["C" + "".join(rng.choice(list(AA), L - 2)) + "F"
            for L in lengths for _ in range(n // len(lengths))]
    return pl.DataFrame({JUNCTION_AA: seqs, V_CALL: [v] * len(seqs), J_CALL: [j] * len(seqs)})


def _members(seqs, meta=0, v="TRBV19", j="TRBJ2-7"):
    n = len(seqs)
    return pl.DataFrame({"motif_id": [meta] * n, JUNCTION_AA: seqs,
                         V_CALL: [v] * n, J_CALL: [j] * n, COUNT: [1] * n})


# --------------------------------------------------------------------------- identities


def test_the_gap_column_background_equals_the_foreground_exactly():
    """q[j,gap] == f[j,gap] identically, so a gap column can never look enriched.

    Gap-ness depends only on length, and the (V,J,L) strata partition the members, so mixing the
    background with the members' OWN stratum weights makes the two gap masses equal by
    construction. Mixing with anything else -- the control's length spectrum, a plurality V/J --
    breaks it, and the gap column then reports selection that is purely an artefact of the frame.
    """
    mixed = ["CASSLGQAYEQYF", "CASSLGQAYEQYF", "CASSLGQYEQYF", "CASSLGQYEQYF",
             "CASSLGAYEQYF", "CASSLGQAAYEQYF", "CASSLGQAAYEQYF"]
    pwm = motif_pwm(motif_frame(_members(mixed)),
                    background=_rep(4500, lengths=(12, 13, 14), seed=1))
    g = pwm.filter(pl.col("symbol") == GAP)
    assert g.height > 0
    err = float((g["freq"] - g["bg_freq"]).abs().max())
    assert err < 1e-12, f"gap identity broken by {err:.3e}"
    assert float(motif_logo(pwm).filter(pl.col("symbol") == GAP)["h_sel"].abs().max()) == 0.0


def test_an_identical_background_gives_exactly_zero_selection():
    """No floor, no clipping: when q == f the enrichment is zero to machine precision."""
    seqs = _rep(60, seed=2)[JUNCTION_AA].to_list()
    logo = motif_logo(motif_pwm(motif_frame(_members(seqs)),
                                background=_rep(60, seed=2), kappa=0.0))
    assert float(logo["h_sel"].abs().max()) < 1e-9


def test_column_height_applies_occupancy_exactly_once():
    """sum_a h_ic[j,a] == (1 - gap_frac[j]) * ic[j].

    Getting this wrong is easy and silent: applying the occupancy factor inside `ic` *and* again in
    the height draws a half-gapped column at a quarter of its true height.
    """
    mixed = ["CASSLGQAYEQYF"] * 20 + ["CASSLGQYEQYF"] * 20
    logo = motif_logo(motif_pwm(motif_frame(_members(mixed)),
                                background=_rep(4000, lengths=(12, 13), seed=3)))
    tot = logo.group_by("position").agg(pl.col("h_ic").sum().alias("s"), pl.col("ic").first(),
                                        pl.col("gap_frac").first())
    for r in tot.iter_rows(named=True):
        if r["ic"] is None or math.isnan(r["ic"]):
            continue
        assert abs(r["s"] - (1 - r["gap_frac"]) * r["ic"]) < 1e-9, r


def test_frequencies_sum_to_one_per_column():
    pwm = motif_pwm(motif_frame(_members(_rep(30, seed=4)[JUNCTION_AA].to_list())),
                    background=_rep(2000, seed=5))
    for col in ("freq", "bg_freq"):
        s = pwm.group_by(["motif_id", "position"]).agg(pl.col(col).sum().alias("s"))
        assert np.allclose(s["s"].to_numpy(), 1.0, atol=1e-12), col


# --------------------------------------------------------------------------- bounds


def test_the_background_is_never_zero_so_enrichment_is_bounded():
    """The ladder terminates in an interior composition, which is what bounds h_sel.

    This replaces the reference implementation's `bg_floor = 1e-6`, under which one observed
    residue could draw `log2(1/1e-6) = 19.93` bits -- 4.6x the entire information scale.
    """
    pwm = motif_pwm(motif_frame(_members(["CASSWWWWWWWWF"] * 12)), background=_rep(4000, seed=6))
    qmin = float(pwm["bg_qmin"][0])
    assert qmin > 0
    logo = motif_logo(pwm)
    assert float(logo["h_sel"].abs().max()) <= math.log2(1.0 / qmin) + 1e-9


def test_shrinkage_shrinks_a_single_observation():
    """alpha = 20 cuts a one-sequence-out-of-nine glyph from 0.644 to 0.149 bits.

    Worked against a background frequency of 0.002 -- the case that makes an unshrunk selection
    logo unreadable at the cluster sizes real paratope motifs come in.
    """
    n, f, q = 9.0, 1.0 / 9.0, 0.002
    def h(alpha):
        fh = (n * f + alpha * q) / (n + alpha)
        return fh * math.log2(fh / q)
    assert abs(h(0.0) - 0.6440) < 1e-3
    assert abs(h(20.0) - 0.1493) < 1e-3
    assert h(20.0) < h(5.0) < h(0.0)


def test_kappa_zero_is_the_raw_empirical_cell():
    """The ladder degenerates to the exact (V,J,L) counts when kappa = 0."""
    rep = _rep(3000, seed=7)
    pwm = motif_pwm(motif_frame(_members(rep[JUNCTION_AA].to_list()[:20])),
                    background=rep, kappa=0.0)
    seqs = rep[JUNCTION_AA].to_list()
    arr = np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), 13)
    want = np.array([[(arr[:, p] == ord(a)).sum() for a in AA] for p in range(13)], dtype=float)
    want /= want.sum(axis=1, keepdims=True)
    got = (pwm.filter(pl.col("symbol") != GAP).sort(["position", "symbol"])["bg_freq"]
           .to_numpy().reshape(13, 20))
    assert np.allclose(got, want, atol=1e-12)


# --------------------------------------------------------------------------- small samples


def test_information_content_is_gated_below_the_neff_threshold():
    """One member must not draw a full-height 4.32-bit column."""
    logo = motif_logo(motif_pwm(motif_frame(_members(["CASSLGQAYEQYF"])), background=_rep(2000)))
    ic = logo["ic"].to_numpy()
    assert np.all(np.isnan(ic)), "a one-member cluster reported information content"
    assert np.all(np.isnan(logo["h_ic"].to_numpy()))


def test_a_conserved_column_is_not_penalised_at_small_n():
    """Miller-Madow on the OBSERVED support charges nothing for a one-letter column.

    Classic Schneider with K = 20 would remove (20-1)/(2 ln2 * 5) = 2.741 of 4.322 bits from every
    column at n = 5 -- including a perfectly conserved one -- which erases the panel at exactly the
    size VDJdb releases clusters (csz >= 5).
    """
    assert abs((20 - 1) / (2 * math.log(2) * 5) - 2.7414) < 1e-3        # what we do NOT do
    seqs = ["CASS" + p + "GQAYEQYF" for p in "LIVMFYWKRDEQNSTAGHPC"] * 2   # 40 members, n_eff 40
    logo = motif_logo(motif_pwm(motif_frame(_members(seqs)), background=_rep(4000, seed=8)))
    p0 = logo.filter(pl.col("position") == 0)
    assert p0["k_obs"][0] == 1, "position 0 is invariant Cys"
    assert abs(float(p0["ic"][0]) - LOG2_20) < 1e-9, "a conserved column lost bits to the correction"
    # The varied column is corrected, and by less than Schneider would.
    p4 = logo.filter(pl.col("position") == 4)
    assert p4["k_obs"][0] > 5
    assert float(p4["ic"][0]) < LOG2_20


def test_the_significance_family_is_fixed_a_priori():
    """The BH family is defined by expected count, never by the realised count.

    Conditioning on `k >= 1` would drop the least significant tests, shrink m, and make BH
    anti-conservative -- the opposite of the intent.
    """
    seqs = ["CASS" + p + "GQAYEQYF" for p in "LIVMFYWKRDEQNSTAGHPC"] * 3
    logo = motif_logo(motif_pwm(motif_frame(_members(seqs)), background=_rep(4000, seed=9)))
    tested = logo.filter(pl.col("p_value").is_not_null())
    assert (tested["symbol"] != GAP).all(), "the gap must never be tested"
    assert tested.filter(pl.col("count") == 0).height > 0, \
        "cells with zero observed count but non-trivial expectation must stay in the family"
    q = tested["q_value"].to_numpy()
    assert np.all((q >= 0) & (q <= 1))
    assert np.all(q >= tested["p_value"].to_numpy() - 1e-12)


def test_count_weighting_keeps_the_binomial_integral():
    """`weight="count"` makes n_eff non-integer; k must still be an integer <= N."""
    seqs = ["CASS" + p + "GQAYEQYF" for p in "LIVMFYWK"]
    m = _members(seqs).with_columns(pl.Series(COUNT, [1, 5, 100, 2, 7, 3, 40, 1]))
    logo = motif_logo(motif_pwm(motif_frame(m, weight="count"), background=_rep(4000, seed=10)))
    assert logo.height > 0
    assert logo["n_eff"][0] < 8, "Kish n_eff must fall below the member count under weighting"


# --------------------------------------------------------------------------- scores


def test_jsd_is_bounded_symmetric_and_computed_on_raw_frequencies():
    seqs = ["CASS" + p + "GQAYEQYF" for p in "LIVMFYWKRD"] * 4
    logo = motif_logo(motif_pwm(motif_frame(_members(seqs)), background=_rep(4000, seed=11)))
    jsd = motif_columns(logo)["jsd"].to_numpy()
    assert np.all((jsd >= 0) & (jsd <= 1))
    # Position 0 is identical in foreground and background composition terms only if the background
    # also has C there; it does (our synthetic repertoire starts every sequence with C).
    assert jsd[0] < 1e-6

    scores = motif_scores(logo)
    assert scores.height == 1
    r = scores.row(0, named=True)
    assert 0.0 <= r["d_js_mean"] <= 1.0
    assert r["width"] == 13 and len(r["consensus"]) == 13
    assert r["consensus"].startswith("CASS")


def test_scipy_jensenshannon_is_the_square_root_and_is_not_what_we_use():
    """A standing trap: scipy returns the JS *distance*, not the divergence."""
    from scipy.spatial.distance import jensenshannon

    p = np.array([0.5, 0.3, 0.2]); q = np.array([0.2, 0.3, 0.5])
    def H(x):
        return -np.sum(np.where(x > 0, x * np.log2(np.where(x > 0, x, 1)), 0))
    div = H(0.5 * (p + q)) - 0.5 * (H(p) + H(q))
    assert abs(jensenshannon(p, q, base=2) ** 2 - div) < 1e-12
    assert abs(jensenshannon(p, q, base=2) - div) > 0.05, "the two differ materially"


# --------------------------------------------------------------------------- frame & guards


def test_a_wide_length_spread_is_refused_rather_than_misrepresented():
    seqs = ["C" + "A" * n + "F" for n in range(4, 12)]
    with pytest.raises(ValueError, match="distinct junction lengths"):
        motif_frame(_members(seqs), max_lengths=5)
    ok = motif_frame(_members(seqs), max_lengths=20)
    assert ok["frame_width"].unique().to_list() == [13]


def test_the_frame_left_anchors_before_c_and_right_anchors_after():
    seqs = ["CASSLGQGAYEQYF", "CASSLGQAYEQYF", "CASSGQAYEQYF"]
    fr = motif_frame(_members(seqs), c=4)
    emb = fr["embedded"].to_list()
    assert all(len(e) == 14 for e in emb)
    assert all(e[:4] == s[:4] for e, s in zip(emb, seqs))
    assert all(e.endswith("YEQYF") for e in emb)
    assert emb[1] == "CASS-LGQAYEQYF" and emb[2] == "CASS--GQAYEQYF"


def test_background_has_no_default_and_names_the_alternatives():
    fr = motif_frame(_members(["CASSLGQAYEQYF"] * 5))
    with pytest.raises(TypeError):
        motif_pwm(fr)                                   # background is keyword-only and required
    with pytest.raises(ValueError, match="background must be one of"):
        motif_pwm(fr, background="whatever")
    with pytest.raises(ValueError, match="needs parent="):
        motif_pwm(fr, background="parent")


def test_germline_source_fractions_sum_to_one_on_one_denominator():
    seqs = ["CASSLGQAYEQYF", "CASSLGQYEQYF", "CASSLGQAYEQYF"]
    fr = motif_frame(_members(seqs)).with_columns(
        pl.Series("v_end", [3, 3, None], dtype=pl.Int32),
        pl.Series("j_start", [8, 7, None], dtype=pl.Int32))
    gs = germline_source(fr)
    tot = gs.select("frac_v", "frac_nd", "frac_j", "frac_vj", "frac_unknown").to_numpy().sum(axis=1)
    assert np.allclose(tot, 1.0, atol=1e-12)
    assert gs["frac_unknown"].min() >= 1 / 3 - 1e-12, "the unresolved member must be carried"
    assert gs.filter(pl.col("position") == 0)["source"][0] == "V"
    assert gs.filter(pl.col("position") == 12)["source"][0] == "J"
    assert "ND" in gs["source"].to_list() or gs["frac_nd"].max() > 0


def test_germline_source_requires_boundaries_and_says_where_to_get_them():
    fr = motif_frame(_members(["CASSLGQAYEQYF"] * 3))
    with pytest.raises(ValueError, match="infer_boundaries"):
        germline_source(fr)


def test_empty_input_is_empty_output_not_an_exception():
    empty = pl.DataFrame(schema={"motif_id": pl.Int64, JUNCTION_AA: pl.Utf8})
    fr = motif_frame(empty)
    assert fr.height == 0
    pwm = motif_pwm(fr, background="control")
    assert pwm.height == 0
    assert motif_logo(pwm).height == 0
    assert motif_scores(motif_logo(pwm)).height == 0


# --------------------------------------------------------------------------- the frame sweep


def _anchored(kind, mot="RS", seed=1):
    """Members over lengths 12-16 with `mot` V-anchored, J-anchored, or at a varying offset.

    The alphabet excludes R and S, so the motif cannot arise by chance in the random filler.
    """
    rng = np.random.default_rng(seed)
    alpha = list("ACDEGHIKLMNPQTVY")
    out = []
    for L in (12, 13, 14, 15, 16):
        for _ in range(60):
            if kind == "V":
                out.append("CASSL" + mot + "".join(rng.choice(alpha, L - 11)) + "YEQY")
            elif kind == "J":
                out.append("CASS" + "".join(rng.choice(alpha, L - 10)) + mot + "YEQY")
            else:
                k = int(rng.integers(1, L - 9))
                out.append("CASS" + "".join(rng.choice(alpha, k)) + mot
                           + "".join(rng.choice(alpha, L - 10 - k)) + "YEQY")
    return out


def _modal_column_fraction(seqs, c, mot="RS"):
    import seqtree
    width = max(map(len, seqs))
    cols = [seqtree.embed_in_frame(s, width, c).find(mot) for s in seqs]
    return max(cols.count(v) for v in set(cols)) / len(cols)


def test_the_swept_frame_column_aligns_a_v_anchored_motif_that_a_fixed_one_smears():
    """The headline result: a V-anchored motif needs the block AFTER it, not after residue 3-4.

    "Open the gap after 3-4 residues", "before the last 3-4" and "pad the middle" are each a single
    point of the frame_scan curve. Fixing one in advance is what breaks a V-anchored motif; sweeping
    finds the block position that folds the motif to the left and keeps it in one column.
    """
    from vdjtools.motif.pwm import frame_depth, frame_scan

    seqs = _anchored("V")
    scan = frame_scan(seqs)
    best = int(scan.filter(pl.col("best"))["c"][0])
    assert best >= 7, f"the block must open after the motif at offset 5-6; got c={best}"
    assert _modal_column_fraction(seqs, best) == 1.0, "the swept frame did not align the motif"
    assert _modal_column_fraction(seqs, 4) < 0.3, \
        "the fixed 'after residue 4' rule unexpectedly aligned it; re-check the construction"
    assert frame_depth(scan) > 0.4


def test_a_j_anchored_motif_also_lands_in_one_column():
    from vdjtools.motif.pwm import frame_scan

    seqs = _anchored("J")
    best = int(frame_scan(seqs).filter(pl.col("best"))["c"][0])
    assert _modal_column_fraction(seqs, best) == 1.0


def test_frame_depth_flags_a_paratope_motif_no_single_block_frame_can_align():
    """A motif at a member-varying offset is the case a column frame cannot represent.

    frame_depth separates anchored (0.47 / 0.35) from not (0.23 / 0.22). It cannot separate "a
    motif at a varying offset" from "no motif" -- under a column frame those are the same thing --
    and the docstring says so.
    """
    from vdjtools.motif.pwm import frame_depth, frame_scan

    anchored = frame_depth(frame_scan(_anchored("V")))
    floating = frame_depth(frame_scan(_anchored("float")))
    assert anchored > floating + 0.15, (anchored, floating)
    assert _modal_column_fraction(_anchored("float"),
                                  int(frame_scan(_anchored("float"))
                                      .filter(pl.col("best"))["c"][0])) < 0.5


def test_motif_frame_reports_the_frame_depth():
    from vdjtools.motif.pwm import frame_depth, frame_scan

    seqs = _anchored("V")
    fr = motif_frame(_members(seqs), max_lengths=9)
    assert fr["frame_depth"][0] == pytest.approx(frame_depth(frame_scan(seqs)), abs=1e-9)
    assert fr["frame_c"][0] == int(frame_scan(seqs).filter(pl.col("best"))["c"][0])
    # Equal-length members have no gap block, so depth is 0 by definition, not by failure.
    assert motif_frame(_members(["CASSLGQAYEQYF"] * 5))["frame_depth"][0] == 0.0
