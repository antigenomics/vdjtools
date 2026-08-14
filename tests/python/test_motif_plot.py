"""Logo rendering: axes are fixed and shared, depletion is drawn, matplotlib stays lazy."""
from __future__ import annotations

import sys

import numpy as np
import polars as pl
import pytest

pytest.importorskip("seqtree")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from vdjtools.motif.plot import (  # noqa: E402
    COLORS, SOURCE_COLORS, _sel_limit, plot_logo, plot_motif_gallery, plot_motif_panel,
)
from vdjtools.motif.pwm import AA, LOG2_20, motif_frame, motif_logo, motif_pwm, motif_scores  # noqa: E402


@pytest.fixture(scope="module")
def rep():
    rng = np.random.default_rng(0)
    seqs = ["C" + "".join(rng.choice(list(AA), 11)) + "F" for _ in range(4000)]
    return pl.DataFrame({"junction_aa": seqs, "v_call": ["TRBV19"] * 4000,
                         "j_call": ["TRBJ2-7"] * 4000})


def _logo(rep, letters="LIVMFYWKRD", reps=4, meta=0):
    seqs = ["CASS" + p + "GQAYEQYF" for p in letters] * reps
    members = pl.DataFrame({"meta_id": [meta] * len(seqs), "junction_aa": seqs,
                            "v_call": ["TRBV19"] * len(seqs),
                            "j_call": ["TRBJ2-7"] * len(seqs)})
    return motif_logo(motif_pwm(motif_frame(members), background=rep))


def test_importing_the_package_does_not_import_matplotlib():
    """`import vdjtools.motif` must stay free; test_smoke.py pins the same contract package-wide."""
    code = ("import sys; import vdjtools.motif; "
            "assert 'matplotlib' not in sys.modules, sorted(m for m in sys.modules "
            "if m.startswith('matplotlib'))[:3]")
    import subprocess
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_the_information_axis_is_fixed_at_log2_20(rep):
    fig = plot_motif_panel(_logo(rep))
    ic_ax = fig.get_axes()[0]
    assert ic_ax.get_ylim() == (0.0, LOG2_20)
    plt.close(fig)


def test_the_selection_axis_is_symmetric_and_depletion_is_drawn_below_zero(rep):
    fig = plot_motif_panel(_logo(rep))
    sel = fig.get_axes()[-1]
    lo, hi = sel.get_ylim()
    assert abs(lo + hi) < 1e-9, "an asymmetric selection axis misrepresents depletion"
    below = [p for p in sel.patches if p.get_path().get_extents().y0 < -1e-9]
    assert below, "no glyph drawn below the axis; depleted residues are invisible"
    plt.close(fig)


def test_letters_are_stacked_with_the_consensus_outermost(rep):
    """WebLogo convention: the top edge of a column spells the consensus."""
    logo = _logo(rep)
    fig, ax = plt.subplots()
    plot_logo(logo.filter(pl.col("position") == 4), ax, height_col="h_ic")
    tops = sorted(((p.get_path().get_extents().y1, p) for p in ax.patches),
                  key=lambda t: t[0])
    heights = [p.get_path().get_extents().height for _, p in tops]
    assert heights[-1] == max(heights), "the tallest glyph is not the outermost"
    plt.close(fig)


def test_the_gallery_shares_one_selection_limit_across_every_card(rep):
    """Autoscaled panels make a 0.1-bit motif look like a 3-bit one."""
    a = _logo(rep, letters="LIVMFYWKRD", meta=0)
    b = _logo(rep, letters="AA", reps=20, meta=1)          # nearly invariant, weak selection
    logo = pl.concat([a, b])
    scores = motif_scores(logo)
    fig, ids = plot_motif_gallery(logo, scores, ncols=2, nrows=1)
    assert set(ids) == {0, 1}
    sel_axes = [ax for ax in fig.get_axes() if ax.get_ylim()[0] < -1e-9]
    assert len(sel_axes) == 2
    assert sel_axes[0].get_ylim() == sel_axes[1].get_ylim(), "cards do not share a y axis"
    plt.close(fig)


def test_the_shared_limit_does_not_cancel_a_two_sided_column():
    """Up- and down-stacks are summed separately; the signed sum would cancel +2/-2 to zero."""
    logo = pl.DataFrame({
        "meta_id": [0] * 4, "position": [0, 0, 0, 0], "symbol": ["A", "C", "D", "-"],
        "h_sel": [2.0, -2.0, 0.0, 0.0], "frame_width": [1] * 4,
    })
    assert _sel_limit(logo) >= 2.0


def test_sort_keys_are_validated(rep):
    logo = _logo(rep)
    with pytest.raises(ValueError, match="sort_by must be"):
        plot_motif_gallery(logo, motif_scores(logo), sort_by="e")


def test_the_palette_is_colour_blind_safe_and_complete():
    """Okabe-Ito, five residue classes, every amino acid assigned exactly once."""
    assert set(AA) <= set(COLORS)
    okabe_ito = {"#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
                 "#0072B2", "#D55E00", "#CC79A7"}
    assert {COLORS[a] for a in AA} <= okabe_ito, "a residue colour left the Okabe-Ito palette"
    assert len({COLORS[a] for a in AA}) == 5, "expected exactly five residue classes"
    assert SOURCE_COLORS["ND"] == "#D55E00", "the non-templated class must be the emphasised one"


def test_a_null_information_column_does_not_crash_the_renderer(rep):
    """`ic` is null below the n_eff gate; the panel must draw an empty IC axis, not raise."""
    members = pl.DataFrame({"meta_id": [0], "junction_aa": ["CASSLGQAYEQYF"],
                            "v_call": ["TRBV19"], "j_call": ["TRBJ2-7"]})
    logo = motif_logo(motif_pwm(motif_frame(members), background=rep))
    assert logo["ic"].null_count() == logo.height
    fig = plot_motif_panel(logo)
    assert fig.get_axes()[0].get_ylim() == (0.0, LOG2_20)
    plt.close(fig)
