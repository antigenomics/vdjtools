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
    COLORS, SOURCE_COLORS, _sel_limit, graph_layout, motif_distance, plot_graph, plot_logo,
    plot_motif_gallery, plot_motif_panel, plot_motif_tree,
)
from vdjtools.motif.cluster import communities  # noqa: E402
from vdjtools.motif.graph import edges  # noqa: E402
from vdjtools.motif.pwm import AA, LOG2_20, motif_frame, motif_logo, motif_pwm, motif_scores  # noqa: E402


@pytest.fixture(scope="module")
def rep():
    rng = np.random.default_rng(0)
    seqs = ["C" + "".join(rng.choice(list(AA), 11)) + "F" for _ in range(4000)]
    return pl.DataFrame({"junction_aa": seqs, "v_call": ["TRBV19"] * 4000,
                         "j_call": ["TRBJ2-7"] * 4000})


def _logo(rep, letters="LIVMFYWKRD", reps=4, meta=0):
    seqs = ["CASS" + p + "GQAYEQYF" for p in letters] * reps
    members = pl.DataFrame({"motif_id": [meta] * len(seqs), "junction_aa": seqs,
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
        "motif_id": [0] * 4, "position": [0, 0, 0, 0], "symbol": ["A", "C", "D", "-"],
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
    members = pl.DataFrame({"motif_id": [0], "junction_aa": ["CASSLGQAYEQYF"],
                            "v_call": ["TRBV19"], "j_call": ["TRBJ2-7"]})
    logo = motif_logo(motif_pwm(motif_frame(members), background=rep))
    assert logo["ic"].null_count() == logo.height
    fig = plot_motif_panel(logo)
    assert fig.get_axes()[0].get_ylim() == (0.0, LOG2_20)
    plt.close(fig)


# --------------------------------------------------------- the graph and the tree of motifs

@pytest.fixture(scope="module")
def families():
    """Three single-substitution stars, two of them differing only in junction length."""
    seqs, vs, js = [], [], []
    for core, v, j in (("CASSVGLYSTDTQYF", "TRBV9", "TRBJ2-3"),
                       ("CASSVGLYSTDTQF", "TRBV9", "TRBJ2-3"),
                       ("CASSIRSSYEQYF", "TRBV19", "TRBJ2-7")):
        for p in range(4, 9):
            for a in "AGLVFY":
                seqs.append(core[:p] + a + core[p + 1:]); vs.append(v); js.append(j)
    nodes = pl.DataFrame({"junction_aa": seqs, "v_call": vs, "j_call": js}).unique()
    e = edges(nodes, scope="1,1,1,1")
    labels = communities(e, nodes.height, method="components")
    return nodes, e, labels


def test_the_layout_packs_components_instead_of_scattering_them(families):
    """One global relaxation blows disconnected components apart; each must be laid out alone."""
    nodes, e, labels = families
    pos = graph_layout(e, nodes.height, seed=0)
    assert pos.shape == (nodes.height, 2)
    spread = [np.ptp(pos[labels == c], axis=0).max() for c in np.unique(labels)]
    extent = np.ptp(pos, axis=0).max()
    assert max(spread) < extent, "a component fills the whole canvas; packing did not happen"
    assert np.allclose(pos, graph_layout(e, nodes.height, seed=0)), "layout must be deterministic"


def test_the_layout_refuses_a_graph_too_large_to_read(families):
    nodes, e, _ = families
    with pytest.raises(ValueError, match="max_nodes"):
        graph_layout(e, nodes.height, max_nodes=3)


def test_every_community_above_the_threshold_gets_an_outline(families):
    nodes, e, labels = families
    fig, pos = plot_graph(e, labels, min_outline=3)
    big = sum(1 for c in np.unique(labels) if c >= 0 and (labels == c).sum() >= 3)
    blobs = [p for p in fig.axes[0].patches if p.get_path().vertices.shape[0] > 10]
    assert len(blobs) == big, f"{len(blobs)} outlines for {big} communities"
    plt.close(fig)


def test_the_same_positions_can_be_reused_for_a_second_colouring(families):
    nodes, e, labels = families
    fig, pos = plot_graph(e, labels)
    fig2, pos2 = plot_graph(e, labels, pos=pos)
    assert pos2 is pos
    plt.close("all")


def test_motif_distance_charges_for_a_length_difference_and_a_v_switch(rep):
    """For many epitopes the junction length *is* the motif; the tree must not hide that."""
    sc = pl.DataFrame({"motif_id": [0, 1, 2],
                       "consensus": ["CASSVGLYSTDTQYF", "CASSVGLYSTDTQF", "CASSVGLYSTDTQYF"],
                       "width": [15, 14, 15], "d_js_mean": [0.5, 0.4, 0.3]})
    summ = pl.DataFrame({"motif_id": [0, 1, 2], "v_call": ["TRBV9", "TRBV9", "TRBV19"],
                         "j_call": ["TRBJ2-3"] * 3})
    d = motif_distance(sc, summ)
    assert d[0, 1] == 1.0, "one deletion between the two lengths"
    assert d[0, 2] == 2.0, "identical consensus, different V -- the v_penalty and nothing else"
    assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0)


def test_the_tree_puts_every_logo_on_its_leaf_and_on_one_axis(families, rep):
    nodes, e, labels = families
    mem = nodes.with_columns(pl.Series("motif_id", labels.astype("int64")))
    big = mem.group_by("motif_id").agg(pl.len()).filter(pl.col("len") >= 4)["motif_id"]
    mem = mem.filter(pl.col("motif_id").is_in(big.implode()))
    bg = pl.DataFrame({"junction_aa": rep["junction_aa"], "v_call": ["TRBV9"] * rep.height,
                       "j_call": ["TRBJ2-3"] * rep.height})
    logo = motif_logo(motif_pwm(motif_frame(mem), background=bg))
    sc = motif_scores(logo)
    summ = mem.group_by("motif_id").agg(pl.col("v_call").first(), pl.col("j_call").first())
    fig, order = plot_motif_tree(logo, sc, summary=summ, labels="v_len")
    assert sorted(order) == sorted(sc["motif_id"].to_list())
    rows = fig.axes[1:]
    assert len(rows) == len(order)
    assert len({a.get_ylim() for a in rows}) == 1, "the leaves must share one selection axis"
    # Leaves are drawn top-to-bottom in `order`, so their y positions must decrease.
    ys = [a.get_position().y0 for a in rows]
    assert ys == sorted(ys, reverse=True), "a logo is not on the line of its own leaf"
    plt.close(fig)


def test_the_tree_needs_something_to_compare(rep):
    logo = _logo(rep)
    with pytest.raises(ValueError, match="at least two"):
        plot_motif_tree(logo, motif_scores(logo))


def test_leaf_labels_read_the_comma_joined_lengths_summarize_emits(rep, families):
    """`summarize()` joins `lengths` into a string so the frame writes to TSV; min/max of the
    string form spells "L,-3", which is what a leaf label looked like before this."""
    from vdjtools.motif.plot import _leaf_label
    sc = pl.DataFrame({"motif_id": [0], "consensus": ["CASSLGQAYEQYF"], "width": [13]})
    assert _leaf_label(0, {"v_call": "TRBV19", "lengths": "11,12,13"}, sc, "v_len") \
        == "TRBV19 L11-13"
    assert _leaf_label(0, {"v_call": "TRBV19", "lengths": [13]}, sc, "v_len") == "TRBV19 L13"
    assert _leaf_label(0, {"v_call": "TRBV19", "lengths": "13"}, sc, "v_len") == "TRBV19 L13"
    assert _leaf_label(0, {"v_call": "TRBV19"}, sc, "v_len") == "TRBV19 L13"


def test_the_panel_header_does_not_split_a_length_string_into_digits(rep):
    lg = _logo(rep)
    fig = plot_motif_panel(lg, meta={"v_call": "TRBV19", "lengths": "13"})
    texts = [t.get_text() for t in fig.texts]
    assert any("len 13" in t for t in texts), texts
    assert not any("len 1,3" in t for t in texts), texts
    plt.close(fig)
