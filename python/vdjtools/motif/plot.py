"""Sequence logos and the metaclonotype gallery.

Two panels per metaclonotype, stacked on one x-axis:

* the **information-content logo** on a fixed ``(0, log2 20)`` axis, which is what a repertoire
  looks like before you correct for anything -- germline towers included;
* the **selection logo** below it, signed, with depleted residues drawn inverted below the axis.

Between them run two one-row lanes: the **germline source** of each column (V-templated / N or D /
J-templated), and the column's **Jensen-Shannon divergence** from the background on an absolute
0-1 scale. The lanes are what make a flat selection column readable -- without them "nothing here"
and "germline, correctly cancelled" look identical.

Drawing depleted residues *below* the axis is the whole reason this is not tcr-dist's rendering,
which scales a column by ``min(relent)/max`` and therefore can only ever squash a column toward
zero: depletion and absence are indistinguishable there.

**Shared axes are not cosmetic.** A gallery whose panels each autoscale is unreadable -- a 0.1-bit
motif and a 3-bit motif look identical. :func:`plot_motif_gallery` computes one symmetric selection
limit across every metaclonotype it is given and passes it to every card.

matplotlib is imported lazily, so ``import vdjtools.motif`` stays free.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from .pwm import AA, GAP, LOG2_20

_MPL_HINT = (
    "matplotlib is required for vdjtools.motif.plot; install the extra with "
    "`pip install 'vdjtools[examples]'` (or `pip install matplotlib`). Every statistic is "
    "available without it -- motif_logo/motif_columns/motif_scores return plain DataFrames."
)

#: Residue classes coloured with the Okabe-Ito colour-blind-safe qualitative palette
#: (Okabe & Ito 2008, "Color Universal Design"), which the repo's other figures already use.
#: Five classes, following the Pogorelyy 2019 / vdjdb-web convention for which residue is which.
CLASSES = {
    "nonpolar": ("AVILMGP", "#000000"),      # Okabe-Ito black
    "polar": ("STNQC", "#E69F00"),           # orange
    "aromatic": ("WFYH", "#CC79A7"),         # reddish purple
    "acidic": ("DE", "#0072B2"),             # blue
    "basic": ("KR", "#D55E00"),              # vermillion
}
#: residue -> hex colour.
COLORS = {a: hexcode for _, (residues, hexcode) in CLASSES.items() for a in residues}
COLORS[GAP] = "#BBBBBB"

#: Germline-source lane. Greys from ColorBrewer Greys-9; the non-templated class takes Okabe-Ito
#: vermillion because it is the only class the antigen can actually have selected.
SOURCE_COLORS = {"V": "#d9d9d9", "J": "#969696", "D": "#252525",
                 "ND": "#D55E00", "N": "#D55E00", "VJ": "#f0f0f0", "unknown": "#ffffff"}


def _mpl():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised only without matplotlib
        raise ImportError(_MPL_HINT) from exc
    return plt


def _draw_letter(ax, letter, x, y_bottom, width, height, color, alpha=1.0):
    """One glyph, scaled to a box. Negative ``height`` is drawn inverted below ``y_bottom``."""
    if abs(height) < 1e-12:
        return
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    tp = TextPath((0, 0), letter, size=1)
    bb = tp.get_extents()
    cw, ch = bb.x1 - bb.x0, bb.y1 - bb.y0
    if cw <= 0 or ch <= 0:
        return
    sx, sy = width / cw, abs(height) / ch
    if height < 0:
        t = Affine2D().translate(-bb.x0, -bb.y0).scale(sx, -sy).translate(x, y_bottom)
    else:
        t = Affine2D().translate(-bb.x0, -bb.y0).scale(sx, sy).translate(x, y_bottom)
    ax.add_patch(PathPatch(t.transform_path(tp), facecolor=color, linewidth=0, alpha=alpha))


def plot_logo(logo: pl.DataFrame, ax, *, height_col: str = "h_ic",
              ylim: "tuple[float, float] | None" = None, colors: "dict | None" = None,
              dim_unsupported: bool = True, letter_width: float = 0.86) -> None:
    """Draw one metaclonotype's logo onto an existing axes.

    Letters are stacked tallest-first from the outside in, so the **top edge of each column spells
    the consensus** (the WebLogo convention). NOTE: ``vdjdb-web`` stacks the other way, tallest at
    the axis; we round-trip its data but not its rendering, and the difference is deliberate.

    Args:
        logo: Rows for **one** ``meta_id``, from :func:`vdjtools.motif.pwm.motif_logo`.
        ax: A matplotlib axes.
        height_col: ``"h_ic"`` (information content, always >= 0) or ``"h_sel"`` (selection,
            signed — negative heights are drawn inverted below the axis).
        ylim: Force the y limits. Pass the same value to every panel of a comparison; autoscaled
            panels cannot be compared.
        colors: residue -> colour, defaulting to :data:`COLORS`.
        dim_unsupported: Draw letters whose ``supported`` is false at 35% alpha. Emphasis only —
            see the warning in :mod:`vdjtools.motif.pwm` about why this is not an inferential claim.
        letter_width: Glyph width as a fraction of the column pitch.
    """
    colors = colors or COLORS
    d = logo.filter(pl.col("symbol") != GAP)
    if d.is_empty():
        return
    has_support = "supported" in d.columns

    for pos, sub in d.group_by("position", maintain_order=True):
        pos = pos[0] if isinstance(pos, tuple) else pos
        h = sub[height_col].to_numpy().astype(float)
        h = np.nan_to_num(h, nan=0.0)
        syms = sub["symbol"].to_list()
        sup = sub["supported"].to_list() if has_support else [True] * len(syms)
        for sign in (1, -1):
            idx = [i for i in range(len(h)) if np.sign(h[i]) == sign and h[i] != 0]
            # Tallest last so it lands furthest from the axis: the outer edge spells the consensus.
            idx.sort(key=lambda i: abs(h[i]))
            y = 0.0
            for i in idx:
                a = 1.0 if (sup[i] or not dim_unsupported) else 0.35
                _draw_letter(ax, syms[i], pos + (1 - letter_width) / 2, y,
                             letter_width, h[i], colors.get(syms[i], "#777777"), alpha=a)
                y += abs(h[i]) * sign

    width = int(logo["frame_width"][0])
    ax.set_xlim(-0.1, width + 0.1)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.autoscale_view()
    ax.axhline(0, color="#444444", lw=0.6, zorder=0)
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)


def _lane(ax, width, values, colors, *, labels=None):
    """One row of coloured cells under the logo (germline source, or a JSD heat strip)."""
    for j, v in enumerate(values):
        ax.add_patch(__import__("matplotlib").patches.Rectangle(
            (j, 0), 1, 1, facecolor=colors[j] if isinstance(colors, list) else colors(v),
            edgecolor="white", lw=0.4))
    ax.set_xlim(-0.1, width + 0.1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if labels:
        ax.set_ylabel(labels, rotation=0, ha="right", va="center", fontsize=7, labelpad=6)


def _sel_limit(logo: pl.DataFrame) -> float:
    """One symmetric selection limit for a whole gallery.

    The up- and down-stacks are summed **separately** before taking the max. Using the signed column
    sum would cancel a +2.0/-2.0 column to zero and then clip it in every panel.
    """
    if logo.is_empty():
        return 1.0
    d = logo.filter(pl.col("symbol") != GAP)
    up = (d.filter(pl.col("h_sel") > 0).group_by(["meta_id", "position"])
          .agg(pl.col("h_sel").sum())["h_sel"].max() or 0.0)
    dn = (d.filter(pl.col("h_sel") < 0).group_by(["meta_id", "position"])
          .agg(pl.col("h_sel").sum())["h_sel"].min() or 0.0)
    return max(float(up), abs(float(dn)), 0.1) * 1.05


def plot_motif_panel(logo: pl.DataFrame, *, meta: "dict | None" = None,
                     source: "pl.DataFrame | None" = None, ylim_sel: "float | None" = None,
                     figsize: "tuple[float, float] | None" = None, title: "str | None" = None):
    """The full single-metaclonotype figure.

    Layout, top to bottom: a two-line header, the IC logo on a fixed ``(0, log2 20)`` axis, the
    germline-source lane, the JSD lane, and the signed selection logo, sharing one x-axis ticked
    with position index and consensus letter.

    Args:
        logo: Rows for one ``meta_id`` from :func:`vdjtools.motif.pwm.motif_logo`.
        meta: Optional header fields — any of ``size``, ``freq_sum``, ``v_call``, ``j_call``,
            ``min_q_value``, ``max_neighbors``, ``lengths``, ``epitope``, ``mhc_a``.
        source: Optional :func:`vdjtools.motif.pwm.germline_source` output for the same ``meta_id``.
        ylim_sel: Symmetric selection limit. Pass the gallery-wide value when comparing.
        figsize: Defaults to ``(2.1 + 0.45*width, 4.6)`` inches.
        title: Overrides the generated header line.

    Returns:
        The matplotlib ``Figure``.
    """
    plt = _mpl()
    from .pwm import motif_columns

    cols = motif_columns(logo).sort("position")
    width = int(logo["frame_width"][0])
    if figsize is None:
        figsize = (2.1 + 0.45 * width, 4.6)
    if ylim_sel is None:
        ylim_sel = _sel_limit(logo)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 0.10, 0.10, 1.0], hspace=0.06,
                          top=0.86, bottom=0.10, left=0.13, right=0.98)
    ax_ic, ax_src, ax_jsd, ax_sel = (fig.add_subplot(gs[i]) for i in range(4))

    plot_logo(logo, ax_ic, height_col="h_ic", ylim=(0, LOG2_20))
    ax_ic.set_ylabel("information\n(bits)", fontsize=8)
    ax_ic.set_yticks([0, 2, 4])

    if source is not None and not source.is_empty():
        s = source.sort("position")
        _lane(ax_src, width, s["source"].to_list(),
              [SOURCE_COLORS.get(v, "#ffffff") for v in s["source"].to_list()], labels="germline")
    else:
        ax_src.set_visible(False)

    cmap = plt.get_cmap("YlGnBu")
    jsd = cols["jsd"].to_numpy()
    _lane(ax_jsd, width, jsd, [cmap(min(max(v, 0.0), 1.0)) for v in jsd], labels="JSD")

    plot_logo(logo, ax_sel, height_col="h_sel", ylim=(-ylim_sel, ylim_sel))
    ax_sel.set_ylabel("selection\n(bits)", fontsize=8)
    ax_sel.set_xticks(np.arange(width) + 0.5)
    ax_sel.set_xticklabels(cols["consensus"].to_list(), fontsize=8, family="monospace")
    ax_sel.spines["bottom"].set_visible(True)

    if title is None:
        m = meta or {}
        bits = []
        if m.get("v_call"):
            bits.append(str(m["v_call"]))
        if m.get("j_call"):
            bits.append(str(m["j_call"]))
        head = " / ".join(bits) or "metaclonotype"
        sub = []
        if m.get("size") is not None:
            sub.append(f"n = {int(m['size']):,}")
        if m.get("freq_sum") is not None:
            sub.append(f"{100 * float(m['freq_sum']):.3g}% of repertoire")
        if m.get("min_q_value") is not None:
            sub.append(f"TCRnet q = {float(m['min_q_value']):.1e}")
        if m.get("lengths") is not None:
            sub.append("len " + ",".join(str(x) for x in m["lengths"]))
        if m.get("epitope"):
            sub.append(f"{m['epitope']}" + (f" ({m['mhc_a']})" if m.get("mhc_a") else ""))
        title = head
        fig.text(0.5, 0.905, "  ·  ".join(sub), ha="center", fontsize=8, color="#555555")
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.975)
    return fig


def plot_motif_gallery(logo: pl.DataFrame, scores: pl.DataFrame, *,
                       sources: "pl.DataFrame | None" = None, summary: "pl.DataFrame | None" = None,
                       sort_by: str = "d_js_mean", ncols: int = 4, nrows: int = 3,
                       page: int = 0, ylim_sel: "float | None" = None,
                       figsize: "tuple[float, float] | None" = None):
    """A page of metaclonotype cards, sorted so the strongest motifs come first.

    A card is the two logos at half height plus the germline lane, sharing **one** selection limit
    across the whole page (and across pages, if you pass ``ylim_sel`` yourself). That shared limit
    is the point: it is what lets you scan a page and see which motif is actually strong.

    Args:
        logo: :func:`vdjtools.motif.pwm.motif_logo` output for many ``meta_id``.
        scores: :func:`vdjtools.motif.pwm.motif_scores` output.
        sources: Optional :func:`vdjtools.motif.pwm.germline_source` output for all of them.
        summary: Optional per-metaclonotype summary from
            :func:`vdjtools.motif.pipeline.summarize`, for the card subtitles.
        sort_by: ``"d_js_mean"`` (default; bounded and comparable across widths), ``"d_js"``
            (the unnormalised sum, which favours wide motifs) or ``"n_eff"`` (size).
        ncols, nrows: Grid shape. 4 x 3 fits a 16 x 11 inch page.
        page: 0-based page index into the sorted list.
        ylim_sel: Selection limit; ``None`` computes it over **all** of ``logo``, not just this page.
        figsize: Defaults to ``(4 * ncols, 3.7 * nrows)``.

    Returns:
        ``(figure, meta_ids)`` — the ids drawn on this page, in order.
    """
    plt = _mpl()
    from .pwm import motif_columns

    if sort_by not in ("d_js_mean", "d_js", "n_eff"):
        raise ValueError("sort_by must be 'd_js_mean', 'd_js' or 'n_eff'")
    order = scores.sort(sort_by, descending=True)["meta_id"].to_list()
    per = ncols * nrows
    ids = order[page * per:(page + 1) * per]
    if ylim_sel is None:
        ylim_sel = _sel_limit(logo)
    if figsize is None:
        figsize = (4.0 * ncols, 3.7 * nrows)

    fig = plt.figure(figsize=figsize)
    outer = fig.add_gridspec(nrows, ncols, hspace=0.45, wspace=0.22,
                             top=0.94, bottom=0.04, left=0.05, right=0.98)
    smap = {r["meta_id"]: r for r in summary.iter_rows(named=True)} if summary is not None else {}
    for k, mid in enumerate(ids):
        sub = logo.filter(pl.col("meta_id") == mid)
        cols = motif_columns(sub).sort("position")
        width = int(sub["frame_width"][0])
        inner = outer[k // ncols, k % ncols].subgridspec(3, 1, height_ratios=[1, 0.12, 1],
                                                         hspace=0.05)
        a_ic, a_src, a_sel = (fig.add_subplot(inner[i]) for i in range(3))
        plot_logo(sub, a_ic, height_col="h_ic", ylim=(0, LOG2_20))
        a_ic.set_yticks([0, 4]); a_ic.tick_params(labelsize=6)
        if sources is not None:
            s = sources.filter(pl.col("meta_id") == mid).sort("position")
            if not s.is_empty():
                _lane(a_src, width, s["source"].to_list(),
                      [SOURCE_COLORS.get(v, "#fff") for v in s["source"].to_list()])
            else:
                a_src.set_visible(False)
        else:
            a_src.set_visible(False)
        plot_logo(sub, a_sel, height_col="h_sel", ylim=(-ylim_sel, ylim_sel))
        a_sel.set_yticks([-round(ylim_sel, 1), 0, round(ylim_sel, 1)])
        a_sel.tick_params(labelsize=6)
        a_sel.set_xticks(np.arange(width) + 0.5)
        a_sel.set_xticklabels(cols["consensus"].to_list(), fontsize=6, family="monospace")
        a_sel.spines["bottom"].set_visible(True)

        sc = scores.filter(pl.col("meta_id") == mid).row(0, named=True)
        m = smap.get(mid, {})
        head = " / ".join(str(m[c]) for c in ("v_call", "j_call") if m.get(c)) or f"#{mid}"
        a_ic.set_title(f"{head}   n={int(m.get('size', sc['n_eff'])):,}   "
                       f"JSD={sc['d_js_mean']:.3f}", fontsize=8, loc="left", pad=3)

    fig.suptitle(f"metaclonotype logos — page {page + 1}, sorted by {sort_by} "
                 f"(shared selection axis +/-{ylim_sel:.2f} bits)", fontsize=11, y=0.985)
    return fig, ids


def _demo() -> None:
    """Render a synthetic motif headlessly and check the glyphs actually landed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .pwm import motif_frame, motif_logo, motif_pwm, motif_scores

    rng = np.random.default_rng(0)
    aa = list(AA)
    rep = pl.DataFrame({"junction_aa": ["C" + "".join(rng.choice(aa, 11)) + "F"
                                        for _ in range(4000)],
                        "v_call": ["TRBV19"] * 4000, "j_call": ["TRBJ2-7"] * 4000})
    seqs = ["CASS" + p + "GQAYEQYF" for p in "LIVMFYWKRD"] * 4
    members = pl.DataFrame({"meta_id": [0] * len(seqs), "junction_aa": seqs,
                            "v_call": ["TRBV19"] * len(seqs), "j_call": ["TRBJ2-7"] * len(seqs)})
    logo = motif_logo(motif_pwm(motif_frame(members), background=rep))
    fig = plot_motif_panel(logo, meta={"v_call": "TRBV19", "j_call": "TRBJ2-7", "size": 40})
    axes = fig.get_axes()
    assert axes[0].get_ylim() == (0, LOG2_20), "the IC axis must be fixed at log2(20)"
    assert len(axes[0].patches) > 10, "no glyphs drawn"
    lo, hi = axes[-1].get_ylim()
    assert abs(lo + hi) < 1e-9, "the selection axis must be symmetric"
    assert any(p.get_path().get_extents().y0 < -1e-9 for p in axes[-1].patches), \
        "no depleted residue drawn below the axis"

    fig2, ids = plot_motif_gallery(logo, motif_scores(logo), ncols=2, nrows=1)
    assert ids == [0]
    plt.close("all")
    print(f"plot: panel with {len(axes[0].patches)} IC glyphs, symmetric selection axis")


if __name__ == "__main__":
    _demo()
