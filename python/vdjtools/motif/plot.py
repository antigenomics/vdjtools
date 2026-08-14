"""Sequence logos and the paratope motif gallery.

Two panels per paratope motif, stacked on one x-axis:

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
limit across every paratope motif it is given and passes it to every card.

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

#: Categorical colours for graph communities: ColorBrewer 12-class qualitative "Paired"
#: (Harrower & Brewer 2003). Cycled; a community's colour carries no meaning beyond identity.
PAIRED = ("#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c",
          "#fdbf6f", "#ff7f00", "#cab2d6", "#6a3d9a", "#bcbd22", "#b15928")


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

    from matplotlib.font_manager import FontProperties

    # Monospace, because a sans-serif "I" is a bare vertical bar: stretched to the column pitch it
    # renders as a solid black rectangle and is unreadable next to a real block.
    tp = TextPath((0, 0), letter, size=1, prop=FontProperties(family="monospace", weight="bold"))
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
              dim_unsupported: bool = True, letter_width: float = 0.86,
              gap_shading: bool = True) -> None:
    """Draw one paratope motif's logo onto an existing axes.

    Letters are stacked tallest-first from the outside in, so the **top edge of each column spells
    the consensus** (the WebLogo convention). NOTE: ``vdjdb-web`` stacks the other way, tallest at
    the axis; we round-trip its data but not its rendering, and the difference is deliberate.

    Args:
        logo: Rows for **one** ``motif_id``, from :func:`vdjtools.motif.pwm.motif_logo`.
        ax: A matplotlib axes.
        height_col: ``"h_ic"`` (information content, always >= 0) or ``"h_sel"`` (selection,
            signed — negative heights are drawn inverted below the axis).
        ylim: Force the y limits. Pass the same value to every panel of a comparison; autoscaled
            panels cannot be compared.
        colors: residue -> colour, defaulting to :data:`COLORS`.
        dim_unsupported: Draw letters whose ``supported`` is false at 35% alpha. Emphasis only —
            see the warning in :mod:`vdjtools.motif.pwm` about why this is not an inferential claim.
        letter_width: Glyph width as a fraction of the column pitch.
        gap_shading: Shade columns that only some members occupy, with opacity set by the gap
            fraction. This is what makes a variable-length motif readable.
    """
    colors = colors or COLORS
    d = logo.filter(pl.col("symbol") != GAP)
    if d.is_empty():
        return
    has_support = "supported" in d.columns

    # Shade the columns only some members occupy. This is the whole answer to "how are different
    # junction lengths handled": they share one frame with a contiguous gap block, and every letter
    # height in a shaded column is already scaled by how many members actually reach it.
    if gap_shading and "gap_frac" in d.columns:
        for pos, gf in (d.group_by("position").agg(pl.col("gap_frac").first())
                        .sort("position").iter_rows()):
            if gf and gf > 1e-9:
                ax.axvspan(pos, pos + 1, facecolor="#000000", alpha=min(0.16, 0.20 * float(gf)),
                           linewidth=0, zorder=0)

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
    up = (d.filter(pl.col("h_sel") > 0).group_by(["motif_id", "position"])
          .agg(pl.col("h_sel").sum())["h_sel"].max() or 0.0)
    dn = (d.filter(pl.col("h_sel") < 0).group_by(["motif_id", "position"])
          .agg(pl.col("h_sel").sum())["h_sel"].min() or 0.0)
    return max(float(up), abs(float(dn)), 0.1) * 1.05


def plot_motif_panel(logo: pl.DataFrame, *, meta: "dict | None" = None,
                     source: "pl.DataFrame | None" = None, ylim_sel: "float | None" = None,
                     figsize: "tuple[float, float] | None" = None, title: "str | None" = None):
    """The full single-paratope motif figure.

    Layout, top to bottom: a two-line header, the IC logo on a fixed ``(0, log2 20)`` axis, the
    germline-source lane, the JSD lane, and the signed selection logo, sharing one x-axis ticked
    with position index and consensus letter.

    Args:
        logo: Rows for one ``motif_id`` from :func:`vdjtools.motif.pwm.motif_logo`.
        meta: Optional header fields — any of ``size``, ``freq_sum``, ``v_call``, ``j_call``,
            ``min_q_value``, ``max_neighbors``, ``lengths``, ``epitope``, ``mhc_a``.
        source: Optional :func:`vdjtools.motif.pwm.germline_source` output for the same ``motif_id``.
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
        head = " / ".join(bits) or "paratope motif"
        sub = []
        if m.get("size") is not None:
            sub.append(f"n = {int(m['size']):,}")
        if m.get("freq_sum") is not None:
            sub.append(f"{100 * float(m['freq_sum']):.3g}% of repertoire")
        if m.get("min_q_value") is not None:
            sub.append(f"TCRnet q = {float(m['min_q_value']):.1e}")
        if m.get("lengths") is not None:
            # summarize() emits `lengths` comma-joined so the frame writes to TSV; joining a
            # string character by character turns "13" into "1,3".
            lens = m["lengths"]
            sub.append("len " + (lens if isinstance(lens, str)
                                 else ",".join(str(x) for x in lens)))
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
    """A page of paratope motif cards, sorted so the strongest motifs come first.

    A card is the two logos at half height plus the germline lane, sharing **one** selection limit
    across the whole page (and across pages, if you pass ``ylim_sel`` yourself). That shared limit
    is the point: it is what lets you scan a page and see which motif is actually strong.

    Args:
        logo: :func:`vdjtools.motif.pwm.motif_logo` output for many ``motif_id``.
        scores: :func:`vdjtools.motif.pwm.motif_scores` output.
        sources: Optional :func:`vdjtools.motif.pwm.germline_source` output for all of them.
        summary: Optional per-paratope motif summary from
            :func:`vdjtools.motif.pipeline.summarize`, for the card subtitles.
        sort_by: ``"d_js_mean"`` (default; bounded and comparable across widths), ``"d_js"``
            (the unnormalised sum, which favours wide motifs) or ``"n_eff"`` (size).
        ncols, nrows: Grid shape. 4 x 3 fits a 16 x 11 inch page.
        page: 0-based page index into the sorted list.
        ylim_sel: Selection limit; ``None`` computes it over **all** of ``logo``, not just this page.
        figsize: Defaults to ``(4 * ncols, 3.7 * nrows)``.

    Returns:
        ``(figure, motif_ids)`` — the ids drawn on this page, in order.
    """
    plt = _mpl()
    from .pwm import motif_columns

    if sort_by not in ("d_js_mean", "d_js", "n_eff"):
        raise ValueError("sort_by must be 'd_js_mean', 'd_js' or 'n_eff'")
    order = scores.sort(sort_by, descending=True)["motif_id"].to_list()
    per = ncols * nrows
    ids = order[page * per:(page + 1) * per]
    if ylim_sel is None:
        ylim_sel = _sel_limit(logo)
    if figsize is None:
        figsize = (4.0 * ncols, 3.7 * nrows)

    fig = plt.figure(figsize=figsize)
    outer = fig.add_gridspec(nrows, ncols, hspace=0.45, wspace=0.22,
                             top=0.94, bottom=0.04, left=0.05, right=0.98)
    smap = {r["motif_id"]: r for r in summary.iter_rows(named=True)} if summary is not None else {}
    for k, mid in enumerate(ids):
        sub = logo.filter(pl.col("motif_id") == mid)
        cols = motif_columns(sub).sort("position")
        width = int(sub["frame_width"][0])
        inner = outer[k // ncols, k % ncols].subgridspec(3, 1, height_ratios=[1, 0.12, 1],
                                                         hspace=0.05)
        a_ic, a_src, a_sel = (fig.add_subplot(inner[i]) for i in range(3))
        plot_logo(sub, a_ic, height_col="h_ic", ylim=(0, LOG2_20))
        a_ic.set_yticks([0, 4]); a_ic.tick_params(labelsize=6)
        if sources is not None:
            s = sources.filter(pl.col("motif_id") == mid).sort("position")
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

        sc = scores.filter(pl.col("motif_id") == mid).row(0, named=True)
        m = smap.get(mid, {})
        head = " / ".join(str(m[c]) for c in ("v_call", "j_call") if m.get(c)) or f"#{mid}"
        a_ic.set_title(f"{head}   n={int(m.get('size', sc['n_eff'])):,}   "
                       f"JSD={sc['d_js_mean']:.3f}", fontsize=8, loc="left", pad=3)

    fig.suptitle(f"paratope motif logos — page {page + 1}, sorted by {sort_by} "
                 f"(shared selection axis +/-{ylim_sel:.2f} bits)", fontsize=11, y=0.985)
    return fig, ids


# ------------------------------------------------------------------- the similarity graph itself

def graph_layout(edges: pl.DataFrame, n_nodes: int, *, seed: int = 0,
                 iterations: int = 200, max_nodes: int = 4000) -> np.ndarray:
    """Fruchterman-Reingold positions, laid out **per connected component** and then packed.

    Laying the whole graph out at once is the obvious thing and it is wrong here: a paratope-motif
    graph is thousands of small components, and global repulsion with nothing to pull them back
    blows them to the edges of the canvas and squashes every component to a dot. Each component is
    therefore relaxed on its own and the results are packed onto a grid by size, which is also what
    makes component *shape* -- a star, a chain, a clique -- legible at a glance.

    Args:
        edges: ``a_idx``/``b_idx`` pairs from :func:`vdjtools.motif.graph.edges`.
        n_nodes: Number of nodes; indices must be < this.
        seed: RNG seed for the initial circle jitter. Layout is otherwise deterministic.
        iterations: Relaxation steps per component; scaled down for large components.
        max_nodes: Refuse above this. Repulsion is O(n^2) per component and, more to the point, a
            figure with 20,000 nodes shows nothing -- filter to the motifs you mean to look at.

    Returns:
        ``(n_nodes, 2)`` float array.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if n_nodes > max_nodes:
        raise ValueError(f"{n_nodes} nodes exceeds max_nodes={max_nodes}; filter first "
                         "(e.g. to the top motifs by size, or to one component)")
    rng = np.random.default_rng(seed)
    a = edges["a_idx"].to_numpy() if edges.height else np.empty(0, dtype=int)
    b = edges["b_idx"].to_numpy() if edges.height else np.empty(0, dtype=int)
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_nodes, n_nodes))
    _, comp = connected_components(g, directed=False)

    pos = np.zeros((n_nodes, 2))
    order, radii = [], []
    for c in np.argsort(-np.bincount(comp, minlength=comp.max() + 1)):
        idx = np.flatnonzero(comp == c)
        if not idx.size:
            continue
        local = {v: i for i, v in enumerate(idx)}
        mask = np.isin(a, idx)
        ea = np.array([local[v] for v in a[mask]], dtype=int)
        eb = np.array([local[v] for v in b[mask]], dtype=int)
        p = _fr(len(idx), ea, eb, rng, iterations)
        pos[idx] = p
        order.append(idx)
        radii.append(max(float(np.abs(p).max()) if p.size else 0.0, 0.2))

    # Shelf-pack the components, largest first. A uniform grid would give a singleton the same
    # cell as a 200-node family and leave the figure 90% white space.
    if not radii:
        return pos
    target = max(2.2 * max(radii), 1.35 * np.sqrt(sum((2.2 * r) ** 2 for r in radii)))
    x = y = shelf = 0.0
    for idx, r in zip(order, radii):
        d = 2.2 * r
        if x > 0 and x + d > target:
            x, y, shelf = 0.0, y - shelf, 0.0
        pos[idx] += np.array([x + d / 2, y - d / 2])
        x += d
        shelf = max(shelf, d)
    return pos


def _fr(n: int, ea: np.ndarray, eb: np.ndarray, rng, iterations: int) -> np.ndarray:
    """Fruchterman-Reingold on one component. O(n^2) repulsion; components are small."""
    if n == 1:
        return np.zeros((1, 2))
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.stack([np.cos(ang), np.sin(ang)], 1) * np.sqrt(n) / 2
    p += rng.normal(0, 1e-3, p.shape)
    k = 1.0 / np.sqrt(n)
    t = 0.1 * np.sqrt(n)
    steps = max(30, min(iterations, 40_000 // max(n, 1)))
    for _ in range(steps):
        d = p[:, None, :] - p[None, :, :]
        dist = np.hypot(d[..., 0], d[..., 1]) + 1e-9
        disp = ((k * k / dist**2)[..., None] * d).sum(1)
        if ea.size:
            e = p[ea] - p[eb]
            el = np.hypot(e[:, 0], e[:, 1])[:, None] + 1e-9
            att = (el / k) * e / el
            np.add.at(disp, ea, -att)
            np.add.at(disp, eb, att)
        dl = np.hypot(disp[:, 0], disp[:, 1]) + 1e-9
        p += disp / dl[:, None] * np.minimum(dl, t)[:, None]
        t *= 0.95
    p -= p.mean(0)
    return p


def _blob(points: np.ndarray, pad: float, smooth: int = 90) -> np.ndarray:
    """A padded, rounded outline around a point cloud -- the convex hull, pushed out and splined."""
    from scipy.spatial import ConvexHull

    c = points.mean(0)
    if len(points) < 3:
        ang = np.linspace(0, 2 * np.pi, smooth)
        r = pad + (np.hypot(*(points - c).T).max() if len(points) > 1 else 0.0)
        return c + np.stack([np.cos(ang), np.sin(ang)], 1) * r
    try:
        hull = points[ConvexHull(points).vertices]
    except Exception:                      # degenerate (collinear) cloud -- fall back to a circle
        return _blob(points[:2], pad, smooth)
    v = hull - c
    hull = c + v * (1 + pad / (np.hypot(v[:, 0], v[:, 1])[:, None] + 1e-9))
    if len(hull) < 4:
        return np.vstack([hull, hull[:1]])
    from scipy.interpolate import splev, splprep
    tck, _ = splprep([np.r_[hull[:, 0], hull[0, 0]], np.r_[hull[:, 1], hull[0, 1]]], s=0, per=True)
    x, y = splev(np.linspace(0, 1, smooth), tck)
    return np.stack([x, y], 1)


def plot_graph(edges: pl.DataFrame, labels: np.ndarray, *, ax=None, pos: "np.ndarray | None" = None,
               sizes: "np.ndarray | None" = None, names: "dict | None" = None,
               highlight=None, seed: int = 0, min_outline: int = 3, label_top: "int | None" = 12,
               legend: bool = False, node_size: float = 26.0,
               figsize: "tuple[float, float]" = (10.0, 9.0), title: "str | None" = None):
    """The similarity graph, with each community outlined.

    The outline is the whole point. Node colour alone cannot show you where one motif stops and the
    next begins when two families sit next to each other, and a legend with forty entries is not
    readable; a padded hull labelled in place is.

    Args:
        edges: :func:`vdjtools.motif.graph.edges` output over the nodes being drawn. The indices
            must refer to the same node table ``labels`` was computed on.
        labels: Community label per node, from :func:`vdjtools.motif.cluster.communities`.
            ``-1`` (DBSCAN noise) is drawn grey and never outlined.
        ax: Draw onto an existing axes instead of making a figure.
        pos: Precomputed layout; ``None`` calls :func:`graph_layout`. Pass the same ``pos`` to
            draw the same graph twice (e.g. coloured by community, then by donor).
        sizes: Per-node marker area, e.g. ``sqrt(duplicate_count)``. Defaults to uniform.
        names: ``{label: text}`` drawn at the community centroid -- consensus junctions or V/J.
        label_top: Label only the this-many largest communities. Thirty overlapping captions are
            worse than none; ``None`` labels every outlined community.
        legend: Draw a colour legend from ``names`` instead of (or as well as) in-place captions.
            Use this when the grouping is not spatial -- colouring by epitope or donor, where
            members are scattered across the packed layout and a hull would span the whole canvas.
        highlight: Boolean mask or index array of nodes to ring in black, for pinning known
            reference clonotypes (tetramer-sorted TCRs, VDJdb hits) inside their family.
        seed: Layout seed.
        min_outline: Communities smaller than this are drawn but not outlined.
        node_size: Base marker area in points^2.
        figsize, title: Figure size and title when ``ax`` is None.

    Returns:
        ``(figure, pos)`` -- keep ``pos`` to redraw the same layout.
    """
    plt = _mpl()
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    labels = np.asarray(labels)
    n = len(labels)
    if pos is None:
        pos = graph_layout(edges, n, seed=seed)
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if edges.height:
        a = edges["a_idx"].to_numpy()
        b = edges["b_idx"].to_numpy()
        ax.add_collection(LineCollection(np.stack([pos[a], pos[b]], 1), colors="#9a9a9a",
                                         linewidths=0.5, alpha=0.55, zorder=1))

    uniq = [c for c in np.unique(labels) if c >= 0]
    color = {c: PAIRED[i % len(PAIRED)] for i, c in enumerate(uniq)}
    sizes_by_label = {c: int((labels == c).sum()) for c in uniq}
    labelled = set(sorted(uniq, key=lambda c: -sizes_by_label[c])[:label_top]) \
        if label_top is not None else set(uniq)
    for rank, c in enumerate(uniq):
        idx = np.flatnonzero(labels == c)
        if len(idx) < min_outline:
            continue
        pad = 0.16 + 0.02 * np.sqrt(len(idx))
        ax.add_patch(Polygon(_blob(pos[idx], pad), closed=True, facecolor=color[c], alpha=0.13,
                             edgecolor=color[c], linewidth=1.5, joinstyle="round", zorder=0))
        if names and c in names and c in labelled:
            cen = pos[idx].mean(0)
            top = pos[idx][:, 1].max()
            # Stagger alternate captions: neighbouring components sit on the same shelf, so
            # same-height labels collide exactly where the graph is most interesting.
            ax.text(cen[0], top + pad + 0.12 + (0.34 if rank % 2 else 0.0), str(names[c]),
                    ha="center", va="bottom", fontsize=7, family="monospace", color="#222222",
                    zorder=4)

    s = np.full(n, node_size) if sizes is None else np.asarray(sizes, dtype=float)
    cols = [color.get(c, "#cccccc") for c in labels]
    ax.scatter(pos[:, 0], pos[:, 1], s=s, c=cols, linewidths=0.4, edgecolors="white", zorder=2)
    if highlight is not None:
        h = np.asarray(highlight)
        h = np.flatnonzero(h) if h.dtype == bool else h
        if h.size:
            ax.scatter(pos[h, 0], pos[h, 1], s=s[h] * 2.4 if sizes is not None else node_size * 2.4,
                       facecolors="none", edgecolors="#000000", linewidths=1.1, zorder=3)

    if legend and names:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker="o", linestyle="", markersize=7,
                          markerfacecolor=color[c], markeredgecolor="white",
                          label=str(names[c]))
                   for c in sorted(uniq, key=lambda c: -sizes_by_label[c]) if c in names]
        ax.legend(handles=handles[:20], loc="upper left", bbox_to_anchor=(1.0, 1.0),
                  frameon=False, fontsize=8, handletextpad=0.3)

    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.autoscale_view()
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    return fig, pos


# ------------------------------------------------------------ the motif tree, logos at the leaves

def motif_distance(scores: pl.DataFrame, summary: "pl.DataFrame | None" = None, *,
                   v_penalty: float = 2.0, j_penalty: float = 2.0) -> np.ndarray:
    """Pairwise distance between paratope motifs: consensus edit distance plus a V/J penalty.

    Edit distance rather than a column-wise PWM comparison because motifs have different frames and
    different widths, and there is no shared coordinate to compare columns in. It also means a
    **length difference costs distance**, which is the honest behaviour: for many epitopes the
    junction length *is* part of the motif, and two families that differ only in length should not
    be drawn as the same thing.

    Args:
        scores: :func:`vdjtools.motif.pwm.motif_scores` output (needs ``motif_id``, ``consensus``).
        summary: Optional per-motif ``v_call``/``j_call``; without it only the consensus is used.
        v_penalty, j_penalty: Edits added for a gene disagreement. The defaults make a V or J
            switch cost about as much as two residue substitutions.

    Returns:
        A square distance matrix in ``scores`` row order.
    """
    from seqtree.distance import levenshtein

    cons = scores["consensus"].to_list()
    n = len(cons)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = float(levenshtein(cons[i], cons[j]))
    if summary is not None and {"v_call", "j_call"} <= set(summary.columns):
        m = {r["motif_id"]: r for r in summary.iter_rows(named=True)}
        v = [str(m.get(i, {}).get("v_call") or "") for i in scores["motif_id"]]
        jj = [str(m.get(i, {}).get("j_call") or "") for i in scores["motif_id"]]
        for i in range(n):
            for j in range(i + 1, n):
                extra = (v_penalty if v[i] != v[j] else 0.0) + (j_penalty if jj[i] != jj[j] else 0.0)
                d[i, j] = d[j, i] = d[i, j] + extra
    return d


def plot_motif_tree(logo: pl.DataFrame, scores: pl.DataFrame, *,
                    summary: "pl.DataFrame | None" = None, labels: str = "v_len",
                    extra_label: "str | None" = None,
                    height_col: str = "h_sel", method: str = "average",
                    ylim_sel: "float | None" = None, max_motifs: int = 20,
                    figsize: "tuple[float, float] | None" = None, title: "str | None" = None):
    """A dendrogram of paratope motifs with each motif's logo drawn at its leaf.

    This is the view that answers "what do I actually have?" -- related motifs sit together, and
    the logo next to each leaf says what makes it different from its neighbour. Sibling leaves that
    differ only in width are the case where **junction length is itself the motif**.

    Args:
        logo: :func:`vdjtools.motif.pwm.motif_logo` output for many motifs.
        scores: :func:`vdjtools.motif.pwm.motif_scores` output.
        summary: Optional per-motif summary for V/J labels and sizes.
        labels: Leaf label -- ``"v_len"`` (V gene and junction length), ``"v"``, ``"vj"``,
            ``"motif_id"`` or ``"consensus"``.
        extra_label: A ``summary`` column appended to each leaf label, e.g. ``"epitope"``.
        height_col: ``"h_sel"`` (default; germline already cancelled) or ``"h_ic"``.
        method: ``scipy.cluster.hierarchy.linkage`` method.
        ylim_sel: Shared selection limit. ``None`` computes it over all of ``logo`` -- shared, so
            leaves are comparable.
        max_motifs: Keep the top N by ``d_js_mean``; more than ~20 leaves is unreadable.
        figsize: Defaults to a height of ``0.62`` inch per leaf.
        title: Figure title.

    Returns:
        ``(figure, motif_ids)`` in top-to-bottom drawing order.
    """
    plt = _mpl()
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform

    from .pwm import motif_columns

    sc = scores.sort("d_js_mean", descending=True).head(max_motifs)
    ids = sc["motif_id"].to_list()
    n = len(ids)
    if n < 2:
        raise ValueError("plot_motif_tree needs at least two motifs")
    if ylim_sel is None:
        ylim_sel = _sel_limit(logo)
    if figsize is None:
        figsize = (11.0, max(3.0, 0.62 * n))

    d = motif_distance(sc, summary)
    z = linkage(squareform(d, checks=False), method=method)
    dd = dendrogram(z, no_plot=True)
    order = [ids[i] for i in dd["leaves"]]            # bottom-to-top in a left-oriented dendrogram

    smap = {r["motif_id"]: r for r in summary.iter_rows(named=True)} if summary is not None else {}
    fig = plt.figure(figsize=figsize)
    left, bottom, height = 0.03, 0.05, 0.88
    w_tree, gap = 0.16, 0.10
    ax_tree = fig.add_axes([left, bottom, w_tree, height])
    dendrogram(z, ax=ax_tree, orientation="left", link_color_func=lambda _: "#555555",
               no_labels=True)
    ax_tree.set_xticks([]); ax_tree.set_yticks([])
    for sp in ax_tree.spines.values():
        sp.set_visible(False)
    ax_tree.invert_xaxis()

    # scipy puts leaf i (bottom-to-top) at data y = 5 + 10i within ylim (0, 10n). Placing each logo
    # by that exact fraction is what keeps a leaf and its logo on the same line -- a gridspec row
    # does not, because its inter-row gaps are not part of the dendrogram's coordinate system.
    row_h = height / n * 0.70
    width_max = int(logo["frame_width"].max())
    for k, mid in enumerate(reversed(order)):
        leaf = n - 1 - k                               # k counts from the top, leaves from the bottom
        y = bottom + height * (5 + 10 * leaf) / (10 * n) - row_h / 2
        sub = logo.filter(pl.col("motif_id") == mid)
        cols = motif_columns(sub).sort("position")
        ax = fig.add_axes([left + w_tree + gap, y, 0.98 - (left + w_tree + gap), row_h])
        plot_logo(sub, ax, height_col=height_col,
                  ylim=(0, LOG2_20) if height_col == "h_ic" else (-ylim_sel, ylim_sel))
        # One shared x range across leaves, so a shorter motif reads as shorter.
        ax.set_xlim(-0.1, width_max + 0.1)
        ax.set_yticks([])
        ax.set_xticks(np.arange(int(sub["frame_width"][0])) + 0.5)
        ax.set_xticklabels(cols["consensus"].to_list(), fontsize=6.5, family="monospace")
        ax.tick_params(length=0, pad=1)
        m = smap.get(mid, {})
        text = _leaf_label(mid, m, sc, labels)
        if extra_label and m.get(extra_label) is not None:
            text = f"{text}\n{m[extra_label]}"
        ax.set_ylabel(text, rotation=0, ha="right", va="center",
                      fontsize=7.5, labelpad=8, family="monospace")

    fig.suptitle(title or f"paratope motif tree — {n} motifs, "
                          f"shared axis +/-{ylim_sel:.2f} bits", fontsize=11, y=0.985)
    return fig, list(reversed(order))


def _leaf_label(mid, meta: dict, scores: pl.DataFrame, kind: str) -> str:
    cons = scores.filter(pl.col("motif_id") == mid)["consensus"]
    if kind == "consensus":
        return cons[0] if cons.len() else str(mid)
    if kind == "motif_id":
        return f"#{mid}"
    v = str(meta.get("v_call") or "?")
    if kind == "v":
        return v
    if kind == "vj":
        return f"{v}/{meta.get('j_call') or '?'}"
    # `summarize()` emits `lengths` comma-joined so the frame writes to TSV, but a caller may hand
    # us a real list. Taking min/max of the string form gives "L,-3", which is how this was found.
    lens = meta.get("lengths")
    if isinstance(lens, str):
        lens = [int(x) for x in lens.split(",") if x.strip().isdigit()]
    elif lens is not None:
        lens = [int(x) for x in lens]
    if lens:
        span = f"L{min(lens)}-{max(lens)}" if len(lens) > 1 else f"L{lens[0]}"
    else:
        span = f"L{int(scores.filter(pl.col('motif_id') == mid)['width'][0])}"
    return f"{v} {span}"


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
    members = pl.DataFrame({"motif_id": [0] * len(seqs), "junction_aa": seqs,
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

    # Graph + tree, on two families that differ in length -- the case the tree exists to show.
    from .cluster import communities
    from .graph import edges as build_edges

    seqs2, vs, js = [], [], []
    for core, v, j in (("CASSVGLYSTDTQYF", "TRBV9", "TRBJ2-3"),
                       ("CASSVGLYSTDTQF", "TRBV9", "TRBJ2-3"),
                       ("CASSIRSSYEQYF", "TRBV19", "TRBJ2-7")):
        for p in range(4, 9):
            for a in "AGLVFY":
                seqs2.append(core[:p] + a + core[p + 1:]); vs.append(v); js.append(j)
    nodes = pl.DataFrame({"junction_aa": seqs2, "v_call": vs, "j_call": js}).unique()
    e = build_edges(nodes, scope="1,1,1,1")
    lab = communities(e, nodes.height, method="components")
    fig3, pos = plot_graph(e, lab, names={c: f"c{c}" for c in np.unique(lab)})
    assert pos.shape == (nodes.height, 2)
    assert len(fig3.axes[0].collections) >= 2, "edges and nodes must both be drawn"
    assert any(p.get_path().vertices.shape[0] > 10 for p in fig3.axes[0].patches), \
        "no community outline drawn"

    mem = nodes.with_columns(pl.Series("motif_id", lab.astype("int64")))
    big = mem.group_by("motif_id").agg(pl.len()).filter(pl.col("len") >= 4)["motif_id"]
    mem = mem.filter(pl.col("motif_id").is_in(big.implode()))
    lg = motif_logo(motif_pwm(motif_frame(mem), background=rep))
    sc = motif_scores(lg)
    summ = mem.group_by("motif_id").agg(pl.col("v_call").first(), pl.col("j_call").first())
    fig4, order = plot_motif_tree(lg, sc, summary=summ, labels="v_len")
    assert len(order) == sc.height >= 2, order
    ylims = [a.get_ylim() for a in fig4.axes[1:]]
    assert len(set(ylims)) == 1, f"the tree's logo rows must share one axis, got {set(ylims)}"

    plt.close("all")
    print(f"plot: panel with {len(axes[0].patches)} IC glyphs, {len(np.unique(lab))} communities "
          f"outlined, {len(order)} tree leaves")


if __name__ == "__main__":
    _demo()
