"""Auditable export of lineage trees: membership, node and edge tables, DOT and vector output.

A drawing is the last place a silent inference can enter an analysis, because by the time a
tree is a picture nobody can check it against the data any more. Everything here is built so
that the picture and the tables it came from stay the same object:

**The membership map is machine-readable and conserves weights.** :func:`membership` is one row
per (node, observation), so collapsing identical sequences onto one node is reversible and
every read, UMI and cell count can be summed back to the input. A node is not a cell and a
read count is not a cell count; the three weights stay in three columns and none of them is
ever written onto an inferred node.

**An inferred node acquires nothing.** :func:`node_annotations` emits rows only for
observations, so an ancestor has no isotype, no compartment and no abundance -- not a blank
that could be read as "IgM", an absence. ``state_source`` on every node says which it is.

**A layout states what its geometry means.** :func:`to_graphviz` writes that declaration into
the graph itself, as a caption Graphviz renders, so it survives being pasted into a slide. In
the ``topology`` view edge length carries no information at all and the substitution counts are
on the edge labels; in the ``phylogram`` view rank separation is proportional to substitutions
and the perpendicular axis is still only layout. Neither claims time.

**Nothing is cropped silently.** :func:`to_graphviz` refuses a tree larger than ``max_nodes``
rather than drawing part of one, and :func:`collapse_subtrees` is the declared way to shrink
it -- it returns the reduced tree *and* a provenance table naming every node it folded away.
The complete tree remains in the node, edge and membership tables either way.
"""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

import polars as pl

from .schema import WEIGHT_COLUMNS
from .trees import LineageTree, node_observations

#: Where a node's sequence came from. An inferred node is never ``observed``.
STATE_SOURCES = ("observed", "germline", "reconstructed")

#: ColorBrewer qualitative Set2, with its grey held back for the unknown category rather than
#: spent on a value. Hand-picked figure colours are what this avoids.
PALETTE = ("#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494")
UNKNOWN_COLOUR = "#b3b3b3"

_VIEWS = {
    "topology": "Edge length carries no information; substitutions are on the edge labels.",
    "phylogram": "Scale: one rank step = one substitution. The other axis is layout, not distance.",
}


def _as_trees(trees) -> list[LineageTree]:
    if isinstance(trees, LineageTree):
        return [trees]
    if isinstance(trees, Mapping):
        return list(trees.values())
    return list(trees)


def _state_source(tree: LineageTree, node: str, observed: bool) -> str:
    if node == tree.root:
        return "germline"
    return "observed" if observed else "reconstructed"


def membership(trees, df: pl.DataFrame | None = None, *,
               id_column: str = "sequence_id") -> pl.DataFrame:
    """One row per (node, observation), so collapsing onto a node stays reversible.

    Identical sequences share a node, which is what makes a tree a tree; this table is how a
    reader gets back from the node to the observations behind it and their weights. Any of
    :data:`~vdjtools.lineage.schema.WEIGHT_COLUMNS` present in ``df`` is carried through, and
    summing one over this table reproduces the input total exactly.

    An inferred node gets one row with a null ``sequence_id`` and null weights. Not zero: it
    is not a cell, not a molecule and not a read, and a 0 in a weight column would sum into
    totals as though somebody had counted it.
    """
    group = _as_trees(trees)
    present = [w for w in WEIGHT_COLUMNS if df is not None and w in df.columns]
    rows: list[dict] = []
    for tree in group:
        observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
        for node in tree.nodes["node_id"].to_list():
            source = _state_source(tree, node, bool(observed[node]))
            if source == "observed":
                for obs in node_observations(node):
                    rows.append({"clone_id": tree.clone_id, "node_id": node,
                                 "sequence_id": obs, "state_source": source})
            else:
                rows.append({"clone_id": tree.clone_id, "node_id": node,
                             "sequence_id": None, "state_source": source})
    out = pl.DataFrame(rows, schema={"clone_id": pl.String, "node_id": pl.String,
                                     "sequence_id": pl.String, "state_source": pl.String})
    if present:
        weights = df.select(pl.col(id_column).alias("sequence_id"),
                            *[pl.col(w) for w in present])
        out = out.join(weights, on="sequence_id", how="left")
    return out.sort("clone_id", "node_id", "sequence_id", nulls_last=False)


def node_table(trees) -> pl.DataFrame:
    """Structural facts about every node: what it is, where it sits, how many observations.

    Carries no trait: an isotype or a compartment belongs to an observation, not to a node, and
    :func:`node_annotations` is where those live. Keeping them apart is what stops an inferred
    ancestor from picking one up by being in the same row.
    """
    rows: list[dict] = []
    for tree in _as_trees(trees):
        tips = set(tree.nodes["node_id"].to_list()) - set(tree.edges["parent"].to_list())
        for node, obs, depth, dist in zip(tree.nodes["node_id"], tree.nodes["observed"],
                                          tree.nodes["depth"],
                                          tree.nodes["distance_from_root"]):
            source = _state_source(tree, node, bool(obs))
            rows.append({
                "clone_id": tree.clone_id, "node_id": node, "state_source": source,
                "is_root": node == tree.root, "is_tip": node in tips,
                "depth": depth, "distance_from_root": dist,
                "n_observations": len(node_observations(node)) if source == "observed" else 0,
                "sequence": tree.sequences()[node],
            })
    return pl.DataFrame(rows, schema={
        "clone_id": pl.String, "node_id": pl.String, "state_source": pl.String,
        "is_root": pl.Boolean, "is_tip": pl.Boolean, "depth": pl.Int64,
        "distance_from_root": pl.Int64, "n_observations": pl.Int64, "sequence": pl.String})


def edge_table(trees) -> pl.DataFrame:
    """Every edge with its distance in substitutions, keyed by family."""
    frames = [t.edges.with_columns(pl.lit(t.clone_id).alias("clone_id"))
               .select("clone_id", "parent", "child", "distance") for t in _as_trees(trees)]
    return pl.concat(frames) if frames else pl.DataFrame(
        schema={"clone_id": pl.String, "parent": pl.String, "child": pl.String,
                "distance": pl.Int64})


def node_annotations(trees, df: pl.DataFrame, *, columns, id_column: str = "sequence_id"
                     ) -> pl.DataFrame:
    """Per-node trait values in long form: one row per (node, column, value).

    Long rather than wide because a node several observations collapsed onto can carry two
    values, and a wide table would have to pick one or flatten them into a single cell that
    cannot be sorted or joined. ``n_observations`` says how many observations on that node
    carried each value.

    A value that was **absent in the input stays a row with a null value**, so "we looked and
    the call was missing" is visible rather than inferred from the row not being there.
    Inferred and germline nodes produce no rows at all -- the distinction the whole table
    exists for.
    """
    columns = list(columns)
    missing = [c for c in [id_column, *columns] if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s) {missing}; have {df.columns}")
    lookup = {col: dict(zip(df[id_column].to_list(), df[col].to_list())) for col in columns}
    rows: list[dict] = []
    for tree in _as_trees(trees):
        observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
        for node in tree.nodes["node_id"].to_list():
            if _state_source(tree, node, bool(observed[node])) != "observed":
                continue
            obs = node_observations(node)
            for col in columns:
                counts: dict = {}
                for o in obs:
                    value = lookup[col].get(o)
                    counts[value] = counts.get(value, 0) + 1
                for value, n in counts.items():
                    rows.append({"clone_id": tree.clone_id, "node_id": node, "column": col,
                                 "value": None if value is None else str(value),
                                 "n_observations": n})
    return pl.DataFrame(rows, schema={"clone_id": pl.String, "node_id": pl.String,
                                      "column": pl.String, "value": pl.String,
                                      "n_observations": pl.Int64}) \
             .sort("clone_id", "node_id", "column", "value", nulls_last=True)


def collapse_subtrees(tree: LineageTree, *, min_size: int,
                      labels: Mapping[str, str] | None = None
                      ) -> tuple[LineageTree, pl.DataFrame]:
    """Fold large uniform clades into their own root, and say exactly what was folded.

    A maximal subtree is collapsed when it holds at least ``min_size`` nodes and -- where
    ``labels`` is given -- every node in it carries the same label, so a clade is never merged
    across the distinction a reader is looking at. The clade's root stays as the node; its
    descendants are removed from the drawing and listed in the returned provenance frame.

    The returned tree is for **drawing only**. Distances to nodes outside the clade are
    untouched, but the clade's internal structure is gone, so do not re-measure anything on
    it; :func:`node_table`, :func:`edge_table` and :func:`membership` on the original tree
    remain the complete record, which is the point of returning the provenance rather than
    quietly producing a smaller tree.
    """
    if min_size < 2:
        raise ValueError(f"min_size must be at least 2, got {min_size}")
    children = tree.children()

    def subtree(node: str) -> list[str]:
        out, stack = [], [node]
        while stack:
            cur = stack.pop()
            out.append(cur)
            stack.extend(children.get(cur, ()))
        return out

    folded: dict[str, list[str]] = {}
    removed: set[str] = set()
    stack = [tree.root]
    while stack:
        node = stack.pop()
        if node in removed:
            continue
        kids = subtree(node)
        uniform = labels is None or len({labels.get(k) for k in kids}) == 1
        if node != tree.root and len(kids) >= min_size and uniform:
            folded[node] = [k for k in kids if k != node]
            removed.update(folded[node])
            continue
        stack.extend(children.get(node, ()))

    keep = [n for n in tree.nodes["node_id"].to_list() if n not in removed]
    nodes = tree.nodes.filter(pl.col("node_id").is_in(keep))
    edges = tree.edges.filter(pl.col("parent").is_in(keep) & pl.col("child").is_in(keep))
    counts = {n: sum(len(node_observations(k)) for k in [n, *kids])
              for n, kids in folded.items()}
    provenance = pl.DataFrame(
        [{"clone_id": tree.clone_id, "node_id": n, "collapsed_node": k,
          "n_nodes": len(kids) + 1, "n_observations": counts[n]}
         for n, kids in folded.items() for k in kids],
        schema={"clone_id": pl.String, "node_id": pl.String, "collapsed_node": pl.String,
                "n_nodes": pl.Int64, "n_observations": pl.Int64}).sort("node_id",
                                                                       "collapsed_node")
    reduced = LineageTree(clone_id=tree.clone_id, nodes=nodes, edges=edges,
                          method=f"{tree.method}+collapsed", root=tree.root)
    return reduced, provenance


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def to_graphviz(tree: LineageTree, *, view: str = "topology",
                annotation: Mapping[str, str] | None = None,
                sizes: Mapping[str, int] | None = None, max_nodes: int = 400,
                node_label: str = "none", title: str | None = None
                ) -> tuple[str, pl.DataFrame]:
    """Graphviz DOT for one tree, plus the legend that decodes it, as a table.

    Returns ``(dot, legend)``. The legend is a frame rather than a paragraph because a figure
    key that only exists in prose is the first thing lost when the picture moves; it names
    every shape and colour the DOT actually uses.

    ``view`` is ``"topology"`` or ``"phylogram"`` and its meaning is written into the graph as
    a caption Graphviz renders, so the geometry cannot be over-read after the image leaves
    here. ``annotation`` maps a node to one trait value and colours it; a node with no entry
    takes the grey unknown colour, which is a visible category rather than an invisible one.
    ``sizes`` labels a node with how many observations it holds, for a tree that has been
    through :func:`collapse_subtrees`.

    ``node_label`` defaults to ``"none"``, and that default comes from looking at the output:
    with ``"id"`` a real family is unreadable, because a node id is a sequencing read name and
    a node several reads collapsed onto is all of them joined. Graphviz sizes a circle to its
    text, so those nodes become the largest things in the figure and the topology -- the thing
    the drawing exists to show -- disappears behind them. Unlabelled nodes are all one size;
    the ids are in :func:`node_table` and :func:`membership`, where they can be read.

    A phylogram is **as tall as the family is deep in substitutions**: one real family with a
    55-substitution branch renders 1,051 x 4,586 pt, which is right and is not a slide. Use
    ``topology`` for a slide and the phylogram for the record. Scaling the long branch down to
    fit is the one thing neither view does.

    A tree with more than ``max_nodes`` nodes is **refused**, not cropped. Drawing part of a
    tree and leaving the frame to imply the rest is how a long branch disappears.
    """
    if view not in _VIEWS:
        raise ValueError(f"view must be one of {sorted(_VIEWS)}, got {view!r}")
    if node_label not in ("none", "id"):
        raise ValueError(f"node_label must be 'none' or 'id', got {node_label!r}")
    if len(tree) > max_nodes:
        raise ValueError(
            f"{len(tree)} nodes is more than max_nodes={max_nodes}; a cropped drawing implies "
            "the part it leaves out looks like the part it shows. Collapse declared clades "
            "with `collapse_subtrees`, or raise max_nodes deliberately")

    values = sorted({v for v in (annotation or {}).values() if v is not None})
    colour = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(values)}
    # Escape the parts, then join with DOT's own line break. Escaping afterwards doubles the
    # backslash and the caption renders as one run-on line with a literal \\n in it -- which is
    # what the first rendered figure showed.
    caption = _escape(_VIEWS[view])
    if title:
        caption = _escape(title) + "\\n" + caption

    out = [f'digraph "{_escape(tree.clone_id or "lineage")}" {{',
           "  rankdir=TB;", "  graph [labelloc=b, fontsize=10, "
           f'label="{caption}"];',
           '  node [shape=circle, style=filled, fontsize=8, fixedsize=true, '
           'width=0.3, height=0.3, label="", fillcolor="white"];']
    observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
    shapes_used: set[str] = set()
    unknown_used = False
    for node in tree.nodes["node_id"].to_list():
        source = _state_source(tree, node, bool(observed[node]))
        shape = {"germline": "doublecircle", "observed": "circle",
                 "reconstructed": "diamond"}[source]
        shapes_used.add(shape)
        attrs = [f"shape={shape}"]
        if source == "observed" and annotation is not None:
            fill = colour.get(annotation.get(node), UNKNOWN_COLOUR)
            unknown_used = unknown_used or fill == UNKNOWN_COLOUR
            attrs.append(f'fillcolor="{fill}"')
        elif source == "observed":
            attrs.append('fillcolor="white"')
        else:
            # An inferred node is never coloured by a trait: it has none.
            attrs.append('fillcolor="white"')
        if node_label == "id":
            attrs.append(f'label="{_escape(node)}", fixedsize=false')
        if sizes and node in sizes:
            attrs.append(f'label="{sizes[node]}", width=0.6, height=0.6')
        out.append(f'  "{_escape(node)}" [{", ".join(attrs)}];')
    for p, c, d in zip(tree.edges["parent"], tree.edges["child"], tree.edges["distance"]):
        extra = f", minlen={max(1, int(round(float(d))))}" if view == "phylogram" else ""
        out.append(f'  "{_escape(p)}" -> "{_escape(c)}" [label="{d}"{extra}];')
    out.append("}")

    # Only what this drawing actually uses. A legend is a key to the picture in front of the
    # reader, not a catalogue of the vocabulary -- a symbol listed but absent sends them
    # looking for something that is not there.
    meanings = {"doublecircle": "germline root", "circle": "observed sequence",
                "diamond": "reconstructed ancestor, not observed"}
    legend_rows = [{"channel": "shape", "key": k, "meaning": meanings[k]}
                   for k in ("doublecircle", "circle", "diamond") if k in shapes_used]
    legend_rows += [
        {"channel": "edge label", "key": "number", "meaning": "substitutions on that edge"},
        {"channel": "geometry", "key": view, "meaning": _VIEWS[view]},
    ]
    if annotation is not None:
        used = {v for n, v in annotation.items()
                if v in colour and n in observed and observed[n] and n != tree.root}
        legend_rows += [{"channel": "fill", "key": v, "meaning": colour[v]}
                        for v in values if v in used]
        if unknown_used:
            legend_rows.append({"channel": "fill", "key": "unknown or not annotated",
                                "meaning": UNKNOWN_COLOUR})
    if sizes:
        legend_rows.append({"channel": "node label", "key": "a number",
                            "meaning": "observations behind a collapsed clade"})
    return "\n".join(out), pl.DataFrame(legend_rows, schema={"channel": pl.String,
                                                             "key": pl.String,
                                                             "meaning": pl.String})


def render(dot: str, out: Path, *, engine: str = "dot", format: str | None = None) -> Path:
    """Render DOT to a vector file with Graphviz, or refuse and say how to install it.

    No raster fallback and no silent skip. A figure step that quietly produces nothing is how
    a stale image ends up in a manuscript, so a missing Graphviz is an error with the name of
    the thing to install, not a warning.
    """
    out = Path(out)
    fmt = format or out.suffix.lstrip(".").lower() or "svg"
    if fmt not in ("svg", "pdf", "ps", "dot"):
        raise ValueError(f"format must be a vector one (svg, pdf, ps, dot), got {fmt!r}")
    exe = shutil.which(engine)
    if exe is None:
        raise RuntimeError(
            f"Graphviz's {engine!r} is not on PATH, so nothing was written. Install Graphviz "
            "(`brew install graphviz`, `apt install graphviz`, `conda install graphviz`) and "
            "run this again, or write the DOT and render it elsewhere")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([exe, f"-T{fmt}", "-o", str(out)], input=dot, text=True,
                            capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"{engine} exited {result.returncode}: {result.stderr.strip()}")
    return out
