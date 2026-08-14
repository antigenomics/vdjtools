"""Repertoire in, metaclonotypes out.

The pipeline, in the order it runs:

1. **Prefilter.** :func:`vdjtools.overlap.tcrnet.tcrnet` scores every clonotype's within-sample
   neighbour count against a V/J-matched background. Clonotypes that pass are *cores*. Without this
   step the similarity graph of a 1e5--1e6 clonotype repertoire is both enormous and mostly noise:
   convergent recombination alone makes near-neighbours common, so an unfiltered graph chains
   unrelated families into one giant component.
2. **Graph.** :func:`vdjtools.motif.graph.edges` joins cores that share V and J and lie within the
   edit scope.
3. **Communities.** :func:`vdjtools.motif.cluster.communities` labels them.
4. **Extension** (optional). Non-core clonotypes within scope of a community are recruited to it.
   This recovers members that individually failed the enrichment test -- a real motif's rarer
   variants -- without letting them create new edges, so two communities can never be merged by a
   clonotype that belongs to neither. Recruited members are marked ``member_role="extended"`` and
   carry the preset's ``w_ext`` PWM weight (0 by default: they were chosen *because* they resemble
   the core, so counting them at full weight sharpens the profile toward its own consensus).
5. **Size filter.** Communities below ``min_size`` are dropped.

:mod:`vdjtools.motif.presets` names coherent settings for steps 1--5; pass ``preset=`` and override
only what you mean to.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl

from ..io.schema import COUNT, FREQ, JUNCTION_AA, J_CALL, V_CALL, strip_allele
from . import presets as _presets

#: HuggingFace dataset holding the control repertoires, and the sub-path of the V/J-annotated build.
CONTROL_REPO = "isalgo/airr_control"
CONTROL_DIR = "vdjdb-web-control"

#: Local mirror checked before the hub. Override with ``VDJTOOLS_AIRR_CONTROL``.
CONTROL_LOCAL = Path(os.environ.get("VDJTOOLS_AIRR_CONTROL",
                                    Path.home() / "hf" / "airr_control")) / CONTROL_DIR

_SPECIES = {"human": "HomoSapiens", "mouse": "MusMusculus"}

#: Columns of the per-clonotype membership frame.
MEMBER_COLS = ("meta_id", "junction_aa", "v_call", "j_call", "duplicate_count", "frequency",
               "n_neighbors", "n_control", "E", "p_enrichment", "q_value", "member_role", "weight")


def load_control(*, species: str = "human", locus: str = "TRB", size: int | None = None,
                 path: "str | Path | None" = None) -> pl.DataFrame:
    """Load a V/J-annotated background repertoire.

    This is **not** :func:`seqtree.control.load_control`, which returns a sequence-only ``Index``.
    A motif background has to be matched on V, J and length, so it needs the segment calls; those
    live in the ``vdjdb-web-control`` build of the ``isalgo/airr_control`` dataset -- 1e6 uniformly
    sampled productive clonotypes per species and chain, carrying ``v``, ``j``, ``VEnd`` and
    ``JStart``. See ``SOURCES.md``.

    Args:
        species: ``"human"`` or ``"mouse"``.
        locus: ``"TRA"`` or ``"TRB"`` — the only loci this control exists for.
        size: Keep only the first ``size`` clonotypes. The file is sorted by abundance, so a cap
            biases toward large clones; use it for smoke tests, not for analysis.
        path: Read this file instead of resolving one (any VDJtools-dialect table).

    Returns:
        ``junction_aa, v_call, j_call, duplicate_count, frequency, v_end, j_start`` — V and J at
        **gene** resolution, as the source file stores them, and ``v_end``/``j_start`` as
        nucleotide offsets into the junction.

    Raises:
        ValueError: If ``species`` or ``locus`` has no control.
        FileNotFoundError: If neither the local mirror nor the hub yields the file.
    """
    if path is None:
        if species not in _SPECIES:
            raise ValueError(f"species must be one of {sorted(_SPECIES)}; got {species!r}")
        if locus not in ("TRA", "TRB"):
            raise ValueError(f"no control repertoire for locus {locus!r}; only TRA and TRB exist. "
                             "Pass control=<frame> or background='model'.")
        name = f"{_SPECIES[species]}.{locus}.txt.gz"
        path = CONTROL_LOCAL / name
        if not Path(path).exists():
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(CONTROL_REPO, f"{CONTROL_DIR}/{name}", repo_type="dataset")

    df = pl.read_csv(path, separator="\t", n_rows=size,
                     schema_overrides={"v": pl.Utf8, "j": pl.Utf8})
    return df.select(
        pl.col("cdr3aa").alias(JUNCTION_AA),
        pl.col("v").alias(V_CALL),
        pl.col("j").alias(J_CALL),
        pl.col("count").cast(pl.Int64).alias(COUNT),
        pl.col("freq").cast(pl.Float64).alias(FREQ),
        pl.col("VEnd").cast(pl.Int32).alias("v_end"),
        pl.col("JStart").cast(pl.Int32).alias("j_start"),
    ).drop_nulls(JUNCTION_AA)


def _gene_level(df: pl.DataFrame) -> pl.DataFrame:
    """Reduce V/J to gene resolution, matching the control's own naming."""
    cols = [c for c in (V_CALL, J_CALL) if c in df.columns]
    return df.with_columns([strip_allele(pl.col(c)).alias(c) for c in cols]) if cols else df


def _extend(cores: pl.DataFrame, labels: np.ndarray, rest: pl.DataFrame, *,
            scope: str, match_v: bool, match_j: bool, rounds: int, threads: int) -> pl.DataFrame:
    """Recruit non-core clonotypes that fall within scope of exactly one community.

    Each non-core is searched against the core set once, per (V, J) group, and takes the label of
    its best hit. Ties on distance go to the larger community, which is deterministic given the
    label numbering. No edge is ever created *between* two non-cores, so extension cannot merge
    communities -- unlike the VDJdb pipeline's second expansion round, which does exactly that.
    """
    if rest.is_empty() or not rounds:
        return rest.head(0).with_columns(pl.Series("meta_id", [], dtype=pl.Int64))

    import seqtree
    from vdjmatch.match.scope import search_params

    params = search_params(scope)
    keys = [c for c, on in ((V_CALL, match_v), (J_CALL, match_j))
            if on and c in cores.columns and c in rest.columns]
    size = np.bincount(labels)
    out_idx: list[int] = []
    out_lab: list[int] = []

    core_tagged = cores.with_row_index("_ci").with_columns(pl.Series("_lab", labels))
    rest_tagged = rest.with_row_index("_ri")
    if keys:
        core_groups = {tuple(g.row(0, named=True)[k] for k in keys): g
                       for g in core_tagged.partition_by(keys)}
        rest_groups = rest_tagged.partition_by(keys)
    else:
        core_groups = {(): core_tagged}
        rest_groups = [rest_tagged]

    for sub in rest_groups:
        key = tuple(sub.row(0, named=True)[k] for k in keys)
        core = core_groups.get(key)
        if core is None:
            continue
        lab = core["_lab"].to_numpy()
        index = seqtree.Index.build(core[JUNCTION_AA].to_list(), alphabet="aa")
        hits = index.search_batch(sub[JUNCTION_AA].to_list(), params, threads=threads)
        for ri, hit_list in zip(sub["_ri"].to_list(), hits):
            if not hit_list:
                continue
            best = min(hit_list, key=lambda h: (h.score, -size[lab[h.ref_id]]))
            out_idx.append(ri)
            out_lab.append(int(lab[best.ref_id]))

    if not out_idx:
        return rest.head(0).with_columns(pl.Series("meta_id", [], dtype=pl.Int64))
    return (rest[out_idx].with_columns(pl.Series("meta_id", out_lab, dtype=pl.Int64))
            .unique(subset=[JUNCTION_AA, *keys], keep="first", maintain_order=True))


def discover(sample: pl.DataFrame, *, preset: str = "indel", control=None,
             species: str = "human", locus: str | None = None,
             method: str | None = None, alpha: float | None = None,
             min_degree: int | None = None, top_n: int | None = None,
             min_size: int | None = None, extend: bool = True,
             threads: int = 0) -> "tuple[pl.DataFrame, pl.DataFrame]":
    """Discover metaclonotypes in one repertoire.

    Args:
        sample: Clonotype frame (canonical schema). V/J are reduced to gene resolution internally
            so they match the control's naming.
        preset: A name from :mod:`vdjtools.motif.presets` — ``"strict"``, ``"indel"`` (default),
            ``"wide"`` or ``"legacy_vdjdb"``. Sets the scope, V/J matching, grouping, community
            method and thresholds together; see :func:`vdjtools.motif.presets.table`.
        control: Passed straight to :func:`~vdjtools.overlap.tcrnet.tcrnet`. A
            :class:`~vdjtools.overlap.tcrnet.GroupedControl` built once with
            :func:`~vdjtools.overlap.tcrnet.build_grouped_control` and reused is the efficient form
            for a cohort. ``None`` loads the matched background.
        species: Species for the background control.
        locus: Force a single locus. ``None`` infers it from ``v_call``.
        method: Override the preset's community algorithm.
        alpha: Override the preset's significance threshold.
        min_degree: Override the preset's minimum within-sample degree for a core.
        top_n: Instead of a threshold, take the ``top_n`` clonotypes by ``p_enrichment``. Useful
            when a sample is small enough that nothing clears FDR.
        min_size: Override the preset's minimum metaclonotype size.
        extend: Recruit non-core neighbours (the preset's ``extend_rounds``/``w_ext``).
        threads: Worker threads for the native searches (``0`` = all cores).

    Returns:
        ``(members, summary)``. ``members`` has one row per clonotype in a surviving metaclonotype
        (:data:`MEMBER_COLS`), with ``member_role`` in ``{"core", "extended"}`` and ``weight`` the
        PWM weight. ``summary`` has one row per metaclonotype — see :func:`summarize`.

    Raises:
        KeyError: If ``preset`` is unknown.
        ValueError: If the sample and control disagree about gene naming (see
            :func:`~vdjtools.overlap.tcrnet.tcrnet`).
    """
    from ..overlap.tcrnet import tcrnet
    from .cluster import communities
    from .graph import edges

    p = _presets.get(preset)
    method = method if method is not None else p.method
    alpha = alpha if alpha is not None else p.alpha
    min_degree = min_degree if min_degree is not None else p.min_degree
    min_size = min_size if min_size is not None else p.min_size

    sample = _gene_level(sample)
    scored = tcrnet(sample, control=control, scope=p.scope, locus=locus, species=species,
                    grouping=p.grouping, threads=threads)
    # tcrnet collapses to unique junctions and returns summed counts but no frequency; recompute it
    # on the collapsed frame so `freq_sum` in the summary is a real share of the repertoire.
    total = scored[COUNT].sum() or 1
    scored = scored.with_columns((pl.col(COUNT) / total).cast(pl.Float64).alias(FREQ))

    if top_n is not None:
        keep = scored.sort("p_enrichment").head(top_n)
    else:
        keep = scored.filter((pl.col(p.by) < alpha) & (pl.col("n_neighbors") >= min_degree))

    cores = keep.select([c for c in MEMBER_COLS if c in keep.columns]).unique(
        subset=[JUNCTION_AA, V_CALL, J_CALL], keep="first", maintain_order=True)
    if cores.is_empty():
        empty = pl.DataFrame(schema={c: pl.Utf8 for c in MEMBER_COLS})
        return empty, summarize(empty)

    e = edges(cores, scope=p.scope, match_v=p.match_v, match_j=p.match_j, threads=threads)
    labels = communities(e, cores.height, method=method, resolution=p.resolution)
    cores = cores.with_columns(pl.Series("meta_id", labels, dtype=pl.Int64),
                               pl.lit("core").alias("member_role"),
                               pl.lit(1.0).alias("weight"))

    parts = [cores]
    if extend and p.extend_rounds:
        core_keys = cores.select([JUNCTION_AA, V_CALL, J_CALL])
        rest = scored.join(core_keys, on=[JUNCTION_AA, V_CALL, J_CALL], how="anti")
        rest = rest.select([c for c in MEMBER_COLS if c in rest.columns])
        recruited = _extend(cores, labels, rest, scope=p.scope, match_v=p.match_v,
                            match_j=p.match_j, rounds=p.extend_rounds, threads=threads)
        if recruited.height:
            parts.append(recruited.with_columns(pl.lit("extended").alias("member_role"),
                                                pl.lit(p.w_ext).alias("weight")))

    members = pl.concat(parts, how="diagonal")
    big = (members.group_by("meta_id").len()
           .filter(pl.col("len") >= min_size).select("meta_id"))
    members = members.join(big, on="meta_id", how="semi")
    # Renumber so meta_id is dense and ordered by size, largest first.
    order = (members.group_by("meta_id").len().sort("len", descending=True)
             .with_row_index("_new"))
    members = (members.join(order.select("meta_id", "_new"), on="meta_id")
               .drop("meta_id").rename({"_new": "meta_id"})
               .with_columns(pl.col("meta_id").cast(pl.Int64))
               .select([c for c in MEMBER_COLS if c in members.columns or c == "meta_id"])
               .sort(["meta_id", "p_enrichment"]))
    return members, summarize(members)


def summarize(members: pl.DataFrame) -> pl.DataFrame:
    """One row per metaclonotype: what the gallery needs to sort and label a panel.

    Args:
        members: The membership frame from :func:`discover`.

    Returns:
        ``meta_id, size, n_core, n_extended, freq_sum, v_call, j_call, n_v, n_j, lengths, n_len,
        min_p_enrichment, min_q_value, max_neighbors`` — where ``v_call``/``j_call`` are the
        plurality calls and ``lengths`` is a **comma-joined string** of the distinct junction
        lengths. NOTE: a string rather than a list so the frame writes to TSV; a nested column
        makes ``write_csv`` raise, and this is a report column with nothing to compute on.
    """
    if members.is_empty():
        return pl.DataFrame(schema={"meta_id": pl.Int64, "size": pl.UInt32, "n_core": pl.UInt32,
                                    "n_extended": pl.UInt32, "freq_sum": pl.Float64,
                                    "v_call": pl.Utf8, "j_call": pl.Utf8, "n_v": pl.UInt32,
                                    "n_j": pl.UInt32, "lengths": pl.Utf8, "n_len": pl.UInt32,
                                    "min_p_enrichment": pl.Float64, "min_q_value": pl.Float64,
                                    "max_neighbors": pl.Int64})
    return (members
            .with_columns(pl.col(JUNCTION_AA).str.len_chars().alias("_len"))
            .group_by("meta_id")
            .agg(pl.len().cast(pl.UInt32).alias("size"),
                 (pl.col("member_role") == "core").sum().cast(pl.UInt32).alias("n_core"),
                 (pl.col("member_role") == "extended").sum().cast(pl.UInt32).alias("n_extended"),
                 pl.col(FREQ).sum().alias("freq_sum"),
                 pl.col(V_CALL).mode().first().alias(V_CALL),
                 pl.col(J_CALL).mode().first().alias(J_CALL),
                 pl.col(V_CALL).n_unique().cast(pl.UInt32).alias("n_v"),
                 pl.col(J_CALL).n_unique().cast(pl.UInt32).alias("n_j"),
                 pl.col("_len").unique().sort().alias("lengths"),
                 pl.col("_len").n_unique().cast(pl.UInt32).alias("n_len"),
                 pl.col("p_enrichment").min().alias("min_p_enrichment"),
                 pl.col("q_value").min().alias("min_q_value"),
                 pl.col("n_neighbors").max().alias("max_neighbors"))
            # Collapse the length list AFTER the aggregation: inside agg the expression is already
            # per-group-list-valued and list.join does not apply to it.
            .with_columns(pl.col("lengths").cast(pl.List(pl.Utf8)).list.join(","))
            .sort("size", descending=True))


def _demo() -> None:
    """A planted motif must come back as one metaclonotype; unrelated clonotypes must not join it."""
    import random

    rng = random.Random(0)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    motif = ["CASS" + p + "GQAYEQYF" for p in "LIVMFYWK"]      # 8 one-substitution variants
    noise = ["CASS" + "".join(rng.choice(aa) for _ in range(9)) for _ in range(300)]
    seqs = motif + noise
    df = pl.DataFrame({
        JUNCTION_AA: seqs,
        V_CALL: ["TRBV19"] * len(seqs),
        J_CALL: ["TRBJ2-7"] * len(seqs),
        COUNT: [10] * len(seqs),
        FREQ: [1.0 / len(seqs)] * len(seqs),
    })

    # Score against the sample's own noise as the control: the planted star is enriched, the
    # random background is not. This keeps the self-check offline.
    from ..overlap.tcrnet import GroupedControl

    gc = GroupedControl(df.filter(~pl.col(JUNCTION_AA).is_in(motif)), grouping="none")
    members, summary = discover(df, preset="strict", control=gc, top_n=12, min_size=3,
                                extend=False)
    assert members.height, "the planted motif was not recovered"
    top = summary.row(0, named=True)
    got = set(members.filter(pl.col("meta_id") == top["meta_id"])[JUNCTION_AA].to_list())
    assert got <= set(motif), f"unrelated clonotypes joined the motif: {got - set(motif)}"
    assert len(got) >= 5, f"only {len(got)} of 8 motif members recovered"
    assert top["lengths"] == [13] and top["n_v"] == 1
    assert summary["size"].sum() == members.height
    print(f"discover: {summary.height} metaclonotype(s), top has {top['size']} members")


if __name__ == "__main__":
    _demo()
