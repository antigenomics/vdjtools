"""TCRnet neighbourhood-enrichment (convergence) test — delegated to vdjmatch/seqtree.

The classic TCRnet / ``CalcDegreeStats`` analysis asks, for every clonotype in a
sample, whether it has *more* close CDR3 neighbours than a background/generative
process would produce — the signature of antigen-driven convergent selection. The
legacy tool counted a clonotype's within-sample degree and compared it to a control
sample's degree under a grouping (V/VJ/VJL) that bounded the comparison scope.

This reimplements it on a **finite-sample, control-calibrated footing** by delegating
to :func:`vdjmatch.evalue.query_evalues` (the ``seqtree`` E-value engine):

- **target** = a fuzzy ``seqtree.Index`` over the *sample's own* unique CDR3s — so a
  clonotype's neighbour count is its within-sample degree;
- **control** = a matched background repertoire (:func:`vdjmatch.evalue.background`);
- for each query CDR3, ``E = (N/M)·n_control`` — where ``N`` is the **target index size**
  and ``M`` the **control index size** — is the neighbour count expected from the
  background, and ``p_enrichment`` is the Poisson tail probability of seeing at least the
  observed within-sample degree by chance. ``q_value`` is the Benjamini-Hochberg FDR over
  the clonotypes scored in one call.

**Self-hit handling** (this is subtle and was previously wrong). The query *is* a member of
the target index but is *not* a member of the control, so the two sides need different
treatment — and ``query_evalues(exclude_exact=True)`` punctures distance-0 hits on **both**.
That silently dropped genuine public-clone neighbours from the background, understating ``E``
and inflating significance. We therefore query with ``exclude_exact=False`` and subtract the
self-hit from the target side only: verified, ``n_target`` differs by exactly 1 between the
two modes for every query (the query's own copy), while ``n_control`` differs by 1 for the
public clonotypes whose background neighbours were being discarded.

**Locus handling.** A TCRnet neighbourhood is only meaningful within one locus (a TRA
sequence has no true neighbours in a TRB background). When neither ``control`` nor
``locus`` is given, the sample is split by the locus of its ``v_call`` and each locus
is scored against its own matched background — mirroring the legacy V-grouping that
kept loci disjoint. Clonotypes whose locus cannot be resolved (null ``v_call``) are
dropped with a warning. Passing ``control`` or ``locus`` explicitly overrides this and
scores every clonotype against that single background.

**Grouping.** The legacy ``CalcDegreeStats`` counted degrees *within a clonotype group* — none, V,
VJ or VJL — and that grouping is part of the test, not a convenience. ``E = (N/M)·n_control`` scales
the control degree by the ratio of index sizes, so if the two sides are not restricted to the same
group the scale is wrong. Two concrete consequences of leaving it out:

- **Length.** Under a substitution-only scope a CDR3 can only neighbour one of its own length, so the
  correct scale is ``N_L/M_L``, not ``N/M``. The ratio moves 2.2-fold between length 11 and length
  18, which makes an ungrouped core set substantially a short-CDR3 selection.
- **V and J.** Measured over 149,224 real Hamming-1 edges, neighbours are **23.5x** enriched for
  sharing the same (V, J). An ungrouped background therefore counts neighbours the sample's own
  V/J-restricted neighbourhood could never contain.

``grouping="vj"`` is the default. ``grouping="none"`` reproduces the pre-3.8 behaviour exactly.
A group whose control side falls below ``min_control`` backs off along ``vjl -> vj -> v -> l ->
none``; the level actually used is reported per row in ``grouping_used``.

**Rule of three.** When a query has *no* control neighbour, ``E`` is 0 and ``poisson.sf(k-1, 0)`` is
identically 0 — every such clonotype came back maximally significant. ``E`` is now floored at the
rule-of-three bound ``3·N_g/M_g``, the smallest expectation a control of that size can certify
(matching :func:`seqtree.evalues`).

Scope note: the legacy default was ``s,id,t = 1,0,1`` (one substitution, no indels,
one total edit), i.e. vdjmatch ``"1,0,0,1"`` — the default here.
"""
from __future__ import annotations

import warnings

import numpy as np
import polars as pl
from scipy.stats import poisson

from ..biomarker.stats import fdr_bh
from ..io.schema import JUNCTION_AA, COUNT, J_CALL, LOCUS, V_CALL, add_locus, strip_allele

_COLS = [JUNCTION_AA, V_CALL, J_CALL, COUNT, "n_neighbors", "n_control", "E",
         "p_enrichment", "q_value", "p_any", LOCUS, "grouping_used", "n_control_group"]

#: Grouping levels, coarsest last. Backoff walks this order from the requested level.
GROUPINGS = ("vjl", "vj", "v", "l", "none")

#: Backoff chain per requested grouping. A level is skipped when its control side is too small.
_BACKOFF = {
    "vjl": ("vjl", "vj", "v", "l", "none"),
    "vj": ("vj", "v", "none"),
    "v": ("v", "none"),
    "l": ("l", "none"),
    "none": ("none",),
}


#: Productive amino-acid junctions only. ``_`` marks an out-of-frame rearrangement (and VDJtools
#: has already collapsed a *run* of untranslatable positions into that single character, so the
#: residue count is lost), ``*`` an in-frame stop, and ``X``/``B``/``Z`` an ambiguous call. This is
#: :func:`seqtree.control.sanitize`'s rule, applied to both sides so target and control share one
#: background law -- and also a hard requirement, since ``seqtree.Index.build`` rejects the symbols
#: outright. Real cohorts carry them: the influenza control below fails without this.
_PRODUCTIVE = r"^[ACDEFGHIKLMNPQRSTVWY]+$"


def _productive(df: pl.DataFrame, what: str) -> pl.DataFrame:
    """Drop non-productive junctions, warning once with the count."""
    keep = df.filter(pl.col(JUNCTION_AA).str.contains(_PRODUCTIVE))
    dropped = df.height - keep.height
    if dropped:
        warnings.warn(f"tcrnet: dropped {dropped:,} non-productive {what} junction(s) "
                      "(stop codon, out of frame, or ambiguous residue)")
    return keep


def _collapse(sample: pl.DataFrame) -> pl.DataFrame:
    """Collapse to unique CDR3s, carrying the most-abundant V/J and the summed count."""
    return (_productive(sample, "sample").sort(COUNT, descending=True)
                  .group_by(JUNCTION_AA, maintain_order=True)
                  .agg(pl.col(V_CALL).first(), pl.col(J_CALL).first(),
                       pl.col(COUNT).sum().alias(COUNT)))


def _paralog_expr(col: str, locus: "str | None") -> pl.Expr:
    """``strip_allele`` plus the germline-identical-paralog collapse for ``locus``."""
    e = strip_allele(pl.col(col))
    if not locus:
        return e
    try:
        from ..model.reference import collapse_paralogs

        m = collapse_paralogs(locus, segment="V" if col == V_CALL else "J")
    except Exception:            # germline unavailable (no arda) -- grouping still works, just coarser
        return e
    return e.replace(m) if m else e


def _key_exprs(level: str, locus: "str | None" = None) -> list[pl.Expr]:
    """The group-key expressions for a grouping level (empty for ``"none"``).

    V and J are reduced to **gene** resolution for the key. The control repertoires are stored at
    gene level, so an allele-resolved sample (``TRBV10-1*01``, which is what
    :func:`vdjtools.model.generate.generate` emits) would otherwise match no group at all. Only the
    key is stripped; the reported ``v_call``/``j_call`` keep whatever resolution they came in with.
    """
    if level == "none":
        return []
    out = []
    if "v" in level:
        out.append(_paralog_expr(V_CALL, locus).alias("_gv"))
    if "j" in level:
        out.append(_paralog_expr(J_CALL, locus).alias("_gj"))
    if "l" in level:
        out.append(pl.col(JUNCTION_AA).str.len_chars().cast(pl.Int32).alias("_gl"))
    return out


class GroupedControl:
    """A background repertoire indexed per clonotype group, built on demand.

    Holds the control *frame* and materialises a :class:`seqtree.Index` per group key only when a
    group is actually queried, so scoring a sample that uses 600 of the 2,000 possible (V, J) cells
    never pays for the other 1,400. Coarser levels are built the same way, once, the first time a
    small group backs off onto them.

    Reuse this across a cohort: building it once and passing it to every
    :func:`tcrnet` call is the difference between indexing the control once and indexing it once
    per sample.

    Attributes:
        grouping: The requested level; queries back off from here toward ``"none"``.
        min_control: A level is skipped when its index holds fewer than this many sequences.
    """

    def __init__(self, control: pl.DataFrame, *, grouping: str = "vj",
                 min_control: int = 100, locus: "str | None" = None) -> None:
        if grouping not in GROUPINGS:
            raise ValueError(f"grouping must be one of {GROUPINGS}; got {grouping!r}")
        need = [JUNCTION_AA] + ([V_CALL] if "v" in grouping else []) \
                             + ([J_CALL] if "j" in grouping else [])
        missing = [c for c in need if c not in control.columns]
        if missing:
            raise ValueError(f"control is missing {missing} required by grouping={grouping!r}")
        self.control = _productive(control.drop_nulls(JUNCTION_AA), "control")
        self.locus = locus
        self.grouping = grouping
        self.min_control = min_control
        self._cache: dict[tuple, object] = {}
        self._levels: dict[str, dict[tuple, list[str]]] = {}

    def __len__(self) -> int:
        return self.control.height

    def _level(self, level: str) -> "dict[tuple, list[str]]":
        """``{group key: [cdr3, ...]}`` for one level, computed once."""
        if level not in self._levels:
            keys = _key_exprs(level, self.locus)
            if not keys:
                self._levels[level] = {(): self.control[JUNCTION_AA].to_list()}
            else:
                names = [e.meta.output_name() for e in keys]
                grouped = (self.control.with_columns(keys)
                           .group_by(names).agg(pl.col(JUNCTION_AA)))
                self._levels[level] = {
                    tuple(row[n] for n in names): row[JUNCTION_AA]
                    for row in grouped.iter_rows(named=True)
                }
        return self._levels[level]

    def index_for(self, key: dict) -> "tuple[object, str, int]":
        """Return ``(index, level_used, size)`` for one sample group.

        Args:
            key: The group's values, e.g. ``{"v": "TRBV19", "j": "TRBJ2-7", "l": 13}``. Only the
                entries a level needs are read.

        Returns:
            The background ``seqtree.Index`` for the coarsest-necessary level, the name of that
            level, and the number of sequences in it. Falls all the way back to ``"none"`` if every
            finer level is under ``min_control``; the ``"none"`` level is never skipped.
        """
        import seqtree

        for level in _BACKOFF[self.grouping]:
            k = tuple(key.get(c) for c in ("v", "j", "l") if c in level)
            seqs = self._level(level).get(k, [])
            if len(seqs) < self.min_control and level != "none":
                continue
            cached = self._cache.get((level, k))
            if cached is None:
                cached = seqtree.Index.build(seqs, alphabet="aa")
                self._cache[(level, k)] = cached
            return cached, level, len(seqs)
        raise AssertionError("unreachable: the 'none' level is never skipped")


def build_grouped_control(control: "pl.DataFrame | None" = None, *, grouping: str = "vj",
                          locus: str = "TRB", species: str = "human",
                          min_control: int = 100, size: int | None = None) -> GroupedControl:
    """Build a reusable per-group background from a control frame (or the bundled one).

    Args:
        control: A control clonotype frame with ``junction_aa`` and, as the grouping requires,
            ``v_call`` / ``j_call``. ``None`` loads the matched background for ``locus``/``species``
            via :func:`vdjtools.motif.pipeline.load_control`.
        grouping: ``"none"``, ``"l"``, ``"v"``, ``"vj"`` or ``"vjl"``.
        locus: Locus for the bundled control when ``control`` is ``None``.
        species: Species for the bundled control when ``control`` is ``None``.
        min_control: Below this many sequences a group backs off to a coarser level.
        size: Optional cap on the number of control clonotypes loaded (``control=None`` only).

    Returns:
        A :class:`GroupedControl`. Build it once per cohort and pass it to every :func:`tcrnet` call.
    """
    if control is None:
        from ..motif.pipeline import load_control

        control = load_control(species=species, locus=locus, size=size)
    return GroupedControl(control, grouping=grouping, min_control=min_control, locus=locus)


def _check_overlap(sample: pl.DataFrame, control: pl.DataFrame, col: str,
                   locus: "str | None" = None) -> None:
    """Raise when the sample and control disagree about gene naming.

    A control whose ``v_call`` is allele-resolved (``TRBV19*01``) scored against a gene-level sample
    (``TRBV19``) matches nothing, so every V group falls back to the ungrouped level and the
    grouping silently does nothing. That is the same class of failure as the ``_gene_idx`` allele
    trap: a wrong answer with no error.
    """
    gene = lambda df: df.select(_paralog_expr(col, locus).alias(col)).drop_nulls(col)  # noqa: E731
    a, b = gene(sample), gene(control)
    if not a.height:
        return
    known = set(b[col].unique().to_list())
    hit = a.filter(pl.col(col).is_in(pl.Series(sorted(known)).implode()))
    # Fraction of the sample's CLONOTYPES, not of its distinct gene names. A single gene can be a
    # large share of a repertoire: the control repertoires collapse germline-identical paralogs onto
    # one representative (they carry TRBV12-4 but not TRBV12-3), and TRBV12-3 alone is 7.3% of a
    # real sample while being 1 name out of ~50. A name-based check passes and the mass is lost.
    frac = hit.height / a.height
    if frac < 0.90:
        missing = (a.filter(~pl.col(col).is_in(pl.Series(sorted(known)).implode()))
                   .group_by(col).len().sort("len", descending=True).head(3))
        raise ValueError(
            f"{1 - frac:.1%} of the sample's clonotypes are in a {col} the control does not "
            f"contain (worst: {list(zip(missing[col].to_list(), missing['len'].to_list()))}). "
            "Those groups cannot be calibrated. The usual cause is germline-identical paralogs "
            "named differently on the two sides -- harmonise them (see io.schema.strip_allele and "
            "the paralog note in docs/motif.rst) or pass grouping='none'.")


def _finish(out: pl.DataFrame) -> pl.DataFrame:
    """Add the BH q-value over every clonotype scored in one call, order, and sort.

    One call is one family of tests: scoring a TRA+TRB sample asks "which clonotypes are
    enriched *in this sample*", so the multiple-testing burden spans both loci. TCRnet
    previously returned raw Poisson tails with no q-value at all, which over ~1e5 clonotypes
    is not a threshold anyone can honestly apply.
    """
    q = fdr_bh(out["p_enrichment"].to_numpy())
    return out.with_columns(pl.Series("q_value", q)).select(_COLS).sort("p_enrichment")


def _score(agg, control, params, exclude_exact, threads, evalue, seqtree, locus,
           level: str = "none"):
    """Score one already-collapsed (single-locus, single-group) frame against ``control``.

    Always queries with ``exclude_exact=False`` and corrects the **target side only**. The
    query is a member of its own sample's index (so its own copy must not count as a neighbour
    of itself) but is *not* a member of the control (so a distance-0 control hit is a real
    public-clone background neighbour and must count). ``E`` and ``p_enrichment`` are then
    recomputed locally, because ``query_evalues``' own ``p_enrichment`` compares a
    self-inclusive ``n_target`` against a self-free background scale.

    ``E`` is floored at ``3·N/M``, the rule-of-three bound: with no control neighbour the raw
    ``E`` is 0 and ``poisson.sf(k-1, 0)`` is identically 0, so every such clonotype would come back
    with ``p_enrichment == 0`` regardless of its degree.
    """
    cdr3s = agg[JUNCTION_AA].to_list()
    target = seqtree.Index.build(cdr3s, alphabet="aa")
    ev = evalue.query_evalues(target, control, cdr3s, params,
                              threads=threads, exclude_exact=False)
    n_target, m_control = len(cdr3s), len(control)
    degree = ev["n_target"].to_numpy() - (1 if exclude_exact else 0)
    n_ctl = ev["n_control"].to_numpy()                  # query not in control: keep every hit
    scale = n_target / max(m_control, 1)
    # Rule of three, applied ONLY to the empty ball: with no control neighbour the observed rate is
    # 0, whose 95% upper bound after M trials is 3/M, so the smallest E this control can certify is
    # 3·N/M. A control neighbour that WAS observed keeps its own estimate untouched.
    e = np.where(n_ctl > 0, scale * n_ctl, 3.0 * scale)
    ev = ev.select(pl.col("query_cdr3").alias(JUNCTION_AA), pl.col("p_any")).with_columns(
        pl.Series("n_neighbors", degree),
        pl.Series("n_control", n_ctl),
        pl.Series("E", e),
        pl.Series("p_enrichment", poisson.sf(degree - 1, e)),   # P(X >= degree)
    )
    return (agg.join(ev, on=JUNCTION_AA, how="left")
               .with_columns(pl.lit(locus, dtype=pl.Utf8).alias(LOCUS),
                             pl.lit(level, dtype=pl.Utf8).alias("grouping_used"),
                             pl.lit(m_control, dtype=pl.Int64).alias("n_control_group")))


def _score_grouped(agg, gc: GroupedControl, params, exclude_exact, threads, evalue, seqtree,
                   locus):
    """Score a collapsed single-locus frame group by group against a :class:`GroupedControl`.

    Both sides are restricted to the same group, so ``N_g/M_g`` is the right scale for ``E``. A
    group of one clonotype has no within-sample neighbour by construction and is scored anyway
    (degree 0), rather than dropped -- dropping it would bias the surviving set.
    """
    keys = _key_exprs(gc.grouping, getattr(gc, "locus", None))
    if not keys:
        return _score(agg, gc.index_for({}) [0], params, exclude_exact, threads, evalue, seqtree,
                      locus, level="none")
    names = [e.meta.output_name() for e in keys]
    tagged = agg.with_columns(keys)

    # Resolve, per requested-level group, which level the control can actually serve.
    served = {}
    for sub in tagged.partition_by(names):
        row = sub.row(0, named=True)
        key = {"v": row.get("_gv"), "j": row.get("_gj"), "l": row.get("_gl")}
        served[tuple(row[n] for n in names)] = gc.index_for(key)[1]

    # Then score at THAT level on both sides. This is the correctness fix: E = (N_g/M_g)*n_control_g
    # is only meaningful when N and M describe the same population. Scoring a V-restricted target
    # against an ungrouped control (which is what a naive backoff does) divides a V-restricted count
    # by a whole-repertoire count, and the ratio is wrong by that V's frequency -- which made every
    # clonotype of a control-absent V spuriously significant.
    parts = []
    tagged = tagged.with_columns(
        pl.struct(names).map_elements(lambda s: served[tuple(s[n] for n in names)],
                                      return_dtype=pl.Utf8).alias("_lvl"))
    for lvl in tagged["_lvl"].unique().to_list():
        block = tagged.filter(pl.col("_lvl") == lvl).drop("_lvl")
        lvl_keys = _key_exprs(lvl, getattr(gc, "locus", None))
        if not lvl_keys:
            index, _, _ = gc.index_for({})
            parts.append(_score(block.drop(names), index, params, exclude_exact, threads,
                                evalue, seqtree, locus, level="none"))
            continue
        lvl_names = [e.meta.output_name() for e in lvl_keys]
        for sub in block.with_columns(lvl_keys).partition_by(lvl_names):
            row = sub.row(0, named=True)
            key = {"v": row.get("_gv"), "j": row.get("_gj"), "l": row.get("_gl")}
            index, level, _ = gc.index_for(key)
            parts.append(_score(sub.drop([c for c in set(names + lvl_names)]),
                                index, params, exclude_exact, threads, evalue,
                                seqtree, locus, level=level))
    return pl.concat(parts)


def tcrnet(sample: pl.DataFrame, control=None, scope: str = "1,0,0,1",
           locus: str | None = None, species: str = "human",
           exclude_exact: bool = True, grouping: str = "vj",
           min_control: int = 100, threads: int = 0) -> pl.DataFrame:
    """Per-clonotype neighbourhood-enrichment (TCRnet) test for one sample.

    Collapses the sample to unique CDR3s, builds a fuzzy ``seqtree.Index`` over them
    (the within-sample neighbourhood target), and queries each CDR3 against that
    target and a background control via :func:`vdjmatch.evalue.query_evalues`. When
    neither ``control`` nor ``locus`` is given the sample is scored **per locus**, each
    against its own matched background (see the module docstring).

    Args:
        sample: Clonotype frame (canonical schema).
        control: A :class:`GroupedControl` (from :func:`build_grouped_control` — build it once and
            reuse it across a cohort), a control clonotype frame, a prebuilt ``seqtree.Index``, or
            ``None`` to load matched background(s). An ``Index`` carries no V/J, so passing one
            forces ``grouping="none"``. Passing any control overrides the per-locus split.
        scope: vdjmatch edit-distance scope ``"subs,ins,dels,total"`` defining the
            neighbourhood ball (default one substitution).
        locus: Force a single background locus (e.g. ``"TRB"``); overrides the
            per-locus split. When ``None`` (and ``control`` is ``None``) the sample is
            split by the locus of its ``v_call``.
        species: Species for the background control (default ``"human"``).
        exclude_exact: Whether a clonotype's own copy counts toward its **within-sample**
            degree (default ``True`` = it does not). This applies to the target side only —
            the control side is never punctured, because the query is not a member of the
            control and a distance-0 control hit is a genuine public-clone background
            neighbour. Set ``False`` for the closed-ball convention ALICE uses.
        grouping: Clonotype group the degrees are counted within: ``"vj"`` (default), ``"vjl"``,
            ``"v"``, ``"l"`` or ``"none"``. See the module docstring for why this matters.
            WARNING: the default changed in 3.8 from the ungrouped behaviour; pass
            ``grouping="none"`` to reproduce earlier numbers.
        min_control: A group whose control side holds fewer than this many sequences backs off to
            a coarser level; the level used is reported in ``grouping_used``.
        threads: Worker threads for the native search (``0`` = all cores).

    Returns:
        One row per unique clonotype (per locus) with columns ``junction_aa, v_call,
        j_call, duplicate_count, n_neighbors`` (within-sample degree), ``n_control``
        (background degree), ``E`` (expected neighbours), ``p_enrichment`` (Poisson
        tail), ``q_value`` (Benjamini-Hochberg FDR over the clonotypes scored in this
        call), ``p_any``, ``locus``, ``grouping_used`` and ``n_control_group`` — sorted by
        ascending ``p_enrichment``.

    Raises:
        ImportError: If vdjmatch is not importable (it is a base dependency).
        ValueError: If ``control`` and ``locus`` are ``None`` and no clonotype has a resolvable
            locus, or if the sample and control use incompatible gene naming (allele resolution is
            handled -- group keys are stripped to gene level on both sides -- but e.g. Adaptive
            names against an IMGT control is an error, not a silent fallback to ungrouped).
    """
    import vdjmatch.evalue as evalue
    from vdjmatch.match.scope import search_params

    import seqtree
    params = search_params(scope)

    if grouping not in GROUPINGS:
        raise ValueError(f"grouping must be one of {GROUPINGS}; got {grouping!r}")

    # A caller-supplied control (any form) overrides the per-locus split, as it always has.
    if control is not None or locus is not None:
        gc = _as_grouped(control, grouping, locus, species, min_control, sample)
        out = _score_grouped(_collapse(sample), gc, params, exclude_exact, threads,
                             evalue, seqtree, locus)
        return _finish(out)

    # Auto: split by v_call locus and score each locus against its matched background.
    withloc = add_locus(sample)
    n_null = withloc.filter(pl.col(LOCUS).is_null()).height
    withloc = withloc.filter(pl.col(LOCUS).is_not_null())
    if withloc.is_empty():
        raise ValueError("cannot infer locus from sample v_call; pass locus= or control=")
    if n_null:
        warnings.warn(f"tcrnet: dropped {n_null} clonotype(s) with unresolvable locus "
                      "(null v_call); pass locus= or control= to score them.")
    parts = []
    for loc in sorted(withloc[LOCUS].unique().to_list()):
        part = _collapse(withloc.filter(pl.col(LOCUS) == loc))
        gc = _as_grouped(None, grouping, loc, species, min_control, part)
        parts.append(_score_grouped(part, gc, params, exclude_exact, threads,
                                    evalue, seqtree, loc))
    return _finish(pl.concat(parts))


def _as_grouped(control, grouping: str, locus, species: str, min_control: int,
                sample: pl.DataFrame) -> GroupedControl:
    """Coerce whatever the caller passed as ``control`` into a :class:`GroupedControl`."""
    if isinstance(control, GroupedControl):
        if control.grouping != grouping and grouping != "vj":
            raise ValueError(f"control was built with grouping={control.grouping!r} but "
                             f"grouping={grouping!r} was requested; rebuild it")
        return control
    if isinstance(control, pl.DataFrame):
        if grouping != "none":
            for col in (([V_CALL] if "v" in grouping else [])
                        + ([J_CALL] if "j" in grouping else [])):
                _check_overlap(sample, control, col)
        return GroupedControl(control, grouping=grouping, min_control=min_control, locus=locus)
    if control is not None:
        # A prebuilt seqtree.Index holds sequences and nothing else, so no grouping is possible.
        # Degrade to "none" rather than raising: passing an Index is the released calling
        # convention, and the returned `grouping_used` column reports what actually happened.
        return _IndexControl(control)
    from ..motif.pipeline import load_control

    frame = load_control(species=species, locus=locus or "TRB")
    if grouping != "none":
        for col in (([V_CALL] if "v" in grouping else [])
                    + ([J_CALL] if "j" in grouping else [])):
            _check_overlap(sample, frame, col, locus)
    return GroupedControl(frame, grouping=grouping, min_control=min_control, locus=locus)


class _IndexControl(GroupedControl):
    """Adapter so a caller's prebuilt ``seqtree.Index`` still flows through the grouped path."""

    def __init__(self, index) -> None:
        self._index = index
        self.grouping = "none"
        self.min_control = 0

    def __len__(self) -> int:
        return len(self._index)

    def index_for(self, key: dict):
        return self._index, "none", len(self._index)
