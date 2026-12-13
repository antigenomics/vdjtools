"""TCRnet neighbourhood-enrichment (convergence) test — using seqtree.

The classic TCRnet / ``CalcDegreeStats`` analysis asks, for every clonotype in a
sample, whether it has *more* close CDR3 neighbours than a background/generative
process would produce — the signature of antigen-driven convergent selection. The
legacy tool counted a clonotype's within-sample degree and compared it to a control
sample's degree under a grouping (V/VJ/VJL) that bounded the comparison scope.

This reimplements it on a **finite-sample, control-calibrated footing** by delegating
to :func:`seqtree.evalue.evalues` (the ``seqtree`` E-value engine):

- **target** = a fuzzy ``seqtree.Index`` over the *sample's own* unique CDR3s — so a
  clonotype's neighbour count is its within-sample degree;
- **control** = a matched background repertoire (:func:`load_background`);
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

Scope note: the legacy default was ``s,id,t = 1,0,1`` (one substitution, no indels,
one total edit), i.e. ``"1,0,0,1"`` — the default here.
"""
from __future__ import annotations

from vdjtools.cores import kernel_threads

import warnings

import polars as pl
from scipy.stats import poisson

from ..biomarker.stats import fdr_bh
from ..io.schema import JUNCTION_AA, COUNT, J_CALL, LOCUS, V_CALL, add_locus
from ._junctions import edit_search_params

_COLS = [JUNCTION_AA, V_CALL, J_CALL, COUNT, "n_neighbors", "n_control", "E",
         "p_enrichment", "q_value", "p_any", LOCUS]


def _collapse(sample: pl.DataFrame) -> pl.DataFrame:
    """Collapse to unique CDR3s, carrying the most-abundant V/J and the summed count."""
    return (sample.sort(COUNT, descending=True)
                  .group_by(JUNCTION_AA, maintain_order=True)
                  .agg(pl.col(V_CALL).first(), pl.col(J_CALL).first(),
                       pl.col(COUNT).sum().alias(COUNT)))


def _finish(out: pl.DataFrame) -> pl.DataFrame:
    """Add the BH q-value over every clonotype scored in one call, order, and sort.

    One call is one family of tests: scoring a TRA+TRB sample asks "which clonotypes are
    enriched *in this sample*", so the multiple-testing burden spans both loci. TCRnet
    previously returned raw Poisson tails with no q-value at all, which over ~1e5 clonotypes
    is not a threshold anyone can honestly apply.
    """
    q = fdr_bh(out["p_enrichment"].to_numpy())
    return out.with_columns(pl.Series("q_value", q)).select(_COLS).sort("p_enrichment")


# query locus -> seqtree control name (bundled human_trb_aa; others via HuggingFace)
_CONTROL = {
    "human:TRB": "human_trb_aa",
    "human:TRA": "human_tra_aa",
    "mouse:TRB": "mouse_trb_aa",
    "mouse:TRA": "mouse_tra_aa",
}


def _organism(species: str) -> str:
    aliases = {
        "human": "human",
        "homosapiens": "human",
        "homo sapiens": "human",
        "mouse": "mouse",
        "musmusculus": "mouse",
        "mus musculus": "mouse",
    }
    organism = aliases.get(str(species).strip().lower())
    if organism is None:
        raise ValueError(f"no control for species={species!r}")
    return organism


def load_background(
    locus: str = "TRB",
    species: str = "human",
    size: int | None = None,
    cache_dir: str | None = None,
):
    """Load a deduplicated background repertoire ``Index`` for the given locus/species.

    Bundled: human TRB. Others (human TRA, mouse TRA/TRB) download via ``seqtree[control]``.
    """
    from seqtree.control import load_control

    organism = _organism(species)
    name = _CONTROL.get(f"{organism}:{locus}")
    if name is None:
        raise ValueError(f"no control for locus={locus!r} species={species!r}")
    return load_control(name, size=size, cache_dir=cache_dir)


def _score(agg, control, params, exclude_exact, threads, locus):
    """Score one already-collapsed (single-locus) frame against ``control``.

    Always queries with ``exclude_exact=False`` and corrects the **target side only**. The
    query is a member of its own sample's index (so its own copy must not count as a neighbour
    of itself) but is *not* a member of the control (so a distance-0 control hit is a real
    public-clone background neighbour and must count). ``E`` and ``p_enrichment`` are then
    recomputed locally, because ``evalues``' own ``p_enrichment`` compares a
    self-inclusive ``n_target`` against a self-free background scale.
    """
    from seqtree import Index
    from seqtree.evalue import evalues

    cdr3s = agg[JUNCTION_AA].to_list()
    target = Index.build(cdr3s, alphabet="aa")
    rows = evalues(target, control, cdr3s, params, threads=kernel_threads(threads))
    n_target, m_control = len(cdr3s), len(control)
    ev = pl.DataFrame(rows, schema={"n_target": pl.Int64, "n_control": pl.Int64, "p_any": pl.Float64})
    degree = ev["n_target"].to_numpy() - (1 if exclude_exact else 0)
    n_ctl = ev["n_control"].to_numpy()
    # Query membership in the sample removes one target hit. Keep every control hit.
    e = (n_target / max(m_control, 1)) * n_ctl
    ev = ev.select("p_any").with_columns(
        pl.Series(JUNCTION_AA, cdr3s, dtype=pl.String),
        pl.Series("n_neighbors", degree),
        pl.Series("n_control", n_ctl),
        pl.Series("E", e),
        pl.Series("p_enrichment", poisson.sf(degree - 1, e)),   # P(X >= degree)
    )
    return (agg.join(ev, on=JUNCTION_AA, how="left")
               .with_columns(pl.lit(locus, dtype=pl.Utf8).alias(LOCUS)))


def tcrnet(sample: pl.DataFrame, control=None, scope: str = "1,0,0,1",
           locus: str | None = None, species: str = "human",
           exclude_exact: bool = True, threads: int = 0, *, mode: str = "empirical",
           source: str = "isalgo", selection_q: float | None = None,
           legacy: bool = False, selection_profile=None) -> pl.DataFrame:
    """Per-clonotype neighbourhood-enrichment (TCRnet) test for one sample.

    Collapses the sample to unique CDR3s, builds a fuzzy ``seqtree.Index`` over them
    (the within-sample neighbourhood target), and queries each CDR3 against that
    target and a background control via :func:`seqtree.evalue.evalues`. When
    neither ``control`` nor ``locus`` is given the sample is scored **per locus**, each
    against its own matched background (see the module docstring).

    Args:
        sample: Clonotype frame (canonical schema).
        control: A prebuilt ``seqtree.Index`` background, or ``None`` to load matched
            background(s) via :func:`load_background`. Passing one overrides
            the per-locus split (every clonotype is scored against it).
        scope: edit-distance scope ``"subs,ins,dels,total"`` defining the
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
        threads: Worker threads for the native search (``0`` = all cores).
        mode: ``"empirical"`` uses the control repertoire. ``"alice"`` delegates
            to :func:`alice`, with its closed ball and minimum-count/degree defaults.
        source: Bundled recombination model source for ALICE mode.
        selection_q: Explicit ALICE multiplier; ``None`` uses model-specific calibration.
        selection_profile: Optional model-bound ALICE calibration report or JSON path.
        legacy: Historical ALICE exposure and 9.41 default. Model source stays explicit.

    Returns:
        One row per unique clonotype (per locus) with columns ``junction_aa, v_call,
        j_call, duplicate_count, n_neighbors`` (within-sample degree), ``n_control``
        (background degree), ``E`` (expected neighbours), ``p_enrichment`` (Poisson
        tail), ``q_value`` (Benjamini-Hochberg FDR over the clonotypes scored in this
        call), ``p_any``, and ``locus`` — sorted by ascending ``p_enrichment``.

    Raises:
        ValueError: If ``control`` and ``locus`` are ``None`` and no clonotype has a
            resolvable locus.
    """
    if mode not in {"empirical", "alice"}:
        raise ValueError('mode must be empirical or alice')
    if mode == "alice":
        if control is not None:
            raise ValueError('control is only supported by empirical TCRnet')
        from .alice import alice
        return alice(sample, locus=locus, organism=species, source=source, scope=scope,
                     selection_q=selection_q, threads=threads, legacy=legacy, selection_profile=selection_profile)
    if selection_q is not None or selection_profile is not None or legacy or source != "isalgo":
        raise ValueError('selection_q, selection_profile, source and legacy options require ALICE mode')
    params = edit_search_params(scope)

    # Explicit override: a single caller-provided (or forced-locus) background scores
    # every clonotype, regardless of its own locus.
    if control is not None or locus is not None:
        if control is None:
            control = load_background(locus=locus, species=species)
        out = _score(_collapse(sample), control, params, exclude_exact, threads, locus)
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
    parts = [
        _score(_collapse(withloc.filter(pl.col(LOCUS) == loc)),
               load_background(locus=loc, species=species),
               params, exclude_exact, threads, loc)
        for loc in sorted(withloc[LOCUS].unique().to_list())
    ]
    return _finish(pl.concat(parts))
