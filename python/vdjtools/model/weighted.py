"""Weighted-emission Pgen — the smeared entry point hypermutated junctions must use.

:func:`~vdjtools.model.pgen.pgen_nt` asks for one exact nucleotide junction. A somatically
hypermutated B-cell junction is not the junction the recombination machinery produced, so scoring
it with ``pgen_nt`` asks the model for the probability of generating a sequence it never
generated. That is the third instance of the silent-zero shape this package has already shipped
twice (``TRBJ2-7*02`` and ``TRBV4-3*02``): the answer comes back finite, plausible and wrong, or
exactly 0 with no error.

:func:`pgen_weighted` is the form that is safe to use. Instead of one junction it takes a
junction-length-by-4 matrix ``W`` of per-position, per-base emission weights and returns

.. math:: \\sum_b P_\\mathrm{gen}(b) \\prod_q W[q, b_q]

over every junction ``b`` of that length the model can generate. With ``W`` one-hot this is
``pgen_nt`` exactly; with ``W[q, b] = P(\\text{observed } s_q \\mid \\text{ancestral } b)`` under a
substitution model it is the marginal over ancestral junctions that clonal inference needs, and no
single ancestor has to be guessed first.

Cost is unchanged: ``W`` enters a template segment as a prefix product over that allele's own
bases, and each insertion step as one extra multiply beside the dinucleotide factor already there.
"""
from __future__ import annotations

import numpy as np

__all__ = ["pgen_weighted", "pgen_weighted_batch", "substitution_weights", "BASES"]

#: Base order of a weight matrix's columns.
BASES = "ACGT"

#: Each base's transition partner: A<->G and C<->T. Named for the relation, not for purines
#: -- it covers the pyrimidines too, and reading it as a purine map is how a transversion
#: gets scored as a transition.
_TRANSITION_OF = {0: 2, 2: 0, 1: 3, 3: 1}


def _k80_parts(distance, kappa: float):
    """``(same, transition, transversion)`` probabilities of a K80 step over ``distance``.

    ``distance`` is in expected substitutions per site and may be an array, in which case each
    part has its shape.
    """
    if kappa <= 0.0:
        raise ValueError("kappa must be positive")
    scale = np.asarray(distance, dtype=np.float64) / (kappa + 2.0)
    e1 = np.exp(-4.0 * scale)
    e2 = np.exp(-2.0 * scale * (kappa + 1.0))
    return 0.25 + 0.25 * e1 + 0.5 * e2, 0.25 + 0.25 * e1 - 0.5 * e2, 0.25 - 0.25 * e1


def substitution_weights(junction_nt: str, distance: float, kappa: float) -> np.ndarray:
    """Emission weights ``P(observed | ancestral)`` for one observed junction.

    Kimura two-parameter substitution over ``distance`` expected substitutions per site, with
    ``kappa`` the transition/transversion rate ratio (``kappa=1`` is Jukes-Cantor). It has no
    default, because hypermutation is transition-biased and 1.0 is a claim that it is not:
    :func:`vdjtools.lineage.estimate_kappa` measures it.

    The returned array is ``(len(junction_nt), 4)``, row ``q`` giving the probability of observing
    ``junction_nt[q]`` from each ancestral base in :data:`BASES` order. Read a row as a likelihood
    over ancestors, not as a distribution over them -- K80 with uniform base frequencies happens
    to be doubly stochastic, so the row sums to 1, but nothing downstream relies on that.

    An ambiguous or non-ACGT character is a flat row: that position carries no evidence, which is
    the right answer rather than a refusal.
    """
    if distance < 0.0:
        raise ValueError("distance must be non-negative")
    same, transition, transversion = _k80_parts(distance, kappa)

    out = np.full((len(junction_nt), 4), transversion, dtype=np.float64)
    for q, c in enumerate(junction_nt.upper()):
        obs = BASES.find(c)
        if obs < 0:
            out[q, :] = 1.0  # unread position: every ancestor equally consistent
            continue
        out[q, obs] = same
        out[q, _TRANSITION_OF[obs]] = transition
    return out


def _flatten(weights, length_hint: str = "weights") -> list[float]:
    arr = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    if arr.ndim == 1:
        if arr.size % 4:
            raise ValueError(f"{length_hint} must be junction-length by 4")
        arr = arr.reshape(-1, 4)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"{length_hint} must have shape (junction length, 4)")
    if arr.shape[0] % 3:
        raise ValueError(
            f"{length_hint} covers {arr.shape[0]} nucleotides, which is not in frame; "
            "a junction is a whole number of codons"
        )
    return arr.ravel().tolist()


def pgen_weighted(
    model,
    weights,
    v: str | None = None,
    j: str | None = None,
    *,
    stop_free: bool = True,
) -> float:
    """Total generation probability of every junction, weighted by ``weights``.

    ``weights`` is ``(junction length, 4)`` in :data:`BASES` column order, finite and
    non-negative; :func:`substitution_weights` builds one from an observed junction. ``v`` / ``j``
    are allele names as elsewhere in :mod:`vdjtools.model` — ``None`` marginalizes over all of
    them, and a gene-level name raises rather than silently marginalizing.

    ``stop_free`` keeps OLGA's ``X`` convention that the ancestral junction carries no stop codon.
    Pass ``False`` to sum over every reading of the junction, which is what makes a one-hot
    ``weights`` reproduce :func:`~vdjtools.model.pgen.pgen_nt` for an arbitrary in-frame junction.
    """
    from .._core import pgen_weighted as _pgen_weighted
    from .native import _gene_idx, pack

    pm, vi, ji = pack(model)
    return _pgen_weighted(
        pm, _flatten(weights), _gene_idx(vi, v, "V"), _gene_idx(ji, j, "J"), stop_free
    )


def pgen_weighted_batch(
    model,
    weights,
    v_calls=None,
    j_calls=None,
    *,
    stop_free: bool = True,
    threads: int = 0,
) -> list[float]:
    """Batch :func:`pgen_weighted`, parallelized across queries.

    ``weights`` is one ``(junction length, 4)`` matrix per query; the junctions need not share a
    length. The result is bitwise-identical to the serial loop at any ``threads``.
    """
    from .._core import pgen_weighted_batch as _batch
    from .native import _gene_idx, pack

    pm, vi, ji = pack(model)
    mats = [_flatten(w, f"weights[{i}]") for i, w in enumerate(weights)]
    vs = [_gene_idx(vi, c, "V") for c in v_calls] if v_calls is not None else []
    js = [_gene_idx(ji, c, "J") for c in j_calls] if j_calls is not None else []
    if (vs and len(vs) != len(mats)) or (js and len(js) != len(mats)):
        raise ValueError("weights and gene-call lengths must match")
    return _batch(pm, mats, vs, js, stop_free, threads)
