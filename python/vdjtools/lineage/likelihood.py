"""Clonal inference by likelihood ratio: does one ancestral junction explain both sequences?

Two sequences are clonally related when one recombination event produced both. The evidence for
that is a ratio of two marginal likelihoods over the ancestral junction ``a``, neither of which
guesses what ``a`` was:

.. math::

    \\Lambda(s_1, s_2) = \\frac{\\sum_a P_\\mathrm{gen}(a)\\,P(s_1 \\mid a, t_1)\\,P(s_2 \\mid a, t_2)}
                              {\\sum_a P_\\mathrm{gen}(a)\\,P(s_1 \\mid a, t_1)\\;
                               \\sum_a P_\\mathrm{gen}(a)\\,P(s_2 \\mid a, t_2)}

The numerator makes both sequences descend from one ancestor; the denominator lets each have its
own. Every term is :func:`~vdjtools.model.weighted.pgen_weighted` and nothing else: the joint is
that function applied to the **elementwise product** of the two sequences' emission matrices,
because ``prod_q W_1[q, a_q] W_2[q, a_q]`` is exactly the weight one shared ancestor earns.

Why this and not a distance. A junction threshold asks how far apart two sequences are; this asks
how surprising their agreement is under the model that generated them. Two sequences sharing a
junction the model makes readily are weak evidence, and the same agreement on a junction it makes
rarely is strong evidence -- a distance cannot tell those apart, and that is the whole reason a
fixed threshold loses recall as hypermutation rises.

The threshold is not fitted. Under the null :math:`E[\\Lambda] = 1`, so over the
:math:`N(N-1)/2` pairs of a repertoire, admitting a pair at
:math:`\\log \\Lambda > \\log\\frac{N(N-1)}{2} + \\log\\frac{1}{\\alpha}` bounds the expected
number of false links by :math:`\\alpha` by Markov's inequality. No prevalence is estimated and
nothing is calibrated on a benchmark -- see :func:`markov_threshold`.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from ..model.weighted import BASES, _PURINE

__all__ = [
    "SHARED_GRID",
    "clonal_log_lr",
    "templated_log_lr_pairs",
    "lr_families",
    "markov_threshold",
    "templated_log_lr",
    "junction_log_lr",
    "lr_pairs",
    "sequence_distances",
]


def markov_threshold(n_sequences: int, alpha: float = 0.05) -> float:
    """Natural-log :math:`\\Lambda` a pair must exceed, for at most ``alpha`` expected false links.

    Under the null the likelihood ratio has expectation 1, so Markov's inequality bounds the
    expected number of pairs above ``t`` by ``N(N-1)/(2 e^t)``. Setting that to ``alpha`` gives
    this threshold. It depends only on how many sequences were compared, which means it is a
    statement about the search, not about the cohort -- nothing here is fitted to data, and the
    bound holds whatever the true clonal structure is.
    """
    if n_sequences < 2:
        raise ValueError("a likelihood-ratio threshold needs at least two sequences to compare")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    return math.log(n_sequences * (n_sequences - 1) / 2.0) - math.log(alpha)


def sequence_distances(df: pl.DataFrame) -> pl.DataFrame:
    """Per-sequence V-region mutation frequency, as expected substitutions per site.

    One row per ``sequence_id`` with a ``distance`` column measured from that sequence's own
    alignment against its germline -- never a cohort constant standing in for a measurement, and
    never a default. A sequence with nothing callable gets a null, which the caller must handle;
    silently calling it zero would declare an unmutated sequence on no evidence.
    """
    from .mutations import profile

    tables = profile(df)
    opportunities = (
        tables["opportunities"].group_by("sequence_id").agg(pl.col("callable").sum())
    )
    mutations = tables["mutations"].group_by("sequence_id").len().rename({"len": "n_mutations"})
    return (
        opportunities.join(mutations, on="sequence_id", how="left")
        .with_columns(pl.col("n_mutations").fill_null(0))
        .with_columns(
            pl.when(pl.col("callable") > 0)
            .then(pl.col("n_mutations") / pl.col("callable"))
            .otherwise(None)
            .alias("distance")
        )
        .select("sequence_id", "n_mutations", "callable", "distance")
    )


def _weights(junctions, distances, kappa: float) -> list[np.ndarray]:
    from ..model.weighted import substitution_weights

    if len(junctions) != len(distances):
        raise ValueError("every junction needs its own distance")
    lengths = {len(j) for j in junctions}
    if len(lengths) != 1:
        raise ValueError(
            f"a shared ancestral junction needs one junction length; got {sorted(lengths)}. "
            "Bucket by length first, or use an indel-aware comparison."
        )
    out = []
    for junction, distance in zip(junctions, distances):
        if distance is None or not np.isfinite(distance):
            raise ValueError(
                "every sequence needs a measured distance; a null one has no admissible default"
            )
        out.append(substitution_weights(junction, float(distance), kappa))
    return out


def junction_log_lr(
    model,
    junction_a: str,
    junction_b: str,
    *,
    distance_a: float,
    distance_b: float,
    v: str | None = None,
    j: str | None = None,
    kappa: float = 1.0,
    stop_free: bool = True,
) -> float:
    """Natural log of the clonal-relatedness likelihood ratio for one pair of junctions.

    ``distance_a`` / ``distance_b`` are each sequence's own expected substitutions per site from
    the shared ancestor -- :func:`sequence_distances` measures them. ``v`` and ``j`` pin the
    ancestral recombination's gene calls; ``None`` marginalizes over all of them, which is the
    right choice when the two sequences disagree about their calls.

    Returns ``-inf`` when the model gives the pair no joint ancestor at all, which is a refusal
    to link rather than a small number.
    """
    from ..model.weighted import pgen_weighted

    weights = _weights([junction_a, junction_b], [distance_a, distance_b], kappa)
    joint = pgen_weighted(model, weights[0] * weights[1], v, j, stop_free=stop_free)
    marginals = [pgen_weighted(model, w, v, j, stop_free=stop_free) for w in weights]
    if joint <= 0.0:
        return -math.inf
    if min(marginals) <= 0.0:
        raise ValueError(
            "a pair with a positive joint ancestor cannot have a zero marginal; the model and "
            "the gene calls disagree about this junction"
        )
    return math.log(joint) - math.log(marginals[0]) - math.log(marginals[1])


def lr_pairs(
    model,
    junctions,
    distances,
    pairs,
    *,
    v: str | None = None,
    j: str | None = None,
    kappa: float = 1.0,
    stop_free: bool = True,
    threads: int = 0,
) -> np.ndarray:
    """Natural-log likelihood ratio for many pairs drawn from one equal-length bucket.

    ``pairs`` is a sequence of ``(i, k)`` index pairs into ``junctions``. The marginals are
    computed once per sequence and the joints once per pair, both through one batched call, so
    the cost is ``len(junctions) + len(pairs)`` weighted-Pgen evaluations rather than three per
    pair. The result is bitwise-identical to the per-pair loop at any ``threads``.
    """
    from ..model.weighted import pgen_weighted_batch

    weights = _weights(list(junctions), list(distances), kappa)
    index = [(int(a), int(b)) for a, b in pairs]
    marginals = np.asarray(
        pgen_weighted_batch(
            model, weights, None if v is None else [v] * len(weights),
            None if j is None else [j] * len(weights), stop_free=stop_free, threads=threads
        )
    )
    if not index:
        return np.empty(0, np.float64)
    joint_weights = [weights[a] * weights[b] for a, b in index]
    joints = np.asarray(
        pgen_weighted_batch(
            model, joint_weights, None if v is None else [v] * len(index),
            None if j is None else [j] * len(index), stop_free=stop_free, threads=threads
        )
    )
    with np.errstate(divide="ignore"):
        out = np.log(joints)
        for position, (a, b) in enumerate(index):
            out[position] -= math.log(marginals[a]) + math.log(marginals[b])
    return out


def lr_families(
    df: pl.DataFrame,
    model,
    *,
    key: str = "junction_nt",
    alpha: float = 0.05,
    bucket_by: tuple[str, ...] = ("v_call", "j_call"),
    distances: pl.DataFrame | None = None,
    screen: float = 0.5,
    kappa: float = 1.0,
    templated: bool | None = None,
    threads: int = 0,
    max_bucket: int = 20_000,
) -> pl.DataFrame:
    """Clonal families by likelihood ratio, with a threshold nobody fitted.

    Buckets on ``bucket_by`` plus junction length exactly as
    :func:`~vdjtools.lineage.families.clonal_families` does, scores every surviving within-bucket
    pair with :func:`junction_log_lr`, keeps the pairs above :func:`markov_threshold` for the
    whole frame, and takes connected components.

    ``screen`` is a declared admissible bound, not a decision rule: a pair differing in more than
    ``screen`` of its junction positions is never scored, because the likelihood ratio for such a
    pair is far below any threshold and scoring it would dominate the bill. It is recorded in the
    result's ``screen`` column so it travels with the numbers. Raising it costs time and can only
    add links; the default of half the junction is far above anything a real clone reaches.

    ``distances`` is the per-sequence table :func:`sequence_distances` returns. Omitted, it is
    measured from the frame's own alignments; a frame without them raises rather than standing a
    cohort constant in for the measurement.

    ``templated`` adds the V/J region's shared-mutation evidence (:func:`templated_log_lr`) to
    every scored pair. ``None`` uses it when the frame carries alignments and not otherwise,
    which is the right default because the two settings are not on the same scale -- the column
    ``templated`` records which was used. **Measured and not optional in practice**: on the
    published benchmark at simulated mutation frequency 0.20, the junction term alone scores
    precision 0.9991 and recall 0.3831. It never links wrongly; it stops linking, because a
    50-nt junction carrying ten substitutions is thin evidence while the 300-nt V region
    carrying sixty is not.

    Returns the input frame with ``clone_id``, ``n_pairs_scored``, ``log_lr_threshold``,
    ``screen`` and ``templated`` columns.
    """
    from .families import _bucket_frame, _bucket_keys, _components, _pair_rows

    if not 0.0 < screen <= 1.0:
        raise ValueError("screen is a fraction of the junction length, in (0, 1]")
    alignment = {"sequence_alignment", "germline_alignment"} <= set(df.columns)
    if templated is None:
        templated = alignment
    if templated and not alignment:
        raise ValueError(
            "the templated term needs sequence_alignment and germline_alignment columns; "
            "pass templated=False to score the junction alone and say so in the result"
        )
    frame = _bucket_frame(df, key, bucket_by)
    resolved_key = [c for c in frame.columns if c == key] or [key]
    key = resolved_key[0] if resolved_key[0] in frame.columns else key
    if distances is None:
        distances = sequence_distances(df)
    lookup = dict(zip(distances["sequence_id"], distances["distance"]))
    missing = [s for s in df["sequence_id"] if lookup.get(s) is None]
    if missing:
        raise ValueError(
            f"{len(missing)} sequences have no measured distance (e.g. {missing[0]!r}); "
            "a likelihood ratio has no admissible default for one"
        )
    threshold = markov_threshold(df.height, alpha)

    frame = frame.with_row_index("_row")
    labels = np.arange(frame.height)
    scored = 0
    edges_i: list[np.ndarray] = []
    edges_j: list[np.ndarray] = []
    for (_, bucket) in frame.group_by(_bucket_keys(bucket_by), maintain_order=True):
        if bucket.height < 2:
            continue
        if bucket.height > max_bucket:
            raise ValueError(
                f"bucket of {bucket.height} sequences exceeds max_bucket={max_bucket}; "
                "raise it deliberately, since the pair count is quadratic in this number"
            )
        junctions = bucket[key].to_list()
        rows = bucket["_row"].to_numpy()
        limit = int(screen * len(junctions[0]))
        ii, jj = _pair_rows(junctions, limit)
        if ii.size == 0:
            continue
        bucket_distances = [lookup[s] for s in bucket["sequence_id"]]
        index = list(zip(ii, jj))
        values = lr_pairs(
            model, junctions, bucket_distances, index, kappa=kappa, threads=threads,
        )
        if templated:
            values = values + templated_log_lr_pairs(
                bucket["germline_alignment"].to_list(),
                bucket["sequence_alignment"].to_list(),
                bucket_distances, index, kappa=kappa,
            )
        scored += int(ii.size)
        keep = values > threshold
        if keep.any():
            edges_i.append(rows[ii[keep]])
            edges_j.append(rows[jj[keep]])
    if edges_i:
        labels = _components(
            frame.height, np.concatenate(edges_i), np.concatenate(edges_j)
        )
    return df.with_columns(
        pl.Series("clone_id", labels),
        pl.lit(scored, dtype=pl.Int64).alias("n_pairs_scored"),
        pl.lit(threshold).alias("log_lr_threshold"),
        pl.lit(screen).alias("screen"),
        pl.lit(bool(templated)).alias("templated"),
    )


# ---- C-4: the templated region, where shared mutations live ---------------------------------

#: Quadrature points for the shared-branch integral, as midpoints of equal sub-intervals.
SHARED_GRID = 16


def _k80_parts(distance, kappa: float):
    """``(same, transition, transversion)`` probabilities of a K80 step over ``distance``.

    ``distance`` may be an array, in which case each part has its shape.
    """
    distance = np.asarray(distance, dtype=np.float64)
    scale = distance / (kappa + 2.0)
    e1 = np.exp(-4.0 * scale)
    e2 = np.exp(-2.0 * scale * (kappa + 1.0))
    return 0.25 + 0.25 * e1 + 0.5 * e2, 0.25 + 0.25 * e1 - 0.5 * e2, 0.25 - 0.25 * e1


def _step(distance, kappa: float) -> np.ndarray:
    """K80 transition matrices, shape ``distance.shape + (4, 4)``."""
    same, transition, transversion = _k80_parts(distance, kappa)
    out = np.empty(np.shape(distance) + (4, 4), dtype=np.float64)
    out[...] = transversion[..., None, None]
    for base in range(4):
        out[..., base, base] = same
        out[..., base, _PURINE[base]] = transition
    return out


def _encode(sequence: str) -> np.ndarray:
    codes = np.full(len(sequence), -1, dtype=np.int64)
    for position, base in enumerate(sequence.upper()):
        index = BASES.find(base)
        if index >= 0:
            codes[position] = index
    return codes


def templated_log_lr(
    germline: str,
    sequence_a: str,
    sequence_b: str,
    *,
    distance_a: float,
    distance_b: float,
    rates=None,
    kappa: float = 1.0,
    grid: int = SHARED_GRID,
) -> float:
    """Natural-log likelihood ratio contributed by the V/J-templated region.

    The junction carries no germline to compare against, so its evidence is the ancestral
    junction's own generation probability. The templated region is the opposite: the germline is
    known, and the evidence is **shared mutations** -- positions where both sequences departed
    from the same germline base in the same direction.

    Under the null the two sequences descend from the germline independently, over their own
    measured distances. Under the clonal model they descend through one shared ancestor whose
    own distance from germline, ``t0``, is integrated out uniformly over
    ``[0, min(distance_a, distance_b)]`` on a ``grid``-point midpoint rule. **Both halves are
    proper densities over the same data**, so the ratio keeps the null expectation of 1 that
    :func:`markov_threshold` rests on -- which a profile over ``t0``, taking its maximum, would
    not. At ``t0 = 0`` the two models coincide exactly, so a pair with no shared departure from
    germline earns nothing here, which is the correct answer rather than a small positive one.

    ``rates`` is an optional per-position rate multiplier -- the 5-mer targeting model's
    mutability, so that agreement at a hot position counts for less than agreement at a cold
    one. It scales every branch at that position, so it cannot change the ``t0 = 0`` identity.

    ``distance_a`` and ``distance_b`` are plug-in measurements, not integrated out. The Markov
    bound is exact in the ancestral junction and inherits their accuracy here; a distance badly
    wrong in both sequences at once moves this term.

    Positions where the germline or either sequence is unreadable contribute nothing.
    """
    if not len(germline) == len(sequence_a) == len(sequence_b):
        raise ValueError(
            "the germline and both sequences must be one alignment; got lengths "
            f"{len(germline)}, {len(sequence_a)}, {len(sequence_b)}"
        )
    for name, value in (("distance_a", distance_a), ("distance_b", distance_b)):
        if value is None or not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be a measured non-negative distance")
    if grid < 1:
        raise ValueError("grid must be a positive number of quadrature points")

    g, a, b = _encode(germline), _encode(sequence_a), _encode(sequence_b)
    keep = (g >= 0) & (a >= 0) & (b >= 0)
    if not keep.any():
        return 0.0
    g, a, b = g[keep], a[keep], b[keep]
    n = g.size
    if rates is None:
        rate = np.ones(n)
    else:
        rate = np.asarray(rates, dtype=np.float64)[keep]
        if rate.shape != (n,) or not np.all(np.isfinite(rate) & (rate > 0)):
            raise ValueError("rates must be one finite positive multiplier per aligned position")

    rows = np.arange(n)
    null = _step(distance_a * rate, kappa)[rows, g, a] * _step(distance_b * rate, kappa)[rows, g, b]
    if not np.all(null > 0.0):
        raise ValueError("a K80 step cannot have zero probability; check the distances")
    log_null = float(np.log(null).sum())

    ceiling = min(distance_a, distance_b)
    if ceiling <= 0.0:
        return 0.0
    shared = (np.arange(grid) + 0.5) * (ceiling / grid)
    log_alt = np.empty(grid)
    for point, t0 in enumerate(shared):
        root = _step(t0 * rate, kappa)[rows, g]                      # (n, 4), ancestor states
        left = _step((distance_a - t0) * rate, kappa)[rows, :, a]    # (n, 4)
        right = _step((distance_b - t0) * rate, kappa)[rows, :, b]
        joint = (root * left * right).sum(axis=1)
        log_alt[point] = -np.inf if np.any(joint <= 0.0) else float(np.log(joint).sum())
    best = log_alt.max()
    if not np.isfinite(best):
        return -math.inf
    # Uniform prior over the grid: the mean of the alternative's likelihood, in logs.
    marginal = best + math.log(float(np.exp(log_alt - best).mean()))
    return marginal - log_null


def clonal_log_lr(
    model,
    junction_a: str,
    junction_b: str,
    *,
    distance_a: float,
    distance_b: float,
    germline: str | None = None,
    templated_a: str | None = None,
    templated_b: str | None = None,
    rates=None,
    v: str | None = None,
    j: str | None = None,
    kappa: float = 1.0,
    stop_free: bool = True,
    grid: int = SHARED_GRID,
) -> float:
    """The whole clonal likelihood ratio: the junction's evidence plus the templated region's.

    The two halves are independent given the ancestor -- the junction is non-templated and the
    V/J region is templated, so no position enters both -- and a log likelihood ratio of
    independent parts is their sum. They carry different evidence and neither replaces the
    other: the junction says how surprising it is that one recombination made both, and the
    templated region says how surprising it is that both departed from germline the same way.

    Supply ``germline``, ``templated_a`` and ``templated_b`` as one alignment to include the
    second half. Without them the result is the junction term alone, which is a complete
    answer for a sequence set with no usable V alignment rather than a degraded one -- but say
    which you used, since the two are not on the same scale.
    """
    total = junction_log_lr(
        model, junction_a, junction_b, distance_a=distance_a, distance_b=distance_b,
        v=v, j=j, kappa=kappa, stop_free=stop_free,
    )
    supplied = [germline, templated_a, templated_b]
    if any(x is not None for x in supplied):
        if any(x is None for x in supplied):
            raise ValueError(
                "the templated term needs all three of germline, templated_a and templated_b; "
                "omit all three for the junction term alone"
            )
        total += templated_log_lr(
            germline, templated_a, templated_b, distance_a=distance_a,
            distance_b=distance_b, rates=rates, kappa=kappa, grid=grid,
        )
    return total


def templated_log_lr_pairs(
    germlines,
    sequences,
    distances,
    pairs,
    *,
    rates=None,
    kappa: float = 1.0,
    grid: int = SHARED_GRID,
    chunk: int = 2048,
) -> np.ndarray:
    """:func:`templated_log_lr` for many pairs drawn from one bucket, vectorized over pairs.

    Positions enter a pair only where **both germlines agree** and both sequences are readable.
    Two rows of a bucket can disagree about their germline -- an allele call flips on a few
    mutated reads -- and a position where they do is not evidence about a shared ancestor, it is
    evidence the annotation is unsure. Dropping it is the answer; picking one germline would
    manufacture mutations in whichever sequence was called against the other.

    Alignments are compared position by position over their common prefix, as IMGT numbering
    intends. Chunked over pairs so the working set never scales with the bucket.
    """
    codes = np.stack([_encode(s) for s in _padded(sequences)])
    germ = np.stack([_encode(s) for s in _padded(germlines)])
    distance = np.asarray(distances, dtype=np.float64)
    if np.any(~np.isfinite(distance)) or np.any(distance < 0.0):
        raise ValueError("every sequence needs a measured non-negative distance")
    width = codes.shape[1]
    rate = np.ones(width) if rates is None else np.asarray(rates, dtype=np.float64)
    if rate.shape != (width,) or not np.all(np.isfinite(rate) & (rate > 0)):
        raise ValueError("rates must be one finite positive multiplier per aligned position")
    index = np.asarray(list(pairs), dtype=np.int64).reshape(-1, 2)
    out = np.zeros(len(index))
    fractions = (np.arange(grid) + 0.5) / grid
    purine = np.array([_PURINE[b] for b in range(4)])

    for start in range(0, len(index), chunk):
        left_rows = index[start:start + chunk, 0]
        right_rows = index[start:start + chunk, 1]
        g = germ[left_rows]
        keep = (g == germ[right_rows]) & (g >= 0)
        sa, sb = codes[left_rows], codes[right_rows]
        keep &= (sa >= 0) & (sb >= 0)
        da = distance[left_rows][:, None] * rate[None, :]
        db = distance[right_rows][:, None] * rate[None, :]

        def parts(scaled):
            return _k80_parts(scaled, kappa)

        def pick(relation_same, relation_transition, triple):
            same, transition, transversion = triple
            return np.where(relation_same, same,
                            np.where(relation_transition, transition, transversion))

        null_a = pick(sa == g, sa == purine[np.clip(g, 0, 3)], parts(da))
        null_b = pick(sb == g, sb == purine[np.clip(g, 0, 3)], parts(db))
        log_null = np.where(keep, np.log(null_a) + np.log(null_b), 0.0).sum(axis=1)

        ceiling = np.minimum(distance[left_rows], distance[right_rows])
        log_alt = np.full((grid, len(left_rows)), -np.inf)
        for point, fraction in enumerate(fractions):
            shared = ceiling[:, None] * fraction * rate[None, :]
            root = parts(shared)
            rest_a, rest_b = parts(da - shared), parts(db - shared)
            joint = np.zeros_like(da)
            for base in range(4):
                joint += (pick(g == base, purine[np.clip(g, 0, 3)] == base, root)
                          * pick(sa == base, purine[np.clip(sa, 0, 3)] == base, rest_a)
                          * pick(sb == base, purine[np.clip(sb, 0, 3)] == base, rest_b))
            log_alt[point] = np.where(keep, np.log(np.maximum(joint, 1e-300)), 0.0).sum(axis=1)
        best = log_alt.max(axis=0)
        marginal = best + np.log(np.exp(log_alt - best).mean(axis=0))
        value = marginal - log_null
        out[start:start + chunk] = np.where(ceiling > 0.0, value, 0.0)
    return out


def _padded(sequences) -> list[str]:
    width = max(len(s) for s in sequences)
    return [s.ljust(width, "N") for s in sequences]
