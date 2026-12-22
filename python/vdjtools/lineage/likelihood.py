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

from ..model.weighted import BASES, _TRANSITION_OF, _k80_parts

__all__ = [
    "SHARED_GRID",
    "clonal_log_lr",
    "estimate_kappa",
    "screen_limits",
    "templated_log_lr_pairs",
    "lr_families",
    "DEFAULT_ALPHA",
    "markov_threshold",
    "templated_log_lr",
    "junction_log_lr",
    "lr_pairs",
    "sequence_distances",
]


DEFAULT_ALPHA = 1e-3
"""Expected false links a search is allowed, and the measured reason for the value.

Measured on a two-donor pool where every cross-donor link is false by construction: 5e-2 gives
198 cross-donor pairs of 68,475 links, 1e-3 gives 72 of 64,851, and 1e-6 gives 6 of 43,053.
So 1e-3 costs 5 percent of the links and removes nearly two thirds of the demonstrably false
ones, and at 1e-3 the one chained cross-donor family becomes two. Inside a single donor alpha is
a weak lever -- 5e-2 to 1e-12 moves links by 13 percent and the backwards-switch rate from
1.45 to 1.35 percent -- because what it removes is bridges between families, not family
interiors (3,919 clonotypes, 62 buckets, 505,509 candidate pairs).
"""


def markov_threshold(n_sequences: int, alpha: float = DEFAULT_ALPHA) -> float:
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
    """Per-sequence V-region mutation frequency, the share of callable sites that differ.

    Not corrected for multiple hits, on measurement: correcting it under K80 lowers recall from
    0.7187 to 0.6997 at simulated mutation frequency 0.30, precision 1.0000 either way (2,500
    families, 7,499 sequences).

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
    transition = pl.concat_str("germline_base", "observed_base").is_in(["AG", "GA", "CT", "TC"])
    mutations = tables["mutations"].group_by("sequence_id").agg(
        pl.len().alias("n_mutations"), transition.sum().alias("n_transitions"))
    return (
        opportunities.join(mutations, on="sequence_id", how="left")
        .with_columns(pl.col("n_mutations", "n_transitions").fill_null(0))
        .with_columns(
            pl.when(pl.col("callable") > 0)
            .then(pl.col("n_mutations") / pl.col("callable"))
            .otherwise(None)
            .alias("distance")
        )
        .select("sequence_id", "n_mutations", "n_transitions", "callable", "distance")
    )


#: Prior substitutions added before kappa is estimated: this many transitions and twice as many
#: transversions, which is the count ratio of an unbiased process, so the prior is centred on
#: ``kappa = 1`` rather than on infinity. Without it a cohort showing one transition and no
#: transversions has no ratio at all, and a flat pseudocount leaves one still swinging by 4
#: between one such observation and two. Five is worth fifteen prior substitutions, which any
#: cohort large enough to carry an answer swamps.
KAPPA_PSEUDOCOUNT = 5.0


def estimate_kappa(distances: pl.DataFrame, *, pseudocount: float = KAPPA_PSEUDOCOUNT) -> float:
    """Transition/transversion **rate** ratio of the frame :func:`sequence_distances` returned.

    Kimura's closed form over the pooled callable sites: with ``P`` the share of them showing a
    transition and ``Q`` a transversion,
    ``kappa = 2 log(1 - 2P - Q) / log(1 - 2Q) - 1``. It is 1 when every substitution is equally
    likely, where the *count* ratio of transitions to transversions is one half, because each
    base has one transition and two transversions open to it. The two are easy to confuse.

    ``pseudocount`` prior substitutions enter in the proportion an unbiased process produces --
    one transition to two transversions -- so the estimate is defined at small counts and
    shrinks toward ``kappa = 1`` rather than toward infinity when there is little to go on. With
    one transition and no transversions the raw form has no value at all and this returns 1.20;
    a second such transition moves it to 1.40, where a flat Jeffreys pseudocount would move it
    from 6.01 to 10.02. It still raises when there are **no callable sites at all**, which is an
    absence of data rather than a small sample, and when the sequences are so diverged that
    Kimura's form has no root.
    """
    if "n_transitions" not in distances.columns:
        raise ValueError("estimate_kappa needs the n_transitions column sequence_distances writes")
    if pseudocount < 0.0:
        raise ValueError("pseudocount must be non-negative")
    sites, mutations, transitions = (
        float(distances[c].sum()) for c in ("callable", "n_mutations", "n_transitions"))
    transversions = mutations - transitions
    if sites <= 0.0:
        raise ValueError("kappa cannot be measured from zero callable sites; pass kappa=")
    transitions += pseudocount
    transversions += 2.0 * pseudocount
    sites += 3.0 * pseudocount
    if transitions <= 0.0 or transversions <= 0.0:
        raise ValueError(
            f"kappa cannot be measured from {transitions} transitions and {transversions} "
            f"transversions; pass kappa= explicitly or raise the pseudocount"
        )
    p, q = transitions / sites, transversions / sites
    if 1.0 - 2.0 * p - q <= 0.0 or 1.0 - 2.0 * q <= 0.0:
        raise ValueError("the sequences are too diverged from germline to measure kappa")
    return 2.0 * math.log(1.0 - 2.0 * p - q) / math.log(1.0 - 2.0 * q) - 1.0


#: Share of true pairs the automatic screen may lose, per pair, under its own bound.
SCREEN_TAIL = 1e-3

#: No screen exceeds this share of the junction, however mutated the pair.
SCREEN_CEILING = 0.5


def screen_limits(distance_a, distance_b, length: int, *, tail: float = SCREEN_TAIL) -> np.ndarray:
    """Most junction mismatches a clonal pair at these distances plausibly shows.

    Two members of a clone differ at a junction position only if one of them changed there, so
    their expected mismatch share is at most the sum of their distances from germline -- reached
    when they share no mutation at all. The limit is the upper ``tail`` quantile of a binomial
    count over ``length`` positions at that share, floored at one mismatch and capped at
    :data:`SCREEN_CEILING`. A lightly
    mutated pair is therefore screened tightly and a heavily mutated one is not, and a distance
    already floored at the error rate carries the error into the screen.
    """
    from scipy.stats import binom

    share = np.minimum(np.asarray(distance_a) + np.asarray(distance_b), 0.75)
    # One mismatch is always admissible: two reads of one molecule differ by that much, and a
    # limit of zero would make the screen a claim that nothing is ever misread.
    limit = np.maximum(binom.isf(tail, length, share), 1.0)
    return np.minimum(limit, int(SCREEN_CEILING * length)).astype(np.int64)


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
    kappa: float,
    stop_free: bool = True,
) -> float:
    """Natural log of the clonal-relatedness likelihood ratio for one pair of junctions.

    ``distance_a`` / ``distance_b`` are each sequence's own expected substitutions per site from
    the shared ancestor -- :func:`sequence_distances` measures them. ``v`` and ``j`` pin the
    ancestral recombination's gene calls; ``None`` marginalizes over all of them, which is the
    right choice when the two sequences disagree about their calls.

    Returns ``-inf`` when the model gives the pair no joint ancestor at all, which is a refusal
    to link rather than a small number, and ``nan`` when it gives one of the two junctions no way
    to be generated under ``v`` and ``j`` at all -- then the null is 0 and there is no ratio.
    """
    from ..model.weighted import pgen_weighted

    weights = _weights([junction_a, junction_b], [distance_a, distance_b], kappa)
    joint = pgen_weighted(model, weights[0] * weights[1], v, j, stop_free=stop_free)
    marginals = [pgen_weighted(model, w, v, j, stop_free=stop_free) for w in weights]
    if joint <= 0.0:
        return -math.inf
    if min(marginals) <= 0.0:
        return math.nan
    return math.log(joint) - math.log(marginals[0]) - math.log(marginals[1])


def lr_pairs(
    model,
    junctions,
    distances,
    pairs,
    *,
    v: str | None = None,
    j: str | None = None,
    kappa: float,
    stop_free: bool = True,
    threads: int = 0,
) -> np.ndarray:
    """Natural-log likelihood ratio for many pairs drawn from one equal-length bucket.

    ``pairs`` is a sequence of ``(i, k)`` index pairs into ``junctions``. The marginals are
    computed once per sequence and the joints once per pair, both through one batched call, so
    the cost is at most ``len(junctions) + len(pairs)`` weighted-Pgen evaluations rather than
    three per pair. The result is bitwise-identical to the per-pair loop at any ``threads``.

    A pair is **not a number** when the model gives one of its two junctions no way to be
    generated at all under ``v`` and ``j``: the null has probability 0, so there is no ratio,
    and either a large value or a small one would be an invention. Real repertoires carry such
    junctions and the published simulations do not -- an orphon V call, a gene the model lacks,
    a junction its V and J cannot reach. ``-inf`` means something else and is a real answer:
    each sequence is generable but no **shared** ancestor is, a refusal to link.
    """
    from ..model.weighted import pgen_weighted_batch

    weights = _weights(list(junctions), list(distances), kappa)
    index = [(int(a), int(b)) for a, b in pairs]
    if not index:
        return np.empty(0, np.float64)

    def score(matrices):
        return np.asarray(pgen_weighted_batch(
            model, matrices, None if v is None else [v] * len(matrices),
            None if j is None else [j] * len(matrices), stop_free=stop_free, threads=threads))

    # A sequence in no pair needs no marginal, and in a repertoire that is most of them.
    paired = sorted({i for pair in index for i in pair})
    marginals = dict(zip(paired, score([weights[i] for i in paired])))
    joints = score([weights[a] * weights[b] for a, b in index])
    for i, value in marginals.items():
        if value <= 0.0:
            marginals[i] = math.nan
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
    alpha: float = DEFAULT_ALPHA,
    bucket_by: tuple[str, ...] = ("v_call", "j_call"),
    distances: pl.DataFrame | None = None,
    screen: float | str = "auto",
    kappa: float | None = None,
    error_rate: float | str = 0.0,
    templated: bool | None = None,
    condition_genes: bool = True,
    threads: int = 0,
    max_bucket: int = 20_000,
) -> pl.DataFrame:
    """Clonal families by likelihood ratio, with a threshold nobody fitted.

    Buckets on ``bucket_by`` plus junction length exactly as
    :func:`~vdjtools.lineage.families.clonal_families` does, scores every surviving within-bucket
    pair with :func:`junction_log_lr`, keeps the pairs above :func:`markov_threshold` for the
    whole frame, and takes connected components.

    ``screen`` decides which pairs are scored, not which are linked. ``"auto"`` gives each pair
    the limit :func:`screen_limits` derives from its own two distances. A number is a fixed share
    of the junction length applied to every pair.

    ``kappa`` is the transition/transversion rate ratio, measured from the frame by
    :func:`estimate_kappa` when omitted. ``error_rate`` is the per-base error of a sequence as
    read, a number or the name of a column carrying one per row. It is a floor on the distance: a
    sequence identical to germline is not known to be closer to it than its own error rate, and
    without the floor one misread base in the junction of an unmutated pair rules out a common
    ancestor outright. The floor is never evidence of a *shared* mutation.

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

    ``condition_genes`` scores a bucket's junctions given the V and J gene its members share,
    which makes that agreement part of the evidence: two independent recombinations reach one
    gene pair with the probability the model gives it. ``False`` sums over every gene instead,
    leaving the agreement unused although the bucket was formed on it. A gene the model does not
    carry is summed over either way.

    ``n_pairs_undefined`` counts scored pairs the model gives no null for, which are never
    linked; see :func:`lr_pairs`.

    Returns the input frame with ``clone_id``, ``n_pairs_scored``, ``log_lr_threshold``,
    ``screen``, ``templated``, ``kappa`` and ``error_rate`` columns. ``screen`` is null for the
    automatic one, which has no single value.
    """
    from .families import _bucket_frame, _bucket_keys, _components, _pair_rows, _resolve_key

    if isinstance(screen, str):
        if screen != "auto":
            raise ValueError(f"screen is a fraction or 'auto', got {screen!r}")
    elif not 0.0 < screen <= 1.0:
        raise ValueError("screen is a fraction of the junction length, in (0, 1]")
    errors = df[error_rate] if isinstance(error_rate, str) else pl.Series([float(error_rate)])
    if errors.null_count() or not errors.is_between(0.0, 0.75, closed="left").all():
        raise ValueError("error_rate must be a per-base rate in [0, 0.75) for every sequence")
    error_of = (dict(zip(df["sequence_id"], errors)) if isinstance(error_rate, str)
                else dict.fromkeys(df["sequence_id"], float(error_rate)))
    alignment = {"sequence_alignment", "germline_alignment"} <= set(df.columns)
    if templated is None:
        templated = alignment
    if templated and not alignment:
        raise ValueError(
            "the templated term needs sequence_alignment and germline_alignment columns; "
            "pass templated=False to score the junction alone and say so in the result"
        )
    frame = _bucket_frame(df, key, bucket_by)
    key = _resolve_key(df, key)
    if distances is None:
        distances = sequence_distances(df)
    lookup = dict(zip(distances["sequence_id"], distances["distance"]))
    missing = [s for s in df["sequence_id"] if lookup.get(s) is None]
    if missing:
        raise ValueError(
            f"{len(missing)} sequences have no measured distance (e.g. {missing[0]!r}); "
            "a likelihood ratio has no admissible default for one"
        )
    if kappa is None:
        kappa = estimate_kappa(distances)
    threshold = markov_threshold(df.height, alpha)

    alleles: dict[str, str] = {}
    if condition_genes:
        from ..model.native import gene_to_allele

        alleles = gene_to_allele(model)

    frame = frame.with_row_index("_row")
    labels = np.arange(frame.height)
    scored = undefined = 0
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
        length = len(junctions[0])
        measured = np.array([lookup[s] for s in bucket["sequence_id"]])
        floor = np.array([error_of[s] for s in bucket["sequence_id"]])
        bucket_distances = np.maximum(measured, floor)
        if screen == "auto":
            widest = np.sort(bucket_distances)[-2:]
            ii, jj = _pair_rows(junctions, int(screen_limits(widest[0], widest[1], length)))
            codes = np.array([list(j.encode()) for j in junctions], dtype=np.uint8)
            mismatches = (codes[ii] != codes[jj]).sum(axis=1)
            near = mismatches <= screen_limits(bucket_distances[ii], bucket_distances[jj], length)
            ii, jj = ii[near], jj[near]
        else:
            ii, jj = _pair_rows(junctions, int(screen * length))
        if ii.size == 0:
            continue
        index = list(zip(ii, jj))
        values = lr_pairs(
            model, junctions, bucket_distances, index, kappa=kappa, threads=threads,
            v=alleles.get(bucket["_vgene"][0]) if "v_call" in bucket_by else None,
            j=alleles.get(bucket["_jgene"][0]) if "j_call" in bucket_by else None,
        )
        if templated:
            values = values + templated_log_lr_pairs(
                bucket["germline_alignment"].to_list(),
                bucket["sequence_alignment"].to_list(),
                measured, index, kappa=kappa, error_rate=floor,
            )
        scored += int(ii.size)
        undefined += int(np.isnan(values).sum())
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
        pl.lit(undefined, dtype=pl.Int64).alias("n_pairs_undefined"),
        pl.lit(threshold).alias("log_lr_threshold"),
        pl.lit(None if screen == "auto" else float(screen), dtype=pl.Float64).alias("screen"),
        pl.lit(bool(templated)).alias("templated"),
        pl.lit(float(kappa)).alias("kappa"),
        pl.Series("error_rate", [error_of[s] for s in df["sequence_id"]], pl.Float64),
    )


# ---- C-4: the templated region, where shared mutations live ---------------------------------

#: Quadrature points for the shared-branch integral, as midpoints of equal sub-intervals.
SHARED_GRID = 16


def _step(distance, kappa: float) -> np.ndarray:
    """K80 transition matrices, shape ``distance.shape + (4, 4)``."""
    same, transition, transversion = _k80_parts(distance, kappa)
    out = np.empty(np.shape(distance) + (4, 4), dtype=np.float64)
    out[...] = transversion[..., None, None]
    for base in range(4):
        out[..., base, base] = same
        out[..., base, _TRANSITION_OF[base]] = transition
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
    kappa: float,
    error_rate: float = 0.0,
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

    # Bounded by what was measured: the error floor below is private to each read.
    ceiling = min(distance_a, distance_b)
    distance_a, distance_b = max(distance_a, error_rate), max(distance_b, error_rate)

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

    # No shared branch fits under the measured distances, so there is nothing to weigh: the
    # alternative and the null coincide and the ratio is exactly 1. This is also the only input
    # that can drive a K80 step to zero probability -- a sequence measured at distance 0 that
    # nonetheless carries a mismatch -- so the guard below keeps its meaning. Returning here is
    # what makes this agree with :func:`templated_log_lr_pairs`, which answers 0 for the same
    # pair; refusing it made the documented per-pair entry point raise where the batch did not.
    if ceiling <= 0.0:
        return 0.0

    rows = np.arange(n)
    null = _step(distance_a * rate, kappa)[rows, g, a] * _step(distance_b * rate, kappa)[rows, g, b]
    if not np.all(null > 0.0):
        raise ValueError("a K80 step cannot have zero probability; check the distances")
    log_null = float(np.log(null).sum())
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
    kappa: float,
    error_rate: float = 0.0,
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
        model, junction_a, junction_b, distance_a=max(distance_a, error_rate),
        distance_b=max(distance_b, error_rate),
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
            distance_b=distance_b, rates=rates, kappa=kappa, error_rate=error_rate, grid=grid,
        )
    return total


def templated_log_lr_pairs(
    germlines,
    sequences,
    distances,
    pairs,
    *,
    rates=None,
    kappa: float,
    error_rate=0.0,
    grid: int = SHARED_GRID,
    chunk: int = 2048,
) -> np.ndarray:
    """:func:`templated_log_lr` for many pairs drawn from one bucket, vectorized over pairs.

    Positions enter a pair only where **both germlines agree** and both sequences are readable.
    Two rows of a bucket can disagree about their germline -- an allele call flips on a few
    mutated reads -- and a position where they do is not evidence about a shared ancestor, it is
    evidence the annotation is unsure. Dropping it is the answer; picking one germline would
    manufacture mutations in whichever sequence was called against the other.

    ``error_rate``, one number or one per sequence, is a floor on each branch. The branch the two
    share is still bounded by the distances measured, because an error is private to its read.

    Alignments are compared position by position over their common prefix, as IMGT numbering
    intends. Chunked over pairs so the working set never scales with the bucket.
    """
    codes = np.stack([_encode(s) for s in _padded(sequences)])
    germ = np.stack([_encode(s) for s in _padded(germlines)])
    measured = np.asarray(distances, dtype=np.float64)
    if np.any(~np.isfinite(measured)) or np.any(measured < 0.0):
        raise ValueError("every sequence needs a measured non-negative distance")
    distance = np.maximum(measured, np.asarray(error_rate, dtype=np.float64))
    width = codes.shape[1]
    rate = np.ones(width) if rates is None else np.asarray(rates, dtype=np.float64)
    if rate.shape != (width,) or not np.all(np.isfinite(rate) & (rate > 0)):
        raise ValueError("rates must be one finite positive multiplier per aligned position")
    index = np.asarray(list(pairs), dtype=np.int64).reshape(-1, 2)
    out = np.zeros(len(index))
    fractions = (np.arange(grid) + 0.5) / grid
    transition_of = np.array([_TRANSITION_OF[b] for b in range(4)])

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

        null_a = pick(sa == g, sa == transition_of[np.clip(g, 0, 3)], parts(da))
        null_b = pick(sb == g, sb == transition_of[np.clip(g, 0, 3)], parts(db))
        # A position not kept, or one whose branch has zero length, contributes nothing -- take
        # the log of 1 there rather than of 0, which warns and then gets masked away anyway.
        safe = keep & (null_a > 0.0) & (null_b > 0.0)
        log_null = np.where(
            safe, np.log(np.where(safe, null_a, 1.0)) + np.log(np.where(safe, null_b, 1.0)), 0.0
        ).sum(axis=1)

        ceiling = np.minimum(measured[left_rows], measured[right_rows])
        log_alt = np.full((grid, len(left_rows)), -np.inf)
        for point, fraction in enumerate(fractions):
            shared = ceiling[:, None] * fraction * rate[None, :]
            root = parts(shared)
            rest_a, rest_b = parts(da - shared), parts(db - shared)
            joint = np.zeros_like(da)
            for base in range(4):
                joint += (pick(g == base, transition_of[np.clip(g, 0, 3)] == base, root)
                          * pick(sa == base, transition_of[np.clip(sa, 0, 3)] == base, rest_a)
                          * pick(sb == base, transition_of[np.clip(sb, 0, 3)] == base, rest_b))
            log_alt[point] = np.where(
                safe, np.log(np.maximum(joint, 1e-300)), 0.0
            ).sum(axis=1)
        best = log_alt.max(axis=0)
        marginal = best + np.log(np.exp(log_alt - best).mean(axis=0))
        value = marginal - log_null
        out[start:start + chunk] = np.where(ceiling > 0.0, value, 0.0)
    return out


def _padded(sequences) -> list[str]:
    width = max(len(s) for s in sequences)
    return [s.ljust(width, "N") for s in sequences]
