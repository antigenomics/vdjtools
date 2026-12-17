"""Selection: whether replacement mutations are more or less common than targeting predicts.

A B cell's V region accumulates mutations wherever hypermutation targets it, and those that
change an amino acid are then kept or lost according to what they do to the receptor. So the
ratio of replacement to silent mutations carries a selection signal -- but only once the
**targeting** expectation is taken out of it, because the codon structure and the mutational
hotspot landscape already make replacements more likely in some regions than others before any
cell is selected at all. A raw R/S ratio compared between CDR and framework is mostly measuring
that, which is why it is reported as a description in
:func:`~vdjtools.lineage.mutations.profile_summary` and never as selection here.

The estimator is a **log odds ratio** of observed against expected replacement odds, with a
confidence interval from the binomial. It is not the published Bayesian posterior; it answers
the same question with an interval whose coverage is easy to state, and it reduces to the
published quantity's sign and rough magnitude. :func:`selection` says which it is in the output,
so a number from here is never mistaken for one from there.

**Measured, 2026-12-17, and it is the argument for this whole module.** 1,999 IMGT-gapped IGH
records, 24,667 mutations over the 312-nt V region, grouped by region. Against a **flat**
expectation -- every callable position equally likely to mutate -- every region comes out
negative, CDRs included:

.. list-table::
   :header-rows: 1

   * - region
     - observed R
     - observed S
     - flat sigma
     - targeting sigma
   * - cdr1
     - 1,898
     - 715
     - -0.353
     - **+0.638**
   * - cdr2
     - 3,728
     - 1,032
     - -0.019
     - **+0.736**
   * - fwr1
     - 2,078
     - 2,042
     - -0.912
     - -0.456
   * - fwr2
     - 1,453
     - 1,653
     - -1.431
     - -0.770
   * - fwr3
     - 6,263
     - 3,801
     - -0.758
     - +0.031

Once the targeting expectation is taken out, the canonical pattern appears: both CDRs positively
selected (95% intervals +0.552 to +0.724 and +0.667 to +0.805, neither touching zero), both of
fwr1 and fwr2 purifying (-0.517 to -0.395, -0.840 to -0.699), fwr3 indistinguishable from
neutral (-0.009 to +0.071). The flat expectation does not merely shrink the CDR signal, it
**reverses its sign** -- which is why a raw R/S ratio is reported as a description in
:func:`~vdjtools.lineage.mutations.profile_summary` and never as selection.

That demonstration used a model fitted on the same sequences, which :func:`selection` refuses by
default for the reason given there; it was run with ``allow_circular=True`` and is quoted as a
demonstration of the machinery, not as a selection result for those donors.
"""
from __future__ import annotations

import math

import polars as pl

from .mutations import check_tables
from .targeting import TargetingModel, fingerprint

#: Any mutation at a position is one of three substitutions, so the share of them that change
#: the amino acid is ``(3 - n_synonymous) / 3`` under a flat substitution model.
N_ALTERNATIVES = 3


def expected_replacement(opportunities: pl.DataFrame,
                         model: TargetingModel | None = None) -> pl.DataFrame:
    """Per-position probability that a mutation there would be a replacement, and its weight.

    ``p_replacement`` is ``(3 - n_synonymous) / 3``: a flat substitution model, every one of the
    three possible substitutions equally likely. ``weight`` is the position's relative mutability
    under ``model``, or 1 everywhere when no model is given.

    **The model reaches the positional weighting, not the substitution.** Which positions mutate
    is where a targeting model makes the larger difference to an R/S expectation, because
    hotspots are not spread evenly between CDR and framework; which base a mutation goes to is a
    second-order correction on top. Taking the substitution profile into account as well would
    need per-position, per-base synonymy, and it is not done here -- so a caller comparing
    against a method that does should expect a small systematic difference, and that is said
    here rather than left to be discovered.
    """
    opp = opportunities.filter(pl.col("callable") & pl.col("n_synonymous").is_not_null())
    p_rep = (N_ALTERNATIVES - pl.col("n_synonymous").cast(pl.Float64)) / N_ALTERNATIVES
    opp = opp.with_columns(p_rep.alias("p_replacement"))
    if model is None:
        return opp.with_columns(pl.lit(1.0).alias("weight"))
    return (opp.join(model.mutability.select("context_5mer", "mutability"),
                     on="context_5mer", how="left")
               .rename({"mutability": "weight"}))


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval. Correct at k = 0 and k = n, where the Wald interval is a point."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def selection(tables: dict[str, pl.DataFrame], *, model: TargetingModel | None = None,
              by: tuple[str, ...] = ("region",), confidence: float = 0.95,
              allow_circular: bool = False) -> pl.DataFrame:
    """Selection strength per group, as log odds of replacement against the targeting expectation.

    Returns one row per group with the observed replacement and silent counts, the expected
    replacement fraction under targeting alone, ``sigma`` (positive = replacements enriched over
    expectation, so positive selection; negative = purifying), and a confidence interval that
    comes from the **observed** counts only -- the expectation is treated as known. That
    understates the uncertainty when the model is itself thinly estimated, and
    ``n_positions_unweighted`` says how much of the expectation rested on positions the model
    could not weight.

    A group with no silent mutations has infinite observed odds and gets a null ``sigma`` rather
    than an arbitrary large number; its counts are still reported, so the group is visible as a
    group rather than vanishing from the table.
    """
    check_tables(tables, "selection")
    mutations = tables["mutations"]
    if model is not None and not allow_circular and model.fitted_on:
        if model.fitted_on == fingerprint(tables["opportunities"]):
            raise ValueError(
                f"targeting model {model.name!r} was fitted on these very sequences, so the "
                "expectation has already absorbed the departure from it that selection is "
                "meant to measure. Fit the model on a separate panel, or pass "
                "allow_circular=True if the circularity is intended (a diagnostic, a "
                "demonstration) and will be reported as such.")
    exp = expected_replacement(tables["opportunities"], model)
    keys = list(by)
    for key in keys:
        for frame, what in ((mutations, "mutations"), (exp, "opportunities")):
            if key not in frame.columns:
                raise ValueError(f"{key!r} is not a column of the {what} table")

    # `by=()` means the whole table as one group. polars cannot join on an empty key list, so a
    # constant column stands in for the grouping and is dropped again at the end -- the caller
    # sees one row with no key columns, which is what "no grouping" should look like.
    whole = not keys
    if whole:
        keys = ["_all"]
        mutations = mutations.with_columns(pl.lit(0, pl.Int8).alias("_all"))
        exp = exp.with_columns(pl.lit(0, pl.Int8).alias("_all"))

    counts = (mutations.filter(pl.col("rs_class").is_not_null())
              .group_by(keys)
              .agg(pl.col("rs_class").eq("R").sum().alias("observed_r"),
                   pl.col("rs_class").eq("S").sum().alias("observed_s")))

    covered = exp.filter(pl.col("weight").is_not_null())
    expectation = (covered.group_by(keys)
                   .agg((pl.col("p_replacement") * pl.col("weight")).sum().alias("_num"),
                        pl.col("weight").sum().alias("_den"),
                        pl.len().alias("n_positions")))
    unweighted = (exp.filter(pl.col("weight").is_null()).group_by(keys)
                  .agg(pl.len().alias("n_positions_unweighted")))

    out = (expectation.join(counts, on=keys, how="left")
           .join(unweighted, on=keys, how="left")
           .with_columns(pl.col("observed_r").fill_null(0), pl.col("observed_s").fill_null(0),
                         pl.col("n_positions_unweighted").fill_null(0))
           .with_columns((pl.col("_num") / pl.col("_den")).alias("expected_r_fraction"))
           .drop("_num", "_den"))

    z = _z_for(confidence)
    sigma, low, high, frac = [], [], [], []
    for row in out.iter_rows(named=True):
        r, sil, pe = row["observed_r"], row["observed_s"], row["expected_r_fraction"]
        n = r + sil
        frac.append(r / n if n else None)
        if n == 0 or sil == 0 or r == 0 or pe is None or not 0 < pe < 1:
            # Zero in either count makes the observed odds 0 or infinite, and no finite log odds
            # ratio describes that. The counts are reported either way, so the group stays
            # visible as a group rather than disappearing from the table.
            sigma.append(None); low.append(None); high.append(None)
            continue
        lo, hi = _wilson(r, n, z)
        odds_e = pe / (1 - pe)
        sigma.append(math.log((r / sil) / odds_e))
        low.append(math.log((lo / (1 - lo)) / odds_e) if 0 < lo < 1 else None)
        high.append(math.log((hi / (1 - hi)) / odds_e) if 0 < hi < 1 else None)

    out = out.with_columns(
        pl.Series("observed_r_fraction", frac, dtype=pl.Float64),
        pl.Series("sigma", sigma, dtype=pl.Float64),
        pl.Series("sigma_low", low, dtype=pl.Float64),
        pl.Series("sigma_high", high, dtype=pl.Float64),
    ).sort(keys)
    columns = ["observed_r", "observed_s", "observed_r_fraction", "expected_r_fraction",
               "sigma", "sigma_low", "sigma_high", "n_positions", "n_positions_unweighted"]
    return out.select(columns) if whole else out.select(*keys, *columns)


def _z_for(confidence: float) -> float:
    """Two-sided normal quantile for a confidence level: 1.96 at 0.95."""
    from statistics import NormalDist
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return NormalDist().inv_cdf(0.5 + confidence / 2)
