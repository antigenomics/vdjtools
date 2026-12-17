"""SHM targeting: which contexts mutate, and what they mutate into.

Somatic hypermutation is not uniform over a sequence. AID and the error-prone repair that
follows it prefer particular short nucleotide contexts, and the published models of this -- S5F
and its relatives -- summarise the preference as two numbers per 5-mer: a **mutability**, the
relative rate at which the centre base of that context mutates, and a **substitution profile**,
where it goes when it does.

The estimator here is the published one in outline -- fit from **synonymous** mutations, because
they are the ones selection is close to blind to -- with one change, described on
:func:`fit_targeting`. The models of other packages are read with :func:`load_targeting` so ours
can be compared against them; nothing of theirs is vendored, and a model fitted here is ours.

**A targeting model is a nuisance parameter, not a result.** Its job is to be the null that
:mod:`vdjtools.lineage.selection` measures departures from. Fitting it on the same sequences you
then test for selection is circular, which is why the published models are fitted on large
reference panels and reused -- :func:`fit_targeting` therefore records what it was fitted on and
how much it rests on, and the selection entry point refuses to use a model fitted on its own
input unless told to.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .mutations import KMER, KMER_CENTRE, _kmer_table, check_tables

#: IUPAC degenerate codes, expanded. Only the ones the SHM motif literature uses.
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T",
         "W": "AT", "S": "CG", "R": "AG", "Y": "CT", "K": "GT", "M": "AC", "N": "ACGT"}

#: The classical SHM motifs. ``offset`` is where the pattern starts inside the 5-mer, so that
#: the mutated base -- always index ``KMER_CENTRE`` -- lands on the intended position of the
#: pattern. WRCY and RGYW are reverse complements of each other and describe the same event seen
#: from the two strands, as are WA/TW and SYC/GRS; both members are reported because a model
#: fitted on one strand's coordinates sees only one of each pair.
MOTIFS: tuple[tuple[str, str, int, str], ...] = (
    ("WRCY", "WRCY", 0, "hotspot"),
    ("RGYW", "RGYW", 1, "hotspot"),
    ("WA", "WA", 1, "hotspot"),
    ("TW", "TW", 2, "hotspot"),
    ("SYC", "SYC", 0, "coldspot"),
    ("GRS", "GRS", 2, "coldspot"),
)


def fingerprint(frame: pl.DataFrame, column: str = "sequence_id") -> str:
    """Stable digest of the sequence identifiers in a frame.

    Used to notice that a targeting model is being applied to the very sequences it was fitted
    on, which makes a selection estimate circular -- the expectation has already absorbed the
    departure it is meant to measure.

    **It catches identity, not overlap.** Two frames sharing 90% of their sequences fingerprint
    differently and nothing here will object, so a caller splitting a cohort has to keep the
    halves disjoint themselves. Identity is the mistake worth catching automatically because it
    is the one made by accident, in a single line, with both frames in scope.
    """
    if column not in frame.columns:
        return ""
    ids = sorted(set(frame[column].drop_nulls().to_list()))
    if not ids:
        return ""
    h = hashlib.sha256()
    for i in ids:
        h.update(i.encode()); h.update(b"\0")
    return f"{len(ids)}:{h.hexdigest()[:32]}"


def _motif_mask(pattern: str, offset: int) -> np.ndarray:
    """Boolean over every 5-mer: does ``pattern`` sit at ``offset``?"""
    kmers = _kmer_table()
    letters = np.array([list(k) for k in kmers])
    mask = np.ones(len(kmers), dtype=bool)
    for i, code in enumerate(pattern):
        allowed = IUPAC[code]
        mask &= np.isin(letters[:, offset + i], list(allowed))
    return mask


def motif_contexts(pattern: str, offset: int) -> list[str]:
    """The 5-mers a motif covers. Exposed because a motif's reach is easy to get wrong by hand."""
    if offset < 0 or offset + len(pattern) > KMER:
        raise ValueError(f"pattern {pattern!r} at offset {offset} does not fit in a {KMER}-mer")
    if not offset <= KMER_CENTRE < offset + len(pattern):
        raise ValueError(f"pattern {pattern!r} at offset {offset} does not cover the mutated "
                         f"base at index {KMER_CENTRE}")
    return _kmer_table()[_motif_mask(pattern, offset)].tolist()


@dataclass(frozen=True)
class TargetingModel:
    """Relative mutability and substitution profile per 5-mer context.

    ``mutability`` is one row per context with ``mutability`` null where nothing was observable;
    ``substitution`` is one row per (context, to_base). Both carry their own counts, so a caller
    can see what each number rests on without re-deriving it.
    """

    name: str
    mutability: pl.DataFrame
    substitution: pl.DataFrame
    source: str = "fitted"
    #: Fingerprint of the sequences this was fitted on, or "" when unknown (a loaded model).
    #: :func:`~vdjtools.lineage.selection.selection` compares it against its own input to catch
    #: the circular case -- see :func:`fingerprint` for what it does and does not catch.
    fitted_on: str = field(default="")
    n_mutations: int = 0

    def __post_init__(self) -> None:
        for col in ("context_5mer", "mutability"):
            if col not in self.mutability.columns:
                raise ValueError(f"mutability frame needs a {col!r} column")
        if "to_base" not in self.substitution.columns:
            raise ValueError("substitution frame needs a 'to_base' column")

    def weights(self) -> dict[str, float]:
        """Context -> mutability, skipping contexts whose mutability is undefined."""
        d = self.mutability.drop_nulls("mutability")
        return dict(zip(d["context_5mer"].to_list(), d["mutability"].to_list()))

    def coverage(self) -> float:
        """Fraction of the ``4**KMER`` contexts that have a mutability at all."""
        return self.mutability.drop_nulls("mutability").height / (4 ** KMER)


def fit_targeting(tables: dict[str, pl.DataFrame], *, name: str = "fitted",
                  synonymous_only: bool = True, weight_denominator: bool = True,
                  min_opportunities: float = 1.0) -> TargetingModel:
    """Fit a targeting model from a :func:`~vdjtools.lineage.mutations.profile` result.

    Synonymous mutations carry the targeting signal with the least selection in them, so by
    default both numerator and denominator are restricted to the synonymous case.

    **The denominator is the change from the published estimator, and it is the whole point.**
    Counting synonymous mutations against every callable position divides by opportunities that
    could not have produced one. Whether a substitution at a position can be synonymous at all
    is a property of its codon: at a first-position base most codons have no synonymous
    alternative, at a third-position base most have two or three. So each position enters the
    denominator weighted by ``n_synonymous / 3`` -- the fraction of the three possible
    substitutions there that would have been silent, and therefore the fraction of the chance to
    observe one. A position with no synonymous alternative contributes 0 rather than 1, and a
    fully degenerate third position contributes 1 rather than 1.

    Without that weight the fitted rate of every context containing a first-position base is
    dragged toward zero for a reason that has nothing to do with AID, and the bias is not
    uniform across contexts -- it tracks the codon structure of the germline, which differs
    between V genes. With ``synonymous_only=False`` the weight is not applied, because then
    every substitution counts and every position has three of them.

    **Measured, 2026-12-17.** On 1,999 IMGT-gapped IGH records (9,243 synonymous mutations over
    the 312-nt V region), holding the numerator and the compared contexts fixed and changing
    only the denominator, Spearman rank correlation against an independently published 5-mer
    mutability model:

    ===================================  ==================  ==================
    denominator                          191 contexts >=5    all 510 contexts
    ===================================  ==================  ==================
    weighted by ``n_synonymous / 3``     **0.5813**          **0.3889**
    flat (one per callable position)     0.4118              0.1202
    ===================================  ==================  ==================

    So the weight is not only the principled denominator, it moves the fit measurably toward an
    independent estimate of the same quantity -- by 0.17 rank-correlation units on the
    well-supported contexts and by a factor of 3.2 over all of them.

    What that comparison does **not** say is that 0.58 is the ceiling. Split-half reliability of
    this fit on the same data is **0.9713** (106 contexts with >=5 mutations in each half,
    Spearman-Brown corrected from a half-vs-half 0.9441), so the estimator is highly
    self-consistent and the residual disagreement with the published model is systematic --
    panel, germline assignment and estimation procedure -- rather than sampling noise. Do not
    read the gap as imprecision in either model.

    ``mutability`` is normalised so that the **opportunity-weighted mean is 1**. That makes
    ``sum(mutability * opportunity)`` equal the total opportunity, so multiplying by an overall
    mutation rate gives expected counts directly. A model is therefore only comparable with
    another fitted under the same convention; ``source`` records which.
    """
    check_tables(tables, "fit_targeting")
    mutations, opportunities = tables["mutations"], tables["opportunities"]
    opp = opportunities.filter(pl.col("callable") & pl.col("context_5mer").is_not_null())
    mut = mutations.filter(pl.col("context_5mer").is_not_null())

    if synonymous_only:
        mut = mut.filter(pl.col("rs_class") == "S")
    # `weight_denominator` reaches the DENOMINATOR only; the numerator is chosen by
    # `synonymous_only` alone. Setting it False with `synonymous_only=True` gives the published
    # estimator exactly, which is what makes the two comparable.
    if synonymous_only and weight_denominator:
        weight = pl.col("n_synonymous").cast(pl.Float64) / 3.0
    else:
        weight = pl.lit(1.0)

    denom = (opp.with_columns(weight.alias("w"))
                .group_by("context_5mer").agg(pl.col("w").sum().alias("n_opportunities")))
    numer = mut.group_by("context_5mer").agg(pl.len().alias("n_mutations"))

    table = (pl.DataFrame({"context_5mer": _kmer_table().tolist()})
             .join(denom, on="context_5mer", how="left")
             .join(numer, on="context_5mer", how="left")
             .with_columns(pl.col("n_opportunities").fill_null(0.0),
                           pl.col("n_mutations").fill_null(0)))

    # A context with too little opportunity has an UNDEFINED rate, not a zero one. Zero would be
    # a measurement; this is an absence, and the difference matters downstream -- an expected
    # count built on a fabricated zero is silently too low.
    rate = (pl.when(pl.col("n_opportunities") >= min_opportunities)
              .then(pl.col("n_mutations") / pl.col("n_opportunities"))
              .otherwise(None))
    table = table.with_columns(rate.alias("_rate"))
    mass = table.select((pl.col("_rate") * pl.col("n_opportunities")).sum()).item()
    total_opp = table.filter(pl.col("_rate").is_not_null())["n_opportunities"].sum()
    scale = (total_opp / mass) if mass and mass > 0 else None
    table = (table.with_columns((pl.col("_rate") * scale if scale else pl.lit(None, pl.Float64))
                                .alias("mutability"))
             .drop("_rate")
             .select("context_5mer", "mutability", "n_mutations", "n_opportunities"))

    sub = (mut.group_by("context_5mer", "observed_base").agg(pl.len().alias("n"))
              .rename({"observed_base": "to_base"}))
    sub = sub.with_columns(
        (pl.col("n") / pl.col("n").sum().over("context_5mer")).alias("probability"))

    source = ("fitted:synonymous-weighted" if synonymous_only and weight_denominator else
              "fitted:synonymous-flat" if synonymous_only else "fitted:all-mutations")
    return TargetingModel(name=name, mutability=table,
                          substitution=sub.select("context_5mer", "to_base", "probability", "n"),
                          source=source, fitted_on=fingerprint(opportunities),
                          n_mutations=int(mut.height))


def load_targeting(mutability_path: str, substitution_path: str | None = None, *,
                   name: str = "loaded", source: str = "external") -> TargetingModel:
    """Read a targeting model from two TSVs, for comparison against ours.

    Expects ``context_5mer``/``mutability`` and, optionally, ``context_5mer``/``to_base``/
    ``probability``. The caller converts whatever the other package stores into that shape; this
    reads a table, it does not know any other package's file format.

    ``NA`` and ``NaN`` read as a **null** mutability, which is what the column already means --
    a context nothing was observable in. Published 5-mer tables write their N-containing
    contexts that way, and polars otherwise fails the whole read on the first one.
    """
    mu = pl.read_csv(mutability_path, separator="\t", null_values=["NA", "NaN", "nan"])
    if "context_5mer" not in mu.columns or "mutability" not in mu.columns:
        raise ValueError("mutability TSV needs 'context_5mer' and 'mutability' columns, got "
                         f"{mu.columns}")
    mu = mu.with_columns(pl.col("mutability").cast(pl.Float64))
    for col, default in (("n_mutations", 0), ("n_opportunities", 0.0)):
        if col not in mu.columns:
            mu = mu.with_columns(pl.lit(default).alias(col))
    if substitution_path is None:
        sub = pl.DataFrame(schema={"context_5mer": pl.String, "to_base": pl.String,
                                   "probability": pl.Float64, "n": pl.Int64})
    else:
        sub = pl.read_csv(substitution_path, separator="\t")
        if "n" not in sub.columns:
            sub = sub.with_columns(pl.lit(0, pl.Int64).alias("n"))
    return TargetingModel(name=name,
                          mutability=mu.select("context_5mer", "mutability", "n_mutations",
                                               "n_opportunities"),
                          substitution=sub.select("context_5mer", "to_base", "probability", "n"),
                          source=source)


def targeting_weights(opportunities: pl.DataFrame, model: TargetingModel) -> pl.DataFrame:
    """Attach each position's relative mutability. A context the model does not cover is null."""
    return opportunities.join(model.mutability.select("context_5mer", "mutability"),
                              on="context_5mer", how="left")


def motif_enrichment(tables: dict[str, pl.DataFrame], motifs=MOTIFS, *,
                     synonymous_only: bool = False) -> pl.DataFrame:
    """Observed against expected mutations in each motif, expectation from opportunity alone.

    The expectation is deliberately the **flat** one -- every callable position equally likely --
    so the ratio measures exactly the context preference a targeting model would encode. Running
    this against a targeting-model expectation instead would measure how well that model already
    captures the motif, which is a different question and not the one this answers.
    """
    check_tables(tables, "motif_enrichment")
    mutations, opportunities = tables["mutations"], tables["opportunities"]
    opp = opportunities.filter(pl.col("callable") & pl.col("context_5mer").is_not_null())
    mut = mutations.filter(pl.col("context_5mer").is_not_null())
    if synonymous_only:
        mut = mut.filter(pl.col("rs_class") == "S")
    n_mut, n_opp = mut.height, opp.height
    if n_opp == 0:
        return pl.DataFrame(schema={"motif": pl.String, "kind": pl.String, "n_contexts": pl.Int64,
                                    "observed": pl.Int64, "expected": pl.Float64,
                                    "ratio": pl.Float64, "n_mutations": pl.Int64,
                                    "n_opportunities": pl.Int64})
    rows = []
    for motif_name, pattern, offset, kind in motifs:
        contexts = motif_contexts(pattern, offset)
        obs = int(mut.filter(pl.col("context_5mer").is_in(contexts)).height)
        opp_in = int(opp.filter(pl.col("context_5mer").is_in(contexts)).height)
        expected = n_mut * opp_in / n_opp
        rows.append({"motif": motif_name, "kind": kind, "n_contexts": len(contexts),
                     "observed": obs, "expected": expected,
                     "ratio": (obs / expected) if expected > 0 else None,
                     "n_mutations": n_mut, "n_opportunities": opp_in})
    return pl.DataFrame(rows)
