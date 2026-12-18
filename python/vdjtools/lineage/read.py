"""Lossless ingest for lineage work, and the germline-genotype gate that has to come with it.

**Lossless means every row survives.** :func:`vdjtools.io.read` collapses duplicate
``(v_call, j_call, junction)`` rows into clonotypes, which is right for repertoire statistics
and wrong here: two sequences with the same junction and different mutations are two
observations of hypermutation, and collapsing them discards exactly the signal this subpackage
measures. :func:`read_lineage` keeps them apart and says what it refused to read.

**The genotype gate.** An SHM profile is a comparison against an assigned germline allele, so it
is only as good as that assignment. When a subject carries a V allele the reference does not
have, every sequence assigned to the nearest reference allele scores a mutation at every
position where the two differ -- a fully populated, entirely plausible mutation profile that is
measuring an allele difference rather than hypermutation. Nothing about the numbers says so.

The signature is sharing: somatic hypermutation is private to a lineage, so an independent
sequence rarely carries the same mutation as another, while a germline difference is carried by
**every** sequence using that allele. :func:`genotype_candidates` finds positions mutated in a
large fraction of a subject's sequences for one allele.

**Counting sequences there is wrong and the function will not do it.** Clonally related
sequences share mutations by *descent*, so one expanded clone contributes its private mutations
once per member; at a 50% threshold a single clone that is half the sequences using an allele
makes every one of its mutations look like a germline difference. Pass ``clone_column`` and each
clone counts once. Without one the function still runs -- a dataset may genuinely have no clonal
structure -- but it records ``counted="sequences"`` in the result so the weaker basis travels
with the numbers instead of being recoverable only from the call site.
"""
from __future__ import annotations

import pathlib

import polars as pl

from .mutations import check_tables
from .schema import GAP_CHARACTERS

#: What any alignment-based lineage computation needs before it can start.
REQUIRED_COLUMNS = ("sequence_id", "sequence_alignment", "germline_alignment")

#: Columns kept when present, because something downstream asks for them.
USEFUL_COLUMNS = ("v_call", "j_call", "junction", "junction_aa", "junction_nt", "clone_id",
                  "cell_id", "c_call", "locus", "duplicate_count", "consensus_count",
                  "productive", "rev_comp", "sequence", "subject_id", "sample_id", "tissue",
                  "timepoint")

#: Default share of independent observations that must carry a mutation before the position is
#: called a candidate germline difference rather than hypermutation.
GENOTYPE_FREQUENCY = 0.5

#: Below this many independent observations the frequency is not worth reading.
GENOTYPE_MIN_OBSERVATIONS = 10


#: Status values :func:`restrict_genotype` writes beside a restricted call.
GENOTYPE_STATUS = ("not_genotyped", "unchanged", "narrowed", "contradicted")


def load_genotype(source, *, organism: str = "human") -> dict[str, tuple[str, ...]]:
    """``{gene: carried alleles}`` from any of the three ways a donor genotype arrives.

    arda owns what a genotype *is* and whether an allele exists; this function only decides which
    of its readers to call, so that the three routes below are interchangeable at every entry
    point that takes a genotype:

    a mapping
        already in arda's shape -- what :func:`arda.genotype.infer_genotype` returns. Passed
        through after the same allele check the file route performs.
    a path
        a genotype TSV with an ``allele`` column, read by :func:`arda.genotype.read_genotype`.
        This covers both arda's own output and a one-column list of allele names, because a
        one-column file with that header is a valid genotype TSV.
    an iterable of allele names
        an OGRDB-style allele set, grouped into genes here. **No inference is required of
        anybody**: a set somebody typed is as good an input as one arda measured.

    A gene *absent* from the result means "not genotyped" and leaves its calls alone; a gene
    present with alleles that do not include a call's is a contradiction. Those are different
    answers and :func:`restrict_genotype` keeps them apart.

    ``organism`` validates every allele against the reference and raises on one it cannot call,
    because a typo in a hand-written allele set restricts nothing and says nothing. Pass
    ``organism=None`` to skip the check.
    """
    from arda.genotype import gene_of, read_genotype, segment_germlines

    if isinstance(source, dict):
        alleles = [a for group in source.values() for a in group]
    elif isinstance(source, (str, pathlib.Path)):
        return read_genotype(source, organism=organism)
    else:
        alleles = [str(a).strip() for a in source]
        alleles = [a for a in alleles if a]
    if not alleles:
        raise ValueError("an empty genotype restricts nothing; pass None rather than an empty "
                         "set, so that 'no genotype' and 'a genotype naming no allele' stay "
                         "distinguishable")
    if organism:
        known = set(segment_germlines(organism, "v"))
        unknown = sorted({a for a in alleles if a not in known})
        if unknown:
            raise ValueError(
                f"{len(unknown)} allele(s) are not in the {organism} reference and could never "
                f"be called: {', '.join(unknown[:6])}" + (" ..." if len(unknown) > 6 else ""))
    out: dict[str, list[str]] = {}
    for allele in alleles:
        out.setdefault(gene_of(allele), []).append(allele)
    return {gene: tuple(sorted(set(group))) for gene, group in out.items()}


def genotype_digest(genotype: dict[str, tuple[str, ...]]) -> str:
    """A stable SHA-256 over the allele set, for :func:`vdjtools.lineage.manifest`.

    Over the *alleles*, not the mapping's repr: the same genotype read from a file, inferred by
    arda and typed by hand must digest identically, or the field records which route was taken
    instead of which genotype was used -- and the route is already the ``genotype_source`` field.
    """
    import hashlib

    alleles = sorted({a for group in genotype.values() for a in group})
    return hashlib.sha256("\n".join(alleles).encode()).hexdigest()


def restrict_genotype(df: pl.DataFrame, genotype, *, column: str = "v_call",
                      out_column: str = "v_call_genotyped",
                      organism: str = "human") -> pl.DataFrame:
    """Restrict every V call to the alleles the donor carries, through arda.

    A mutation called against an allele the donor does not carry is a false mutation at a fixed
    position in every sequence using that gene. It survives averaging, it looks exactly like a
    hotspot, and it propagates into the targeting model, the R/S counts and every branch length
    derived from them. Restricting the call is the upstream half of that problem;
    :func:`genotype_candidates` is the downstream half, for a difference no genotype named.

    ``genotype`` is anything :func:`load_genotype` accepts. The restriction itself is
    :func:`arda.genotype.restrict`, unchanged -- it is arda's measurement and arda's ordering
    rule, and a second copy here would drift from it.

    Two columns are added and neither replaces ``column``: an aligner's own call stays readable
    beside the restricted one.

    ``out_column``
        the restricted call. **Empty** when every allele named belongs to a genotyped gene and
        none is carried. That is a value and not a dropped row, because the per-gene rate of it
        is the sharpest available check that the genotype is right.
    ``genotype_status``
        one of :data:`GENOTYPE_STATUS`. ``not_genotyped`` and ``unchanged`` both leave the call
        alone and are **not** the same answer: the first is a gene the genotype says nothing
        about, the second a gene it names and agrees with. Collapsing them is how a genotype that
        covered a third of the repertoire comes to read as one that agreed with all of it.
    """
    from arda.genotype import gene_of, restrict

    if column not in df.columns:
        raise ValueError(f"missing column {column!r}; have {df.columns}")
    genotype = load_genotype(genotype, organism=organism)

    # One decision per distinct call string, not per row: a repertoire has tens of thousands of
    # rows and hundreds of distinct calls.
    calls = [c for c in df[column].unique().to_list() if c is not None]
    restricted, status = {}, {}
    for call in calls:
        candidates = tuple(a for a in (x.strip() for x in call.split(",")) if a)
        if not candidates:
            restricted[call], status[call] = call, "not_genotyped"
            continue
        kept = restrict(candidates, call, genotype)
        restricted[call] = kept
        if not any(gene_of(a) in genotype for a in candidates):
            status[call] = "not_genotyped"
        elif kept == "":
            status[call] = "contradicted"
        elif kept == call:
            status[call] = "unchanged"
        else:
            status[call] = "narrowed"
    return df.with_columns(
        pl.col(column).replace_strict(restricted, default=None).alias(out_column),
        pl.col(column).replace_strict(status, default=None).alias("genotype_status"),
    )


def read_lineage(path, *, n_rows: int | None = None, require=REQUIRED_COLUMNS,
                 drop_empty_alignments: bool = True) -> pl.DataFrame:
    """Read an AIRR table for lineage work without collapsing anything.

    Args:
        path: TSV (``.tsv``/``.txt``), gzipped TSV, or Parquet.
        n_rows: Read only the first N rows, for a quick look at a large file.
        require: Columns that must be present. A missing one is named rather than discovered
            three functions later as a ``KeyError`` on something unrecognisable.
        drop_empty_alignments: Drop rows whose alignment or germline is null or empty. Those
            rows cannot be profiled at all, and the count of what went is returned on the
            frame's ``lineage_dropped`` attribute rather than printed and lost.

    Returns:
        Every surviving row, with all string columns read as strings -- no schema inference,
        because a ``v_call`` column that happens to be all digits in the first 100 rows is not
        an integer column and silently becoming one breaks every join downstream.
    """
    path = str(path)
    if path.endswith((".parquet", ".pq")):
        df = pl.read_parquet(path)
        if n_rows is not None:
            df = df.head(n_rows)
    else:
        df = pl.read_csv(path, separator="\t", infer_schema_length=0, n_rows=n_rows,
                         null_values=[""])
    missing = [c for c in require if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required column(s) {missing}; "
                         f"the file has {sorted(df.columns)[:12]}...")
    before = df.height
    if drop_empty_alignments and {"sequence_alignment", "germline_alignment"} <= set(df.columns):
        df = df.filter(pl.col("sequence_alignment").is_not_null()
                       & pl.col("germline_alignment").is_not_null()
                       & (pl.col("sequence_alignment").str.len_chars() > 0)
                       & (pl.col("germline_alignment").str.len_chars() > 0))
    df = df.with_columns(pl.col("sequence_id").cast(pl.String))
    if df["sequence_id"].n_unique() != df.height:
        dupes = (df.group_by("sequence_id").len().filter(pl.col("len") > 1)
                 .sort("len", descending=True))
        raise ValueError(
            f"{path}: sequence_id is not unique ({dupes.height} repeated, worst "
            f"{dupes['sequence_id'][0]!r} x{dupes['len'][0]}). Every table here is joined on it, "
            "so a repeat silently fans rows out rather than failing")
    df.lineage_dropped = before - df.height
    return df


def genotype_candidates(tables: dict[str, pl.DataFrame], *, calls: pl.DataFrame | None = None,
                        allele_column: str = "v_call", subject_column: str | None = None,
                        clone_column: str | None = None,
                        min_observations: int = GENOTYPE_MIN_OBSERVATIONS,
                        min_frequency: float = GENOTYPE_FREQUENCY) -> pl.DataFrame:
    """Positions that look like a germline allele difference rather than hypermutation.

    Args:
        tables: Output of :func:`vdjtools.lineage.profile`.
        calls: Frame carrying ``sequence_id`` and the allele, subject and clone columns. Pass
            the frame that was profiled; the profile tables do not carry gene calls.
        allele_column: Which call to group by. ``v_call`` is the one that matters -- the V
            region is what the profile covers.
        subject_column: Group within subject as well. A polymorphism is a property of a person,
            so pooling subjects dilutes a real difference toward the population frequency and
            can hide it entirely.
        clone_column: Count each clone once instead of each sequence. See the module docstring:
            without it, one expanded clone can manufacture candidates.
        min_observations: Floor on independent observations before a frequency is reported.
        min_frequency: Share of observations that must carry the mutation.

    Returns:
        One row per candidate: the grouping columns, ``position``, ``germline_base``,
        ``observed_base``, ``n_observed``, ``n_mutated``, ``frequency`` and ``counted``
        (``"clones"`` or ``"sequences"``), sorted by frequency. Empty with the full schema when
        nothing clears the floor -- an empty frame with the right columns is a usable answer,
        an exception is not.
    """
    if not 0 < min_frequency <= 1:
        raise ValueError(f"min_frequency must be in (0, 1], got {min_frequency}")
    check_tables(tables, "genotype_candidates")
    mut, opp = tables["mutations"], tables["opportunities"]
    counted = "clones" if clone_column else "sequences"
    group = [allele_column] + ([subject_column] if subject_column else [])
    schema = {**{c: pl.String for c in group},
              "position": pl.Int64, "germline_base": pl.String, "observed_base": pl.String,
              "n_observed": pl.UInt32, "n_mutated": pl.UInt32, "frequency": pl.Float64,
              "counted": pl.String}
    if calls is None:
        raise ValueError("genotype_candidates needs `calls`: the profile tables carry no gene "
                         "calls, and guessing which frame produced them is how the wrong "
                         "sequences get grouped together")
    need = ["sequence_id", allele_column] + ([subject_column] if subject_column else []) \
        + ([clone_column] if clone_column else [])
    missing = [c for c in need if c not in calls.columns]
    if missing:
        raise ValueError(f"`calls` is missing {missing}; it has {sorted(calls.columns)[:12]}...")
    keys = calls.select([pl.col(c).cast(pl.String) for c in need]).drop_nulls()
    unit = clone_column or "sequence_id"

    # The denominator is the independent observations that COULD have shown a mutation at that
    # position -- callable opportunities, not every sequence using the allele. A position masked
    # in half the sequences would otherwise look half as mutated as it is.
    denom = (opp.filter(pl.col("callable"))
             .select("sequence_id", "position")
             .join(keys, on="sequence_id", how="inner")
             .group_by(group + ["position"])
             .agg(pl.col(unit).n_unique().alias("n_observed")))
    numer = (mut.select("sequence_id", "position", "germline_base", "observed_base")
             .join(keys, on="sequence_id", how="inner")
             .group_by(group + ["position", "germline_base", "observed_base"])
             .agg(pl.col(unit).n_unique().alias("n_mutated")))
    if denom.height == 0 or numer.height == 0:
        return pl.DataFrame(schema=schema)
    out = (numer.join(denom, on=group + ["position"], how="inner")
           .with_columns((pl.col("n_mutated") / pl.col("n_observed")).alias("frequency"),
                         pl.lit(counted).alias("counted"))
           .filter((pl.col("n_observed") >= min_observations)
                   & (pl.col("frequency") >= min_frequency))
           .sort(["frequency", "n_mutated"], descending=True))
    return out.select(list(schema)).cast(schema) if out.height else pl.DataFrame(schema=schema)


def apply_genotype_mask(tables: dict[str, pl.DataFrame], candidates: pl.DataFrame, *,
                        calls: pl.DataFrame, allele_column: str = "v_call",
                        subject_column: str | None = None) -> dict[str, pl.DataFrame]:
    """Drop candidate germline positions from both tables, as a mask rather than a deletion.

    The position leaves the numerator **and** the denominator together. Removing it from the
    mutations alone would lower every rate by moving a real opportunity into neither column;
    removing it from the opportunities alone would leave a mutation with no denominator. The
    opportunity row stays, marked not callable with ``mask_reason="germline_genotype"``, so the
    count of what was gated is still readable off the table afterwards.
    """
    check_tables(tables, "apply_genotype_mask")
    if candidates.height == 0:
        return tables
    group = [allele_column] + ([subject_column] if subject_column else [])
    need = ["sequence_id"] + group
    keys = calls.select([pl.col(c).cast(pl.String) for c in need]).drop_nulls()
    bad = candidates.select(group + ["position"]).unique()
    flag = (keys.join(bad, on=group, how="inner")
            .select("sequence_id", "position")
            .with_columns(pl.lit(True).alias("_genotype")))
    mut = (tables["mutations"].join(flag, on=["sequence_id", "position"], how="left")
           .filter(pl.col("_genotype").is_null()).drop("_genotype"))
    opp = (tables["opportunities"].join(flag, on=["sequence_id", "position"], how="left")
           .with_columns(
               pl.when(pl.col("_genotype").is_not_null()).then(False)
               .otherwise(pl.col("callable")).alias("callable"),
               pl.when(pl.col("_genotype").is_not_null()).then(pl.lit("germline_genotype"))
               .otherwise(pl.col("mask_reason")).alias("mask_reason"))
           .drop("_genotype"))
    return {**tables, "mutations": mut, "opportunities": opp}


def alignment_report(df: pl.DataFrame) -> pl.DataFrame:
    """What the alignment columns look like before anything is computed from them.

    One row. Length agreement is the thing worth knowing early: a sequence and germline of
    different lengths are not an alignment, and every position-wise computation downstream is
    meaningless on them rather than merely wrong at the end.
    """
    gap = "".join(sorted(GAP_CHARACTERS))
    lens = df.select(
        pl.col("sequence_alignment").str.len_chars().alias("seq_len"),
        pl.col("germline_alignment").str.len_chars().alias("germ_len"))
    return pl.DataFrame({
        "n_sequences": [df.height],
        "n_length_mismatch": [int((lens["seq_len"] != lens["germ_len"]).sum())],
        "min_length": [int(lens["seq_len"].min() or 0)],
        "max_length": [int(lens["seq_len"].max() or 0)],
        "median_length": [float(lens["seq_len"].median() or 0)],
        "n_with_gaps": [int(df.select(
            pl.col("sequence_alignment").str.contains_any(list(gap))).to_series().sum() or 0)],
        "n_clones": [int(df["clone_id"].n_unique()) if "clone_id" in df.columns else 0],
    })
