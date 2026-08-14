"""Is a repertoire's VDJdb annotation *enriched*, or is it just what any repertoire looks like?

Counting matches to VDJdb is not a result. Public, high-generation-probability junctions match
VDJdb whatever the donor, and the epitopes with the most records collect the most matches for that
reason alone. A hit list has to be tested before it can be read.

**The null is a control repertoire, not the database composition.** The obvious null --
``expected = (records for epitope e / all records) * matches`` -- is wrong, and ``vdjdb-web``
rejected it deliberately: reachability and record count are different things. ``YLEPGPVTA`` holds
11 records and is reached by far more of a random repertoire than ``EPLPQGQLTAY`` with 39, because
its motif sits where V(D)J recombination puts mass. The null implemented here is the one
``vdjdb-web`` measures live: run the **identical** search, with the identical scope and the
identical HLA/confidence restriction, against a control repertoire, and compare compositions
**among matched clonotypes** on both sides, which makes the comparison free of sequencing depth.

The test is the Beta-Binomial upper tail, with the control's own counts as the prior
(``ControlRepertoires.scala``, Jeffreys pseudocount 0.5)::

    alpha = control_hit + 0.5
    beta  = max(0, control_matched - control_hit) + 0.5
    p     = P(X >= n_hit),  X ~ BetaBinomial(n_matched, alpha, beta)

Beta-Binomial rather than Binomial because the control proportion is itself estimated from a finite
control: an epitope the control hit twice must not be allowed to certify a sample that hit it three
times. As the control grows the two coincide; ``test="binomial"`` gives the limit for comparison.

Everything here is unit-agnostic. Set ``unit="junction_aa"`` for the conventional per-clonotype
annotation, or ``unit="motif_id"`` to count **paratope motifs**, which is the stronger analysis: a
motif is one convergent family rather than a hundred correlated draws from it, and VDJdb filtered to
its own motif set (:func:`vdjtools.motif.vdjdb.load_cluster_members`) is the matching database side.
The correlation between members of a family is exactly what makes a per-clonotype count
anti-conservative.
"""
from __future__ import annotations

import math
import re

import numpy as np
import polars as pl

from ..io.schema import JUNCTION_AA, J_CALL, V_CALL

#: Columns carried from the database side onto every hit, when present.
DB_META = ("epitope", "antigen_gene", "antigen_species", "mhc_a", "mhc_b", "mhc_class",
           "vdjdb_score", "cid", "csz")

_LN2 = math.log(2.0)
_SPLIT = re.compile(r"[,;\s]+")


# ------------------------------------------------------------------------------- HLA restriction

def parse_hla(text: "str | list[str]") -> "list[tuple[str, tuple[str, ...]]]":
    """Parse a donor's HLA typing into ``(gene, fields)`` pairs.

    Accepts free text (``"A*02:01 B*07:02"``, ``"HLA-A*02:01,HLA-B*07"``) or a list. The ``HLA-``
    prefix is optional and resolution is truncated to two fields, following ``vdjdb-web``'s
    ``HlaAllele``: a donor typed at one field still matches a two-field epitope restriction.

    Returns:
        e.g. ``[("A", ("02", "01")), ("B", ("07",))]``.
    """
    items = _SPLIT.split(text) if isinstance(text, str) else list(text)
    out = []
    for raw in items:
        s = raw.strip().upper()
        if not s:
            continue
        s = s.removeprefix("HLA-")
        gene, _, rest = s.partition("*")
        fields = tuple(f for f in rest.split(":")[:2] if f)
        if gene:
            out.append((gene, fields))
    return out


def hla_matches(cell: "str | None", donor: "list[tuple[str, tuple[str, ...]]]") -> bool:
    """Does one VDJdb ``mhc.a`` / ``mhc.b`` cell match a parsed donor typing?

    Prefix compatibility runs **both ways** -- ``HLA-A*02`` in the database matches an ``A*02:01``
    donor and vice versa -- and non-HLA cells (``B2M``, ``H-2Db``) never match anything, so a class-I
    ``mhc_b`` of ``B2M`` cannot fake agreement. A cell listing several alleles matches if any does.
    """
    if not cell or not donor:
        return False
    for alt in _SPLIT.split(str(cell)):
        s = alt.strip().upper().removeprefix("HLA-")
        gene, sep, rest = s.partition("*")
        if not sep:
            continue                       # B2M, H-2Db, "MHC class I" -- not an HLA allele
        fields = tuple(f for f in rest.split(":")[:2] if f)
        for dgene, dfields in donor:
            if gene == dgene and all(a == b for a, b in zip(fields, dfields)):
                return True
    return False


def hla_expr(donor: "list[tuple[str, tuple[str, ...]]]",
             cols: "tuple[str, ...]" = ("mhc_a", "mhc_b")) -> pl.Expr:
    """A boolean expression that is true where **any** of ``cols`` matches the donor typing.

    The OR across ``mhc_a`` and ``mhc_b`` is what a plain per-column filter cannot express, and it
    is required: class-II restrictions are split over the two columns.
    """
    parts = [pl.col(c).map_elements(lambda v, d=donor: hla_matches(v, d), return_dtype=pl.Boolean)
             for c in cols]
    out = parts[0]
    for p in parts[1:]:
        out = out | p
    return out.fill_null(False)


# ------------------------------------------------------------------------------------ annotation

def annotate(query: pl.DataFrame, db: pl.DataFrame, *, scope: str = "1,0,0,1",
             match_v: bool = False, match_j: bool = False, hla: "str | list | None" = None,
             junction_col: str = JUNCTION_AA, threads: int = 0) -> pl.DataFrame:
    """Match a repertoire against VDJdb and return one row per (query clonotype, database record).

    Args:
        query: Any frame with a junction column; ``v_call``/``j_call`` are required only when
            ``match_v``/``match_j`` are set. Extra columns (``motif_id``, ``duplicate_count``, ...)
            are carried through with a ``query_`` prefix stripped, so they can be used as the
            counting ``unit``.
        db: The database side -- ``vdjmatch.db.load(asset="slim")``, or
            :func:`vdjtools.motif.vdjdb.load_cluster_members` to restrict VDJdb to its own motif
            set. **Filter it before calling** (species, gene, confidence): the same frame must be
            passed when annotating the control, or the two sides are not comparable.
        scope: ``vdjmatch`` edit scope, ``"subs,ins,del,total"``. ``"0,0,0,0"`` is exact matching.
        match_v, match_j: Require the gene call to agree, allele-insensitively.
        hla: Donor typing. Restricts the database to epitopes the donor could present, **before**
            the search -- pass the identical value when annotating the control.
        junction_col: Name of the query's junction column.
        threads: Passed to ``vdjmatch``; 0 means all cores.

    Returns:
        The query columns, plus :data:`DB_META` where present, plus ``n_subs`` and ``score``.
    """
    from vdjmatch.cluster import overlap

    d = db
    # An empty database annotates nothing and every downstream count is then a well-formed zero.
    # `vdjmatch.db.load(species="human")` returns 0 rows -- it wants "HomoSapiens" -- and that is
    # exactly the mistake this guard exists to make loud.
    if d.is_empty():
        raise ValueError("the database is empty; check the species/gene filters "
                         "(vdjmatch.db.load wants species='HomoSapiens', not 'human')")
    if hla is not None:
        donor = parse_hla(hla)
        cols = tuple(c for c in ("mhc_a", "mhc_b") if c in d.columns)
        if not cols:
            raise ValueError("hla= was given but the database has no mhc_a/mhc_b column")
        d = d.filter(hla_expr(donor, cols))
    db_junction = "cdr3" if "cdr3" in d.columns else JUNCTION_AA
    db_v = "v" if "v" in d.columns else V_CALL
    db_j = "j" if "j" in d.columns else J_CALL
    genes = [c for c, on in ((db_v, match_v), (db_j, match_j)) if on]
    missing = [c for c in genes if c not in d.columns]
    if missing:
        raise ValueError(f"the database has no {missing} column; drop match_v/match_j")

    # Non-productive junctions (`_`, `*`, ambiguous residues) abort the seqtree index build with
    # "invalid symbol"; drop them on both sides rather than let a real repertoire fail at read 55.
    q = _productive(query, junction_col, "query").with_row_index("_qi")
    d = _productive(d, db_junction, "database").with_row_index("_di")
    pairs = (overlap(q[junction_col].to_list(), d[db_junction].to_list(),
                     scope=scope, threads=threads) if q.height and d.height else
             pl.DataFrame(schema={"a_idx": pl.UInt32, "b_idx": pl.UInt32,
                                  "n_subs": pl.Int32, "score": pl.Int32}))
    keep = [c for c in DB_META if c in d.columns]
    hits = (pairs.select(pl.col("a_idx").cast(pl.UInt32).alias("_qi"),
                         pl.col("b_idx").cast(pl.UInt32).alias("_di"),
                         "n_subs", "score")
            .join(q, on="_qi", how="inner")
            .join(d.select(["_di", *keep, *genes]), on="_di", how="inner"))

    for dbcol in genes:
        qcol = V_CALL if dbcol == db_v else J_CALL
        hits = hits.filter(_gene(qcol) == _gene(dbcol))
    return hits.drop("_qi", "_di", *genes)


def _gene(col: str) -> pl.Expr:
    return pl.col(col).str.split("*").list.first().str.split(",").list.first()


#: Amino-acid junctions the search engine can index: the 20 residues and nothing else.
_PRODUCTIVE = r"^[ACDEFGHIKLMNPQRSTVWY]+$"


def _productive(df: pl.DataFrame, col: str, what: str) -> pl.DataFrame:
    """Drop non-productive junctions, warning once with the count."""
    keep = df.filter(pl.col(col).str.contains(_PRODUCTIVE))
    dropped = df.height - keep.height
    if dropped:
        import warnings
        warnings.warn(f"annotate: dropped {dropped:,} non-productive {what} junction(s) "
                      "(stop codon, out of frame, or ambiguous residue)", stacklevel=3)
    return keep


def collapse_families(hits: pl.DataFrame, *, scope: str = "1,0,0,1", match_v: bool = True,
                      match_j: bool = True, junction_col: str = JUNCTION_AA,
                      threads: int = 0) -> pl.DataFrame:
    """Add a ``family_id`` collapsing edit-scope-neighbouring matched clonotypes into one unit.

    A convergent family is one observation, not fifty. Counting its members separately is the
    single largest source of false confidence in an annotation table -- the members are neighbours
    *by construction*, so they are not independent draws and every count-based test built on them is
    anti-conservative.

    Apply this to **both** hit lists with identical settings and pass ``unit="family_id"`` to
    :func:`epitope_enrichment`; applying it to one side only compares families against clonotypes.
    Only matched clonotypes are clustered, which is why this is cheap even against a 1e6 control.
    """
    from .cluster import communities
    from .graph import edges as build_edges

    if hits.is_empty():
        return hits.with_columns(pl.lit(None, pl.Int64).alias("family_id"))
    nodes = (hits.select([junction_col, V_CALL, J_CALL]).unique(maintain_order=True)
             if match_v or match_j else hits.select(junction_col).unique(maintain_order=True))
    e = build_edges(nodes, scope=scope, match_v=match_v, match_j=match_j, threads=threads)
    labels = communities(e, nodes.height, method="components")
    nodes = nodes.with_columns(pl.Series("family_id", labels.astype("int64")))
    return hits.join(nodes, on=list(nodes.columns[:-1]), how="left")


# ------------------------------------------------------------------------------------ enrichment

def _counts(hits: pl.DataFrame, unit: str, by: str) -> "tuple[pl.DataFrame, int]":
    """Distinct units per ``by`` value, and distinct units matching anything."""
    if hits.is_empty():
        return pl.DataFrame(schema={by: pl.Utf8, "n": pl.UInt32}), 0
    per = hits.group_by(by).agg(pl.col(unit).n_unique().alias("n"))
    return per, int(hits[unit].n_unique())


def epitope_enrichment(hits: pl.DataFrame, control_hits: pl.DataFrame, *,
                       unit: str = JUNCTION_AA, by: str = "epitope",
                       db: "pl.DataFrame | None" = None, min_db_size: int = 10,
                       test: str = "beta-binomial", pseudocount: float = 0.5,
                       fdr: float = 0.05) -> pl.DataFrame:
    """Test each epitope's share of the sample's VDJdb hits against a control repertoire's.

    Both sides are conditioned on *having matched*: the denominator is the number of units that
    matched any database record, so sequencing depth and the sample's overall annotation rate
    cancel and only composition is compared.

    Args:
        hits: :func:`annotate` output for the sample.
        control_hits: :func:`annotate` output for a control repertoire, produced with the
            **identical** database, scope and ``hla``. This is the null; there is no default,
            because a null computed under different restrictions is silently wrong.
        unit: What to count. ``"junction_aa"`` (default) counts clonotypes; ``"motif_id"`` counts
            paratope motifs, which removes the within-family correlation that makes the
            per-clonotype test anti-conservative.
        by: Grouping column -- ``"epitope"``, or ``"cid"`` to test VDJdb motif clusters,
            ``"antigen_species"`` for a coarser read.
        db: The database frame, used only for ``db_unique`` and the ``min_db_size`` cutoff. Without
            it every group is tested.
        min_db_size: Skip groups the database holds fewer than this many distinct junctions for.
            Below ~10 records neither side can be estimated; ``vdjdb-web`` uses the same cutoff.
        test: ``"beta-binomial"`` (default) or ``"binomial"`` (the large-control limit).
        pseudocount: Jeffreys 0.5 on the control counts, and Haldane-Anscombe on the odds ratio.
        fdr: Reported for convenience as ``significant``; ``q_value`` is always Benjamini-Hochberg
            over the tested groups.

    Returns:
        One row per group: ``<by>``, the group's ``mhc_a``/``mhc_class``/``antigen_species``
        where ``db`` supplies them, then ``db_unique, n_hit, n_matched, freq, control_hit,
        control_matched, control_freq, expected, log_odds, log_odds_lo, log_odds_hi, p_value,
        q_value, significant``, sorted by ``p_value``. ``log_odds`` is base 2 and
        Haldane-corrected; its 95% interval uses the Woolf standard error.
    """
    from ..biomarker.stats import fdr_bh

    if test not in ("beta-binomial", "binomial"):
        raise ValueError("test must be 'beta-binomial' or 'binomial'")
    for name, frame in (("hits", hits), ("control_hits", control_hits)):
        for c in (unit, by):
            if c not in frame.columns:
                raise ValueError(f"{name} has no {c!r} column (unit/by must exist on both sides)")

    per, n_matched = _counts(hits, unit, by)
    cper, c_matched = _counts(control_hits, unit, by)
    if n_matched == 0 or c_matched == 0:
        raise ValueError("one side matched nothing; check the scope and that both sides used the "
                         "same database")

    t = (per.rename({"n": "n_hit"})
         .join(cper.rename({"n": "control_hit"}), on=by, how="full", coalesce=True)
         .with_columns(pl.col("n_hit").fill_null(0).cast(pl.Int64),
                       pl.col("control_hit").fill_null(0).cast(pl.Int64)))

    db_cols = db.columns if db is not None else []
    meta = [c for c in ("mhc_a", "mhc_class", "antigen_species") if c in db_cols and c != by]
    if db is not None:
        junction = "cdr3" if "cdr3" in db.columns else JUNCTION_AA
        size = db.group_by(by).agg(pl.col(junction).n_unique().alias("db_unique"),
                                   *[pl.col(c).mode().first() for c in meta])
        t = t.join(size, on=by, how="left").with_columns(pl.col("db_unique").fill_null(0))
        t = t.filter(pl.col("db_unique") >= min_db_size)
    else:
        t = t.with_columns(pl.lit(None, pl.UInt32).alias("db_unique"))
    t = t.filter(pl.col("n_hit") > 0)
    if t.is_empty():
        return t.with_columns(pl.lit(None, pl.Float64).alias("p_value"))

    k = t["n_hit"].to_numpy().astype(float)
    ck = t["control_hit"].to_numpy().astype(float)
    a = ck + pseudocount
    b = np.maximum(c_matched - ck, 0.0) + pseudocount
    p0 = a / (a + b)

    if test == "beta-binomial":
        from scipy.stats import betabinom
        p = betabinom.sf(k - 1, n_matched, a, b)
    else:
        from scipy.stats import binom
        p = binom.sf(k - 1, n_matched, p0)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    # Haldane-Anscombe odds ratio of "is this group" among matched units, sample vs control.
    ka, kb = k + pseudocount, max(n_matched, 1) - k + pseudocount
    lor = np.log2((ka / kb) * (b / a))
    se = np.sqrt(1 / ka + 1 / kb + 1 / a + 1 / b) / _LN2
    q = fdr_bh(p)

    return (t.with_columns(
        pl.lit(n_matched, pl.Int64).alias("n_matched"),
        pl.lit(c_matched, pl.Int64).alias("control_matched"),
        pl.Series("freq", k / n_matched),
        pl.Series("control_freq", p0),
        pl.Series("expected", n_matched * p0),
        pl.Series("log_odds", lor),
        pl.Series("log_odds_lo", lor - 1.96 * se),
        pl.Series("log_odds_hi", lor + 1.96 * se),
        pl.Series("p_value", p), pl.Series("q_value", q),
        pl.Series("significant", q < fdr))
        .select(by, *meta, "db_unique", "n_hit", "n_matched", "freq", "control_hit",
                "control_matched", "control_freq", "expected", "log_odds", "log_odds_lo",
                "log_odds_hi", "p_value", "q_value", "significant")
        .sort("p_value"))


def hla_enrichment(hits: pl.DataFrame, control_hits: pl.DataFrame, *, hla: "str | list",
                   unit: str = JUNCTION_AA) -> pl.DataFrame:
    """One 2x2: are the sample's hits enriched for epitopes the **donor** can present?

    This is the test that separates a real response from public-sequence background, and it is the
    only way to read an HLA claim off an annotation table. Both sides are counted over the same
    unrestricted database, so the comparison is *sample vs control* in how much of their matching
    lands on donor-presentable epitopes -- not the raw agreement rate, which is set by VDJdb's own
    composition (HLA-A*02 epitopes dominate it) and is therefore uninformative on its own.

    Args:
        hits: :func:`annotate` output for the sample, with ``hla=None`` (unrestricted).
        control_hits: the same for a control repertoire.
        hla: The donor's typing.
        unit: What to count, as in :func:`epitope_enrichment`.

    Returns:
        One row: ``n_hit_hla, n_matched, control_hit_hla, control_matched, freq, control_freq,
        odds_ratio, log_odds, p_value``. The p-value is Fisher's exact, one-sided greater.
    """
    from ..biomarker.stats import fisher_p

    donor = parse_hla(hla)
    cols = tuple(c for c in ("mhc_a", "mhc_b") if c in hits.columns)
    if not cols:
        raise ValueError("hits carry no mhc_a/mhc_b column")

    def tally(h):
        m = h.with_columns(hla_expr(donor, cols).alias("_hla"))
        return (int(m.filter("_hla")[unit].n_unique()), int(m[unit].n_unique()))

    k, n = tally(hits)
    ck, cn = tally(control_hits)
    if n == 0 or cn == 0:
        raise ValueError(f"nothing to compare: {n} sample and {cn} control units matched")
    a, b, c, d = float(k), float(n - k), float(ck), float(cn - ck)
    lor = math.log2(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)))
    p = float(fisher_p(np.array([a]), np.array([b]), np.array([c]), np.array([d]),
                       alternative="greater")[0])
    return pl.DataFrame({
        "n_hit_hla": [k], "n_matched": [n], "control_hit_hla": [ck], "control_matched": [cn],
        "freq": [k / n if n else float("nan")], "control_freq": [ck / cn if cn else float("nan")],
        "odds_ratio": [2.0 ** lor], "log_odds": [lor], "p_value": [p]})


def _demo() -> None:
    """Self-check: a planted epitope is enriched, and a control-matched one is not."""
    rng = np.random.default_rng(0)
    aa = list("ACDEFGHIKLMNPQRSTVWY")

    pool = ["CASS" + "".join(rng.choice(aa, 6)) + "EQYF" for _ in range(300)]
    planted = ["CASSPL" + a + "NTEQYF" for a in aa]

    db = pl.DataFrame({"cdr3": pool + planted,
                       "epitope": ["BACKGROUND"] * len(pool) + ["PLANTED"] * len(planted),
                       "mhc_a": ["HLA-B*07:02"] * len(pool) + ["HLA-A*02:01"] * len(planted),
                       "mhc_b": ["B2M"] * (len(pool) + len(planted)),
                       "mhc_class": ["MHCI"] * (len(pool) + len(planted))})
    sample = pl.DataFrame({JUNCTION_AA: list(rng.choice(pool, 200, replace=False)) + planted[:15]})
    control = pl.DataFrame({JUNCTION_AA: list(rng.choice(pool, 200, replace=False))})

    h, ch = annotate(sample, db), annotate(control, db)
    e = epitope_enrichment(h, ch, db=db)
    row = e.filter(pl.col("epitope") == "PLANTED").row(0, named=True)
    assert row["p_value"] < 1e-4, row
    assert row["log_odds"] > 2, row
    bg = e.filter(pl.col("epitope") == "BACKGROUND")
    assert bg.is_empty() or bg["p_value"][0] > 0.05, bg
    # The Beta-Binomial must be strictly the more conservative of the two: an epitope the control
    # never hit is exactly where a plain Binomial invents certainty out of a zero count.
    eb = epitope_enrichment(h, ch, db=db, test="binomial")
    assert eb.filter(pl.col("epitope") == "PLANTED")["p_value"][0] < row["p_value"], eb

    assert hla_matches("HLA-A*02:01", parse_hla("A*02"))
    assert hla_matches("HLA-A*02", parse_hla("A*02:01"))
    assert not hla_matches("B2M", parse_hla("A*02:01"))
    assert annotate(sample, db, hla="A*02:01")["epitope"].unique().to_list() == ["PLANTED"]
    g = hla_enrichment(h, ch, hla="A*02:01")
    assert g["log_odds"][0] > 1 and g["p_value"][0] < 0.05, g
    print(f"enrich: PLANTED log-odds {row['log_odds']:.2f}, p {row['p_value']:.2e}; "
          f"HLA log-odds {g['log_odds'][0]:.2f}")


if __name__ == "__main__":
    _demo()
