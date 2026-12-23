"""Family-resolved site frequency spectra for somatic hypermutation.

A repertoire-wide mutation frequency says how much a sample hypermutated. It does not say
whether a family's mutations are *shared* -- carried by most of its members, so they arose
early and every later cell inherited them -- or *private* to single members. That shape is what
a site frequency spectrum reports, and it is the quantity longitudinal and germinal-centre work
reads.

Three things this module keeps apart, each because collapsing it loses a real distinction:

**A mutation is a position AND a pair of bases.** ``(position, ancestral_base, derived_base)``
is the identity. Two members carrying different derived bases at one position are two
mutations, not one site mutated twice, and pooling them would report a frequency no single
substitution has.

**The denominator is per site, not per family.** A position only some members cover is
measured on only those members. ``n_callable`` travels with every row so a frequency of 1.0
on two covered members is never mistaken for one on forty.

**A weight is not a count of sequences.** Unique-sequence presence, reads, UMIs and cells give
four different spectra of the same family, and each is its own column
(:data:`~vdjtools.lineage.schema.WEIGHT_COLUMNS`). Nothing here sums them or picks one.

The **root** is recorded in the output, because it changes what a mutation is. Against the
germline, every substitution the family ever accumulated is a mutation, and a position fixed in
the whole family has frequency 1. Against the family's most recent common ancestor the fixed
ones vanish and only the within-family variation is left -- which is the right root for asking
how a family diversified, and the wrong one for asking how far it is from germline.

Nothing here is the published piN/piS or any named paper's recipe: those carry their own
pseudocount and opportunity conventions, and a mode named after a paper that has not been
checked against that paper's own code would be a borrowed constant wearing the paper's name.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from .mutations import IMGT_V_REGIONS, profile
from .schema import WEIGHT_COLUMNS
from .trees import lineage_tree

#: Where mutations are counted from. Both are exact; they answer different questions.
ROOTS = ("germline", "mrca")

#: The four unambiguous bases as byte codes, for the array comparisons below.
_ACGT = np.frombuffer(b"ACGT", dtype=np.uint8)

_SITE_SCHEMA = {
    "clone_id": pl.String, "position": pl.Int64, "region": pl.String,
    "ancestral_base": pl.String, "derived_base": pl.String, "rs_class": pl.String,
    "root": pl.String, "n_sequences": pl.Int64, "n_callable": pl.Int64,
    "n_family": pl.Int64, "frequency": pl.Float64,
}


def mrca_sequences(df: pl.DataFrame, *, clone_column: str = "clone_id",
                   sequence_column: str = "sequence_alignment",
                   germline_column: str = "germline_alignment",
                   id_column: str = "sequence_id") -> dict[str, str]:
    """Each family's most recent common ancestor, as a sequence.

    Built on the germline-rooted minimum spanning tree, so the MRCA is the lowest node whose
    subtree holds every observed member. On that topology every node is either the germline or
    a sequence somebody actually read, which is why the answer carries **no reconstructed and
    no ambiguous bases** -- a parsimony ancestor would, and an ambiguity in the root of a
    spectrum would silently drop the sites it covers.

    A family whose members do not all descend from one observed sequence has the germline as
    its MRCA, which is the correct answer and not a failure.
    """
    out: dict[str, str] = {}
    for (key,), group in df.group_by(clone_column, maintain_order=True):
        germlines = set(group[germline_column].drop_nulls().to_list())
        if len(germlines) != 1:
            raise ValueError(
                f"clone {key!r} has {len(germlines)} distinct germline sequences; a family's "
                "mutations are only comparable against one ancestral sequence")
        tree = lineage_tree(group[sequence_column].to_list(), germlines.pop(),
                            ids=group[id_column].to_list(), clone_id=str(key), method="mst")
        children = tree.children()
        observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
        seqs = tree.sequences()

        def n_observed(node: str) -> int:
            return int(bool(observed[node])) + sum(n_observed(k) for k in children[node])

        total = n_observed(tree.root)
        node = tree.root
        while True:
            below = [k for k in children[node] if n_observed(k) == total]
            if len(below) != 1:
                break
            node = below[0]
        out[str(key)] = seqs[node]
    return out


def site_spectrum(df: pl.DataFrame, *, clone_column: str = "clone_id", root: str = "germline",
                  regions=IMGT_V_REGIONS, max_position: int | None = None,
                  id_column: str = "sequence_id",
                  sequence_column: str = "sequence_alignment",
                  germline_column: str = "germline_alignment") -> pl.DataFrame:
    """One row per distinct mutation in each clonal family, with its own callable denominator.

    ``frequency`` is ``n_sequences / n_callable``: the share of the members that could have
    been measured at this position which carry this exact substitution. ``n_family`` is the
    family's size, so a reader can see at once how much of it the denominator covers.

    Any of :data:`~vdjtools.lineage.schema.WEIGHT_COLUMNS` present in ``df`` adds three more
    columns -- ``<weight>_carrying``, ``<weight>_callable`` and ``<weight>_frequency`` -- and
    the unweighted columns are untouched. Reads, UMIs and cells are never summed together and
    none of them replaces the sequence count.

    ``rs_class`` is the replacement/silent call, and the whole family shares it: it is decided
    from the germline codon with this one position substituted, so it is a property of
    ``(germline codon, position, derived base)`` and cannot differ between carriers. It is
    null exactly when the germline codon could not be read -- never because two carriers
    disagreed, which the function checks and refuses rather than resolving.

    A family whose rows carry different germlines is refused by name. The ancestral base is
    half of a mutation's identity, so rows called against two germlines are not the same
    measurement, and nothing here can repair that.
    """
    if root not in ROOTS:
        raise ValueError(f"root must be one of {ROOTS}, got {root!r}")
    for col in (clone_column, id_column, sequence_column, germline_column):
        if col not in df.columns:
            raise ValueError(f"missing column {col!r}; have {df.columns}")

    if df[id_column].n_unique() != df.height:
        dup = (df.group_by(id_column).agg(pl.len().alias("k")).filter(pl.col("k") > 1)
                 [id_column].to_list())
        raise ValueError(
            f"{len(dup)} repeated {id_column} value(s), e.g. {dup[:3]}; every count here is a "
            "join on it, so a repeat multiplies that sequence's mutations into every family "
            "it appears under. Give each observation its own id, or read the input with "
            "`read_lineage`, which refuses this at the door")

    repeated = (df.group_by(clone_column)
                  .agg(pl.col(germline_column).n_unique().alias("k"))
                  .filter(pl.col("k") > 1))
    if repeated.height:
        raise ValueError(
            f"clone(s) {repeated[clone_column].to_list()[:3]} carry more than one germline; a "
            "mutation's identity includes its ancestral base, so rows called against two "
            "germlines are not measurements of the same site")

    work = df
    if root == "mrca":
        ancestors = mrca_sequences(df, clone_column=clone_column,
                                   sequence_column=sequence_column,
                                   germline_column=germline_column, id_column=id_column)
        work = df.with_columns(
            pl.col(clone_column).cast(pl.String).replace_strict(ancestors)
            .alias(germline_column))

    renamed = work.rename({id_column: "sequence_id", sequence_column: "sequence_alignment",
                           germline_column: "germline_alignment"}) \
        if (id_column, sequence_column, germline_column) != \
           ("sequence_id", "sequence_alignment", "germline_alignment") else work
    tables = profile(renamed, regions=regions, max_position=max_position)

    clone_of = work.select(pl.col(id_column).alias("sequence_id"),
                           pl.col(clone_column).cast(pl.String).alias("clone_id"))
    present = [w for w in WEIGHT_COLUMNS if w in df.columns]
    weights = work.select(pl.col(id_column).alias("sequence_id"),
                          *[pl.col(w).cast(pl.Float64) for w in present]) if present else None

    sizes = clone_of.group_by("clone_id").agg(pl.len().alias("n_family"))

    muts = tables["mutations"].join(clone_of, on="sequence_id", how="inner")
    if weights is not None:
        muts = muts.join(weights, on="sequence_id", how="left")
    numerator = muts.group_by("clone_id", "position", "region", "germline_base",
                              "observed_base").agg(
        pl.col("sequence_id").n_unique().alias("n_sequences"),
        pl.col("rs_class").drop_nulls().first().alias("rs_class"),
        pl.col("rs_class").drop_nulls().n_unique().alias("_n_rs"),
        *[pl.col(w).sum().alias(f"{w}_carrying") for w in present])
    disagreeing = numerator.filter(pl.col("_n_rs") > 1)
    if disagreeing.height:
        raise AssertionError(
            "replacement/silent disagrees between carriers of one site, which is impossible "
            "for one germline codon and one derived base: "
            f"{disagreeing.head(3).select('clone_id', 'position').rows()}")
    numerator = numerator.drop("_n_rs")

    opp = tables["opportunities"].filter(pl.col("callable")) \
                                 .join(clone_of, on="sequence_id", how="inner")
    if weights is not None:
        opp = opp.join(weights, on="sequence_id", how="left")
    denominator = opp.group_by("clone_id", "position").agg(
        pl.col("sequence_id").n_unique().alias("n_callable"),
        *[pl.col(w).sum().alias(f"{w}_callable") for w in present])

    out = (numerator.join(denominator, on=["clone_id", "position"], how="left")
           .join(sizes, on="clone_id", how="left")
           .rename({"germline_base": "ancestral_base", "observed_base": "derived_base"})
           .with_columns(pl.lit(root).alias("root"),
                         (pl.col("n_sequences") / pl.col("n_callable")).alias("frequency"),
                         *[(pl.col(f"{w}_carrying") / pl.col(f"{w}_callable"))
                           .alias(f"{w}_frequency") for w in present]))
    bad = out.filter(pl.col("n_callable").is_null() |
                     (pl.col("n_callable") < pl.col("n_sequences")))
    if bad.height:
        raise AssertionError(
            f"{bad.height} site(s) carry more mutated sequences than callable ones, so the "
            "mutation and opportunity tables disagree about the mask: "
            f"{bad.head(3).select('clone_id', 'position').rows()}")
    order = [*_SITE_SCHEMA, *[f"{w}{s}" for w in present
                              for s in ("_carrying", "_callable", "_frequency")]]
    return (out.select(order).cast(dict(_SITE_SCHEMA))
               .sort("clone_id", "position", "derived_base"))


def branch_events(trees) -> pl.DataFrame:
    """How many times each substitution arose on the tree, rather than how many members carry it.

    A mutation shared by thirty members of one family may have arisen once, early, and been
    inherited; the same mutation in two members of two separate subtrees arose twice. The site
    spectrum counts **presence**, which is the right denominator for a frequency and the wrong
    one for a rate of mutation. This counts the edges that change the base, which is the
    parsimony answer on the topology it is given.

    Joins to :func:`site_spectrum` on ``clone_id``, ``position``, ``ancestral_base`` and
    ``derived_base`` -- except that an event's ancestral base is the **parent node's** base,
    which on a path of successive mutations at one position is not the germline's. Those rows
    simply do not join, and that is the information: the site mutated more than once along one
    lineage.

    An edge whose parent carries an ambiguity at a position is counted in
    ``n_ambiguous_edges`` and in no event. A reconstructed ancestor that could not be decided
    there is not evidence of a change.
    """
    from .trees import LineageTree, _matrix
    group = [trees] if isinstance(trees, LineageTree) else (
        list(trees.values()) if isinstance(trees, dict) else list(trees))
    clones: list[str] = []
    positions: list[np.ndarray] = []
    anc: list[np.ndarray] = []
    der: list[np.ndarray] = []
    amb_clone: list[str] = []
    amb_pos: list[np.ndarray] = []
    for tree in group:
        if not tree.edges.height:
            continue
        seqs = tree.sequences()
        # One comparison over the whole edge list rather than a Python loop per position:
        # an edge table of E edges over a W-nucleotide alignment is E x W characters, and at
        # a 312 nt V region that loop is the whole cost of the function.
        parent = _matrix([seqs[p] for p in tree.edges["parent"]])
        child = _matrix([seqs[c] for c in tree.edges["child"]])
        known = np.isin(parent, _ACGT) & np.isin(child, _ACGT)
        changed = parent != child
        rows, cols = np.nonzero(changed & known)
        clones.append(tree.clone_id)
        positions.append(cols + 1)
        anc.append(parent[rows, cols])
        der.append(child[rows, cols])
        a_rows, a_cols = np.nonzero(changed & ~known)
        amb_clone.append(tree.clone_id)
        amb_pos.append(a_cols + 1)

    schema = {"clone_id": pl.String, "position": pl.Int64, "ancestral_base": pl.String,
              "derived_base": pl.String}
    events = pl.DataFrame({
        "clone_id": [c for c, p in zip(clones, positions) for _ in range(len(p))],
        "position": np.concatenate(positions) if positions else np.zeros(0, dtype=np.int64),
        "ancestral_base": np.concatenate(anc).view("S1").astype(str) if anc else [],
        "derived_base": np.concatenate(der).view("S1").astype(str) if der else [],
    }, schema=schema).group_by(list(schema)).agg(pl.len().cast(pl.Int64).alias("n_events"))
    amb = pl.DataFrame({
        "clone_id": [c for c, p in zip(amb_clone, amb_pos) for _ in range(len(p))],
        "position": np.concatenate(amb_pos) if amb_pos else np.zeros(0, dtype=np.int64),
    }, schema={"clone_id": pl.String, "position": pl.Int64}) \
        .group_by("clone_id", "position").agg(pl.len().cast(pl.Int64)
                                              .alias("n_ambiguous_edges"))
    return (events.join(amb, on=["clone_id", "position"], how="left")
                  .with_columns(pl.col("n_ambiguous_edges").fill_null(0))
                  .sort("clone_id", "position", "derived_base"))


def spectrum_bins(sites: pl.DataFrame, *, bins: int = 20, by: tuple[str, ...] = (),
                  column: str = "frequency") -> pl.DataFrame:
    """Bin a site spectrum into equal-width frequency bins, with 1.0 inside the last one.

    ``bins`` bins over ``[0, 1]``. A site at frequency exactly 1 -- fixed in every member that
    covers the position, which is the single most informative value in the spectrum -- belongs
    to the last bin, not past the edge of the table, so the last bin is closed on both sides
    and every other is half-open.

    ``by`` groups the bins, typically by ``("clone_id",)``. Bins with no sites are present with
    a count of 0: a spectrum with a hole at one frequency is a shape, and a table that simply
    omits the row makes it invisible to anything that plots or joins it.
    """
    if bins < 1:
        raise ValueError(f"bins must be at least 1, got {bins}")
    if column not in sites.columns:
        raise ValueError(f"no column {column!r}; have {sites.columns}")
    values = sites[column].to_numpy() if sites.height else np.zeros(0)
    if sites.height and (np.nanmin(values) < 0 or np.nanmax(values) > 1):
        raise ValueError(f"{column!r} is outside [0, 1]; it is not a frequency")
    index = np.minimum((np.nan_to_num(values, nan=-1.0) * bins).astype(np.int64), bins - 1)
    tagged = sites.with_columns(pl.Series("bin_index", index, dtype=pl.Int64)) \
                  .filter(pl.col(column).is_not_null())

    edges = pl.DataFrame({"bin_index": np.arange(bins, dtype=np.int64),
                          "lower": np.arange(bins) / bins,
                          "upper": (np.arange(bins) + 1) / bins})
    groups = tagged.select(list(by)).unique() if by else pl.DataFrame({"_": [0]})
    grid = groups.join(edges, how="cross")
    counted = tagged.group_by([*by, "bin_index"]).agg(pl.len().alias("n_sites"))
    out = (grid.join(counted, on=[*by, "bin_index"], how="left")
               .with_columns(pl.col("n_sites").fill_null(0))
               .sort([*by, "bin_index"]))
    return out.drop("_") if not by else out


#: How an opportunity is counted when a mutation is classified replacement or silent. Each
#: callable position opens three substitutions; ``n_synonymous`` of them leave the amino acid
#: alone, so the position contributes ``n_synonymous / 3`` silent and the rest replacement
#: opportunity. That is the per-site form of the Nei-Gojobori convention
#: (doi:10.1093/oxfordjournals.molbev.a040410), counted here from the germline codon with one
#: position substituted -- the same codon the ``rs_class`` of a mutation is decided from, so
#: numerator and denominator cannot disagree about what a replacement is.
OPPORTUNITY_CONVENTION = "nei-gojobori-per-site"


def clone_opportunities(df: pl.DataFrame, *, clone_column: str = "clone_id",
                        regions=IMGT_V_REGIONS, max_position: int | None = None,
                        id_column: str = "sequence_id",
                        sequence_column: str = "sequence_alignment",
                        germline_column: str = "germline_alignment") -> pl.DataFrame:
    """One row per ``(clone, position)`` that at least one member could be measured at.

    The denominator side of :func:`spectrum_selection`, on the same basis as
    :func:`site_spectrum`'s numerator: a distinct mutation is counted once however many
    members carry it, so a position is counted once however many members cover it.
    ``n_callable`` travels with the row, so a position one member covers is never mistaken for
    one the whole family covers.

    ``n_synonymous`` is a property of the germline codon, and a family has one germline, so it
    is constant across the members of a ``(clone, position)`` -- which this checks rather than
    assumes.
    """
    renamed = df.rename({id_column: "sequence_id", sequence_column: "sequence_alignment",
                         germline_column: "germline_alignment"}) \
        if (id_column, sequence_column, germline_column) != \
           ("sequence_id", "sequence_alignment", "germline_alignment") else df
    opportunities = profile(renamed, regions=regions, max_position=max_position)["opportunities"]
    clone_of = df.select(pl.col(id_column).alias("sequence_id"),
                         pl.col(clone_column).cast(pl.String).alias("clone_id"))
    out = (opportunities.filter(pl.col("callable"))
           .join(clone_of, on="sequence_id", how="inner")
           .group_by("clone_id", "position", "region").agg(
               pl.col("sequence_id").n_unique().alias("n_callable"),
               pl.col("n_synonymous").first().cast(pl.Float64).alias("n_synonymous"),
               pl.col("n_synonymous").n_unique().alias("_k")))
    disagreeing = out.filter(pl.col("_k") > 1)
    if disagreeing.height:
        raise AssertionError(
            "the synonymous-alternative count disagrees between members of one (clone, "
            "position), which one germline codon cannot produce: "
            f"{disagreeing.head(3).select('clone_id', 'position').rows()}")
    return out.drop("_k").sort("clone_id", "position")


def spectrum_selection(sites: pl.DataFrame, opportunities: pl.DataFrame, *, bins: int = 5,
                       by: tuple[str, ...] = (), pseudocount: float = 0.0,
                       column: str = "frequency") -> pl.DataFrame:
    """Replacement and silent rates per frequency bin, each against its own opportunity.

    A raw replacement-to-silent ratio is not a selection read-out, because the two have
    different opportunity: most positions can be changed to a different amino acid more easily
    than to the same one. Dividing each count by its own opportunity
    (:data:`OPPORTUNITY_CONVENTION`) is what makes ``pi_n_pi_s`` comparable between bins, and
    binning by frequency is what separates the mutations a family fixed early from the ones
    single members carry.

    ``bins`` equal-width frequency bins over ``[0, 1]``, with 1.0 inside the last one, exactly
    as :func:`spectrum_bins` cuts them. ``by`` groups them further, typically by
    ``("clone_id",)`` or ``("region",)``; every grouping column must be in **both** tables,
    since the opportunity has to be restricted to the same sites the counts came from.

    ``pseudocount`` is added to both counts before the ratio, and is reported in the output
    rather than described here, because a ratio computed with one is not the same quantity as
    a ratio computed without. It defaults to **0**, where a bin with no silent mutation gets a
    null ``pi_n_pi_s`` rather than an infinity -- a refusal, not a borrowed value. A class with
    no opportunity at all in the bin gets a null rate for the same reason: ``0/0`` is a NaN that
    travels through a join and a mean as though it were a measurement.

    **This is not a reproduction of any published analysis and is not named after one.** The
    opportunity convention is a published method and is cited where it is defined; the bin
    count, the pseudocount and the root are the caller's, and all three travel in the output
    so that two tables are never compared across a convention they do not share.
    """
    if bins < 1:
        raise ValueError(f"bins must be at least 1, got {bins}")
    if pseudocount < 0.0:
        raise ValueError("pseudocount must be non-negative")
    for name, table, needed in (("sites", sites, {"clone_id", "position", "rs_class", column}),
                                ("opportunities", opportunities,
                                 {"clone_id", "position", "n_synonymous"})):
        missing = needed - set(table.columns)
        if missing:
            raise ValueError(
                f"{name} is missing {sorted(missing)}; it should be the table "
                f"{'site_spectrum' if name == 'sites' else 'clone_opportunities'} returns")
    for key in by:
        for name, table in (("sites", sites), ("opportunities", opportunities)):
            if key not in table.columns:
                raise ValueError(f"grouping column {key!r} is not in {name}")

    counted = (spectrum_bins(sites.filter(pl.col("rs_class").is_not_null()),
                             bins=bins, by=(*by, "rs_class"), column=column)
               .pivot(on="rs_class", index=[*by, "bin_index", "lower", "upper"],
                      values="n_sites")
               if sites.height else pl.DataFrame())
    grid = (opportunities.select(list(by)).unique() if by else pl.DataFrame({"_": [0]})).join(
        pl.DataFrame({"bin_index": np.arange(bins, dtype=np.int64),
                      "lower": np.arange(bins) / bins,
                      "upper": (np.arange(bins) + 1) / bins}), how="cross")
    if not by:
        grid = grid.drop("_")
    if counted.height:
        for rs in ("R", "S"):
            if rs not in counted.columns:
                counted = counted.with_columns(pl.lit(0, dtype=pl.Int64).alias(rs))
        grid = grid.join(counted.select(*by, "bin_index",
                                        pl.col("R").alias("n_replacement"),
                                        pl.col("S").alias("n_silent")),
                         on=[*by, "bin_index"], how="left")
    else:
        grid = grid.with_columns(pl.lit(None, dtype=pl.Int64).alias("n_replacement"),
                                 pl.lit(None, dtype=pl.Int64).alias("n_silent"))

    # One opportunity per (clone, position), split between the two classes by the germline
    # codon -- the denominator does not depend on the bin, which is why a bin's ratio is
    # comparable with any other bin's.
    share = opportunities.with_columns(
        (pl.col("n_synonymous") / 3.0).alias("_silent")).with_columns(
        (1.0 - pl.col("_silent")).alias("_replacement"))
    totals = (share.group_by(list(by)).agg(pl.col("_replacement").sum(), pl.col("_silent").sum())
              if by else share.select(pl.col("_replacement").sum(), pl.col("_silent").sum()))
    out = (grid.join(totals, on=list(by), how="left") if by else grid.join(totals, how="cross"))
    return (out.with_columns(pl.col("n_replacement", "n_silent").fill_null(0))
            .with_columns(
                pl.col("_replacement").alias("opportunities_replacement"),
                pl.col("_silent").alias("opportunities_silent"),
                # A class with no opportunity in the bin is not estimable, and 0/0 is a NaN that
                # travels as a number. Null is the answer, as it is for a zero pi_s below.
                pl.when(pl.col("_replacement") > 0.0)
                .then((pl.col("n_replacement") + pseudocount) / pl.col("_replacement"))
                .otherwise(None).alias("pi_n"),
                pl.when(pl.col("_silent") > 0.0)
                .then((pl.col("n_silent") + pseudocount) / pl.col("_silent"))
                .otherwise(None).alias("pi_s"))
            .with_columns(
                pl.when(pl.col("pi_s") > 0.0)
                .then(pl.col("pi_n") / pl.col("pi_s"))
                .otherwise(None).alias("pi_n_pi_s"),
                pl.lit(float(pseudocount)).alias("pseudocount"),
                pl.lit(OPPORTUNITY_CONVENTION).alias("opportunity_convention"),
                pl.lit(column).alias("frequency_column"))
            .drop("_replacement", "_silent")
            .sort([*by, "bin_index"]))
