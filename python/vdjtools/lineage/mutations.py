"""Site- and region-resolved somatic hypermutation profiles from aligned sequences.

:mod:`vdjtools.stats.shm` summarises ``v_identity`` and says so: it cannot name a mutated site,
classify a replacement, or weigh a germline context. This module produces the two tables every
mutation-level B-cell statistic divides one by the other:

``mutations``
    one row per observed substitution, with its position, region, codon context and whether it
    replaces the amino acid;
``opportunities``
    one row per **callable** position -- the denominator. A rate computed against alignment
    length rather than against callable positions silently counts uncovered and ambiguous sites
    as evidence of no mutation.

Two rules carry most of the correctness here.

**An ambiguity is uncertainty, not a base.** The canonical reader rewrites every IUPAC ambiguity
to ``A`` (``io.schema._AMBIGUOUS_TO_A``), which is harmless housekeeping for a T-cell receptor and
manufactures evidence for a B-cell one: a germline ``G`` under a read that called ``N`` becomes an
observed ``A``, a transversion that was never sequenced, biased toward ``->A`` -- which is toward
exactly the W/A hotspot signature a targeting model is meant to measure. Nothing here is
normalised: a position whose observed base is not an unambiguous ACGT is removed from the
numerator **and** from the denominator, with ``mask_reason = "observed_ambiguous"``.

**Where the mutations come from is a named choice, never a guess.** ``source="alignment"`` diffs
``sequence_alignment`` against ``germline_alignment``, which is correct for a standard AIRR file
whose germline alignment is a germline. ``source="mutations"`` parses arda's ``v_mutations`` /
``j_mutations``, which are already scoped to the framework. **The two must not be swapped**: arda's
alignment strings carry the scaffold's N-pad and constant region, so diffing them attributes
20.1 % of the mismatches found to a germline that is not there (``arda.annotate.transfer``). This
module refuses to pick for you when the input could support either.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from .schema import GAP_CHARACTERS

#: IMGT unique numbering, V region, in **nucleotides**, 1-based closed. Derived from the codon
#: boundaries FR1 1-26, CDR1 27-38, FR2 39-55, CDR2 56-65, FR3 66-104, so a region break always
#: falls on a codon break and a codon is never split between two regions.
#:
#: **Verified against shazam's ``IMGT_V_BY_REGIONS`` on 2026-12-17: all 312 positions agree.**
#: That object reports ``seqLength = 312`` and carries only fwr1/cdr1/fwr2/cdr2/fwr3 -- the V
#: region definition **stops at 312 and has no CDR3**, and an earlier draft of this constant
#: wrongly extended it to 351. CDR3 is not part of a V-region mask: a V alignment that reaches
#: past 312 is reaching into the junction, which is a different object with a different germline
#: question, and shazam keeps it in a separate ``IMGT_VDJ_BY_REGIONS`` of variable length.
#: Re-verify with the recipe in SOURCES.md. **Nothing from shazam is vendored here**: this
#: package carries no third-party code or data, and shazam is AGPL-3 while vdjtools ships under
#: the ISALGO LAB Academic and Non-Commercial Research License. The constant is ours, derived
#: from the IMGT numbering, and the test pins the agreement.
#:
#: WARNING: this is the convention, not a measurement of the input. It is only correct for an
#: IMGT-gapped alignment. An ungapped aligner's coordinates are its own and this map does not
#: apply to them -- pass ``regions=None`` and every position is reported as region ``"unknown"``
#: rather than mislabelled.
IMGT_V_REGIONS: tuple[tuple[str, int, int], ...] = (
    ("fwr1", 1, 78), ("cdr1", 79, 114), ("fwr2", 115, 165),
    ("cdr2", 166, 195), ("fwr3", 196, 312),
)

#: Nucleotide length of the IMGT-numbered V region. Past this an alignment is in the junction.
IMGT_V_LENGTH = 312

_CODE = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _CODE[_b] = _i

_STOP = "*"


def _aa_lookup() -> np.ndarray:
    """64-entry codon -> amino acid table, built from arda's ``CODON_TABLE``.

    Built rather than transcribed: a second hand-written genetic code is a second thing that can
    be wrong, and arda already owns one.
    """
    from arda.refbuild.translate import CODON_TABLE

    bases = "ACGT"
    out = np.empty(64, dtype="<U1")
    for i, a in enumerate(bases):
        for j, b in enumerate(bases):
            for k, c in enumerate(bases):
                out[i * 16 + j * 4 + k] = CODON_TABLE[a + b + c]
    return out


#: Context width. Five is the published convention for SHM targeting models, and the centre
#: (index 2) is the mutated base.
KMER = 5
KMER_CENTRE = KMER // 2


def _kmer_table() -> np.ndarray:
    """All ``4**KMER`` contexts as strings, indexed by their base-4 code."""
    bases = "ACGT"
    out = np.empty(4 ** KMER, dtype=f"<U{KMER}")
    for code in range(4 ** KMER):
        c, letters = code, []
        for _ in range(KMER):
            letters.append(bases[c & 3])
            c >>= 2
        out[code] = "".join(reversed(letters))
    return out


def _context_codes(gc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Base-4 code of the germline ``KMER`` centred on each position, and whether it is usable.

    Vectorised over the whole matrix: one shift per offset, five in total, rather than a Python
    loop per mutation. A context running off either end of the alignment, or spanning a gap or an
    ambiguous germline base, is **not usable** -- it is excluded from numerator and denominator
    alike rather than padded, because a padded context is a context that was never read.
    """
    n, width = gc.shape
    usable = np.ones((n, width), dtype=bool)
    code = np.zeros((n, width), dtype=np.int32)
    for off in range(-KMER_CENTRE, KMER_CENTRE + 1):
        shifted = np.full((n, width), 255, dtype=np.uint8)
        if off < 0:
            shifted[:, -off:] = gc[:, :off]
        elif off > 0:
            shifted[:, :-off] = gc[:, off:]
        else:
            shifted = gc
        usable &= shifted < 4
        code = code * 4 + np.where(shifted < 4, shifted, 0).astype(np.int32)
    return code, usable


#: Positional weight of each codon position in the base-4 codon code (p0 p1 p2 -> 16 4 1).
_CODON_WEIGHT = np.array([16, 4, 1], dtype=np.int32)


def _codon_arrays(gc: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Germline codon code and amino acid **for every position**, plus whether it is usable.

    Computed over the whole matrix rather than at the mutated positions only, because the
    denominator needs it too: deciding whether a position *could* have mutated synonymously is
    the same codon question as deciding whether it *did*.
    """
    start = (np.arange(width) // 3) * 3
    whole = (start + 2) < width
    g = [gc[:, np.minimum(start + k, width - 1)] for k in range(3)]
    ok = whole[None, :] & (g[0] < 4) & (g[1] < 4) & (g[2] < 4)
    code = (g[0].astype(np.int32) * 16 + g[1].astype(np.int32) * 4 + g[2].astype(np.int32))
    code = np.where(ok, code, 0)
    return code, _aa_lookup()[code], ok


def _synonymous_alternatives(gc: np.ndarray, width: int) -> np.ndarray:
    """How many of the three alternative bases are **synonymous** at each position (0-3).

    This is the denominator a synonymous-only targeting fit needs. Counting synonymous mutations
    against every callable position instead would divide by opportunities that could never have
    produced one: a position where no synonymous substitution exists is a structural zero in the
    numerator, and leaving it in the denominator drags the fitted rate of every context that
    contains it toward zero for a reason that has nothing to do with targeting.
    """
    code, aa_germ, ok = _codon_arrays(gc, width)
    weight = _CODON_WEIGHT[np.arange(width) % 3][None, :]
    # Clamp the invalid-base sentinel (255) before any arithmetic. Left in, it makes `stripped`
    # hugely negative and the codon lookup below indexes out of bounds -- and `ok` cannot save
    # it, because the index happens before the mask is applied.
    base = np.where(gc < 4, gc, 0).astype(np.int32)
    stripped = np.where(ok, code - base * weight, 0)
    aa = _aa_lookup()
    n_syn = np.zeros(gc.shape, dtype=np.int8)
    for b in range(4):
        alt = stripped + b * weight
        n_syn += (ok & (gc != b) & (aa[alt] == aa_germ)).astype(np.int8)
    return n_syn


def region_map(length: int, regions=IMGT_V_REGIONS) -> np.ndarray:
    """Per-position region labels for an alignment of ``length`` nucleotides.

    Positions past the last defined region are ``"unknown"`` rather than folded into the final
    region: an alignment longer than the V region is reaching into the junction, and calling that
    ``fwr3`` would put junctional nucleotides in a framework denominator.
    """
    out = np.full(length, "unknown", dtype=object)
    if regions is None:
        return out
    for name, start, end in regions:
        lo, hi = start - 1, min(end, length)
        if lo < length:
            out[lo:hi] = name
    return out


def _char_matrix(seqs: list[str], width: int) -> np.ndarray:
    """``(n, width)`` uint8 matrix of the sequences, space-padded past their ends."""
    padded = [s.ljust(width)[:width].encode("ascii", "replace") for s in seqs]
    return np.frombuffer(b"".join(padded), dtype=np.uint8).reshape(len(seqs), width)


def profile(df: pl.DataFrame, *, source: str = "alignment", regions=IMGT_V_REGIONS,
            max_position: int | None = None) -> dict[str, pl.DataFrame]:
    """Aligned mutation and opportunity tables for a frame of lineage input.

    Args:
        df: Frame carrying ``sequence_id``, ``sequence_alignment`` and ``germline_alignment``.
            The alignment strings are used **as given** -- do not pass a frame that has been
            through :func:`vdjtools.io.schema.normalize_nt_frame`.
        source: ``"alignment"`` to diff the two alignment strings. ``"mutations"`` (arda's
            pre-scoped mutation lists) is not implemented here yet and raises, rather than
            falling back to the alignment route, which would be the exact confusion the module
            docstring warns about.
        regions: Region map, or ``None`` for an alignment whose coordinates are not IMGT.
        max_position: Truncate every alignment here, e.g. to stop at the end of the V region.

    Returns:
        ``{"mutations": df, "opportunities": df}``. Both are empty-but-typed when the input is
        empty, so a downstream join does not fail on a Null-typed column.
    """
    if source == "mutations":
        raise NotImplementedError(
            "source='mutations' (arda v_mutations/j_mutations) is not implemented yet; "
            "it is a separate route and is deliberately not aliased to source='alignment', "
            "because arda's alignment strings carry the scaffold N-pad and C region")
    if source != "alignment":
        raise ValueError("source must be 'alignment' or 'mutations'")

    missing = {"sequence_id", "sequence_alignment", "germline_alignment"} - set(df.columns)
    if missing:
        raise ValueError(f"missing required column(s): {sorted(missing)}")

    mut_schema = {"sequence_id": pl.String, "position": pl.Int64, "region": pl.String,
                  "germline_base": pl.String, "observed_base": pl.String,
                  "codon_index": pl.Int64, "codon_position": pl.Int64,
                  "codon_n_mutations": pl.Int64, "rs_class": pl.String,
                  "context_5mer": pl.String}
    opp_schema = {"sequence_id": pl.String, "position": pl.Int64, "region": pl.String,
                  "germline_base": pl.String, "callable": pl.Boolean, "mask_reason": pl.String,
                  "context_5mer": pl.String, "n_synonymous": pl.Int8}
    if df.height == 0:
        return {"mutations": pl.DataFrame(schema=mut_schema),
                "opportunities": pl.DataFrame(schema=opp_schema)}

    ids = df["sequence_id"].cast(pl.String).to_list()
    obs = [s or "" for s in df["sequence_alignment"].cast(pl.String).to_list()]
    ger = [s or "" for s in df["germline_alignment"].cast(pl.String).to_list()]
    width = max(max(len(s) for s in obs), max(len(s) for s in ger))
    if max_position is not None:
        width = min(width, max_position)
    if width == 0:
        return {"mutations": pl.DataFrame(schema=mut_schema),
                "opportunities": pl.DataFrame(schema=opp_schema)}

    O = _char_matrix(obs, width)
    G = _char_matrix(ger, width)
    oc, gc = _CODE[O], _CODE[G]

    gap = np.isin(G, [ord(c) for c in GAP_CHARACTERS]) | (G == ord(" "))
    g_bad = (gc == 255) & ~gap
    o_gap = np.isin(O, [ord(c) for c in GAP_CHARACTERS]) | (O == ord(" "))
    o_bad = (oc == 255) & ~o_gap

    # Order matters: a position with no germline is unusable whatever the read did, so the
    # germline reasons are tested first and a single reason is reported, never a list.
    reason = np.full((len(ids), width), None, dtype=object)
    reason[o_bad] = "observed_ambiguous"
    reason[o_gap] = "not_covered"
    reason[g_bad] = "germline_ambiguous"
    reason[gap] = "germline_gap"
    is_callable = reason == None            # noqa: E711 - object-array identity compare

    regs = region_map(width, regions)
    reg_tiled = np.broadcast_to(regs, (len(ids), width))
    id_tiled = np.broadcast_to(np.array(ids, dtype=object)[:, None], (len(ids), width))
    pos_tiled = np.broadcast_to(np.arange(1, width + 1), (len(ids), width))

    # numpy object arrays do not cross into polars; `.tolist()` hands over str/None directly.
    chars = np.array([chr(i) for i in range(256)], dtype="<U1")
    germ_char = np.where(gap | (gc == 255), None, chars[G])
    ctx_code, ctx_ok = _context_codes(gc)
    kmers = _kmer_table()
    ctx_str = np.where(ctx_ok, kmers[ctx_code], None)
    opportunities = pl.DataFrame({
        "sequence_id": id_tiled.ravel().tolist(),
        "position": pos_tiled.ravel(),
        "region": reg_tiled.ravel().tolist(),
        "germline_base": germ_char.ravel().tolist(),
        "callable": is_callable.ravel(),
        "mask_reason": reason.ravel().tolist(),
        "context_5mer": ctx_str.ravel().tolist(),
        "n_synonymous": _synonymous_alternatives(gc, width).ravel(),
    }, schema=opp_schema)

    mut = is_callable & (oc != gc)
    rows, cols = np.nonzero(mut)
    if rows.size == 0:
        return {"mutations": pl.DataFrame(schema=mut_schema), "opportunities": opportunities}

    codon_index = cols // 3
    codon_position = cols % 3
    # Replacement/silent is decided per mutation INDEPENDENTLY: the germline codon with this one
    # position substituted. `codon_n_mutations` carries how many changes that codon actually
    # holds, so a consumer that wants a joint convention can regroup -- but the per-mutation
    # classification never silently depends on its neighbours.
    gcod_all, aa_germ_all, codon_ok = _codon_arrays(gc, width)
    aa = _aa_lookup()
    good = codon_ok[rows, cols]
    weight = _CODON_WEIGHT[codon_position]
    stripped = gcod_all[rows, cols] - gc[rows, cols].astype(np.int32) * weight
    mcod = stripped + oc[rows, cols].astype(np.int32) * weight
    rs = np.where(good, np.where(aa_germ_all[rows, cols] == aa[mcod], "S", "R"), None).tolist()

    # How many mutations share each (sequence, codon). `np.unique` over the stacked pair rather
    # than a dict built one mutation at a time -- that dict was the last Python loop over data
    # left in this function.
    _, inverse, counts = np.unique(np.stack([rows, codon_index]), axis=1,
                                   return_inverse=True, return_counts=True)
    n_in_codon = counts[np.ravel(inverse)]

    ctx = ctx_str[rows, cols].tolist()

    mutations = pl.DataFrame({
        "sequence_id": [ids[r] for r in rows],
        "position": (cols + 1).astype(np.int64),
        "region": [str(regs[c]) for c in cols],
        "germline_base": chars[G[rows, cols]].tolist(),
        "observed_base": chars[O[rows, cols]].tolist(),
        "codon_index": codon_index.astype(np.int64),
        "codon_position": codon_position.astype(np.int64),
        "codon_n_mutations": n_in_codon.astype(np.int64),
        "rs_class": rs,
        "context_5mer": ctx,
    }, schema=mut_schema)
    return {"mutations": mutations, "opportunities": opportunities}


def branch_profile(trees, *, regions=IMGT_V_REGIONS,
                   max_position: int | None = None) -> dict[str, pl.DataFrame]:
    """Mutation and opportunity tables for the **branches** of a tree, not for its members.

    Every rate built from :func:`profile` divides substitutions carried by a sequence by the
    opportunities in that sequence. On a clonal family those carriers are not independent: a
    mutation that arose once early is counted again in each of its descendants. Measured on 34
    published families, the median site is carried by **4.0** sequences for every time it arose,
    and the worst by 40 carriers from a single origin.

    A branch is the unit that is independent given the topology. This returns the same two
    tables with one "sequence" per edge: the child's alignment against **its parent's**, so

    * each substitution is counted once, where it happened;
    * ``rs_class`` is decided from the parent's codon, which is the state the substitution
      actually acted on -- not the germline's, which on a twice-mutated codon is a different
      codon entirely;
    * ``context_5mer`` is the parent's context, so a hotspot created by an earlier mutation is
      a hotspot for the branches below it and not for the ones above;
    * and the opportunity denominator counts each ancestor once per child, which is how often
      it was at risk.

    The tables feed :func:`~vdjtools.lineage.selection.selection` and
    :func:`profile_summary` unchanged. ``sequence_id`` is ``"<clone>|<parent>-><child>"``, and
    ``clone_id``, ``parent`` and ``child`` are carried beside it for grouping.

    **A position where the parent carries an ambiguity is masked, not guessed.** Fitch leaves an
    undecidable ancestral base as an IUPAC code, and a base that is not A, C, G or T is not a
    callable opportunity -- so those positions leave the denominator as well as the numerator,
    which is the accounting :func:`profile` already does for a gapped germline.

    This is the parsimony answer on the topology it is given, and it inherits that topology's
    assumptions; it is not a likelihood estimate of a substitution rate.
    """
    from .trees import LineageTree
    group = [trees] if isinstance(trees, LineageTree) else (
        list(trees.values()) if isinstance(trees, dict) else list(trees))
    rows = []
    for tree in group:
        seqs = tree.sequences()
        for parent, child in zip(tree.edges["parent"], tree.edges["child"]):
            rows.append({"sequence_id": f"{tree.clone_id}|{parent}->{child}",
                         "clone_id": tree.clone_id, "parent": parent, "child": child,
                         "sequence_alignment": seqs[child],
                         "germline_alignment": seqs[parent]})
    edges = pl.DataFrame(rows, schema={"sequence_id": pl.String, "clone_id": pl.String,
                                       "parent": pl.String, "child": pl.String,
                                       "sequence_alignment": pl.String,
                                       "germline_alignment": pl.String})
    tables = profile(edges, regions=regions, max_position=max_position)
    keys = edges.select("sequence_id", "clone_id", "parent", "child")
    return {name: table.join(keys, on="sequence_id", how="left")
            for name, table in tables.items()}


def check_tables(tables, caller: str) -> None:
    """Refuse anything that is not a `profile` result, by name.

    Every function here that takes ``tables`` indexes it with ``"mutations"``, and indexing a
    DataFrame with that raises ``ColumnNotFoundError: "mutations" not found`` -- which names a
    column nobody asked for and reads as a schema problem in the caller's own data rather than
    a wrong argument. Passing the frame instead of ``profile(frame)`` is the obvious mistake
    this API invites, so it gets a sentence that says what to do.
    """
    if isinstance(tables, dict) and {"mutations", "opportunities"} <= set(tables):
        return
    got = (f"a frame with columns {list(tables.columns)}" if isinstance(tables, pl.DataFrame)
           else type(tables).__name__)
    raise TypeError(f"{caller} takes the dict that lineage.profile() returns, with 'mutations' "
                    f"and 'opportunities' frames in it; got {got}. Call profile(df) first and "
                    "pass its result.")


def profile_summary(tables: dict[str, pl.DataFrame], *,
                    by: tuple[str, ...] = ("sequence_id",)) -> pl.DataFrame:
    """Counts and denominators per group, with replacement/silent kept apart.

    ``mu_freq`` is ``n_mutations / n_callable``. It is ``null``, never 0, when nothing was
    callable: a sequence with no usable position is not an unmutated sequence.
    """
    check_tables(tables, "profile_summary")
    opp = tables["opportunities"]
    mut = tables["mutations"]
    keys = list(by)
    # The group universe comes from EVERY opportunity row, not only the callable ones. Driving
    # it off the callable subset drops a sequence whose every position was masked -- which is
    # precisely the sequence a reader most needs to see, reported as a hole rather than absent.
    universe = opp.select(keys).unique()
    denom = universe.join(
        opp.filter(pl.col("callable")).group_by(keys).agg(pl.len().alias("n_callable")),
        on=keys, how="left")
    if mut.height:
        num = mut.group_by(keys).agg(
            pl.len().alias("n_mutations"),
            (pl.col("rs_class") == "R").sum().alias("n_replacement"),
            (pl.col("rs_class") == "S").sum().alias("n_silent"),
            pl.col("rs_class").is_null().sum().alias("n_unclassified"))
    else:
        num = pl.DataFrame(schema={**{k: denom.schema[k] for k in keys},
                                   "n_mutations": pl.UInt32, "n_replacement": pl.UInt32,
                                   "n_silent": pl.UInt32, "n_unclassified": pl.UInt32})
    out = denom.join(num, on=keys, how="left").with_columns(
        pl.col("n_callable").fill_null(0),
        pl.col("n_mutations").fill_null(0), pl.col("n_replacement").fill_null(0),
        pl.col("n_silent").fill_null(0), pl.col("n_unclassified").fill_null(0))
    return out.with_columns(
        pl.when(pl.col("n_callable") > 0)
        .then(pl.col("n_mutations") / pl.col("n_callable"))
        .otherwise(None).alias("mu_freq")).sort(keys)
