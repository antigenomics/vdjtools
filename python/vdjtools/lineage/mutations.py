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

from .schema import GAP_CHARACTERS, UNAMBIGUOUS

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
#: Re-verify with the recipe in SOURCES.md; nothing from shazam is vendored here (it is AGPL-3
#: and this is GPL-3.0), so this constant is ours and the test pins it.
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
                  "germline_base": pl.String, "callable": pl.Boolean, "mask_reason": pl.String}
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
    opportunities = pl.DataFrame({
        "sequence_id": id_tiled.ravel().tolist(),
        "position": pos_tiled.ravel(),
        "region": reg_tiled.ravel().tolist(),
        "germline_base": germ_char.ravel().tolist(),
        "callable": is_callable.ravel(),
        "mask_reason": reason.ravel().tolist(),
    }, schema=opp_schema)

    mut = is_callable & (oc != gc)
    rows, cols = np.nonzero(mut)
    if rows.size == 0:
        return {"mutations": pl.DataFrame(schema=mut_schema), "opportunities": opportunities}

    codon_index = cols // 3
    codon_position = cols % 3
    start = codon_index * 3
    # Replacement/silent is decided per mutation INDEPENDENTLY: the germline codon with this one
    # position substituted. `codon_n_mutations` carries how many changes that codon actually
    # holds, so a consumer that wants a joint convention can regroup -- but the per-mutation
    # classification never silently depends on its neighbours.
    ok_codon = (start + 2 < width)
    g0, g1, g2 = (np.where(ok_codon, gc[rows, np.minimum(start + k, width - 1)], 255)
                  for k in range(3))
    good = ok_codon & (g0 < 4) & (g1 < 4) & (g2 < 4)
    gcod = np.where(good, g0 * 16 + g1 * 4 + g2, 0)
    sub = np.stack([g0, g1, g2])
    sub[codon_position, np.arange(rows.size)] = oc[rows, cols]
    mcod = np.where(good, sub[0] * 16 + sub[1] * 4 + sub[2], 0)
    aa = _aa_lookup()
    rs = np.where(good, np.where(aa[gcod] == aa[mcod], "S", "R"), None).tolist()

    per_codon = {}
    for r, ci in zip(rows, codon_index):
        per_codon[(r, ci)] = per_codon.get((r, ci), 0) + 1
    n_in_codon = np.array([per_codon[(r, ci)] for r, ci in zip(rows, codon_index)])

    lo = np.clip(cols - 2, 0, width)
    ctx = []
    for r, c in zip(rows, cols):
        if c < 2 or c + 3 > width:
            ctx.append(None)
            continue
        window = G[r, c - 2:c + 3]
        s = window.tobytes().decode("ascii")
        ctx.append(s if set(s) <= UNAMBIGUOUS else None)
    del lo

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


def profile_summary(tables: dict[str, pl.DataFrame], *,
                    by: tuple[str, ...] = ("sequence_id",)) -> pl.DataFrame:
    """Counts and denominators per group, with replacement/silent kept apart.

    ``mu_freq`` is ``n_mutations / n_callable``. It is ``null``, never 0, when nothing was
    callable: a sequence with no usable position is not an unmutated sequence.
    """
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
