"""IMGT-gapped V alignments from arda's ungapped ones.

Every position-aware function here reads an IMGT-gapped alignment, in which position 105 is the
same codon in every sequence. arda aligns a read to its own allele and reports where that
alignment starts in germline coordinates, so its strings begin wherever the read began and two
members of one clone are not in register with each other. :func:`to_imgt` puts them there.

The gaps are derived, not looked up. IMGT unique numbering fixes the width of each region and
where a shorter one is gapped, so an allele's region lengths determine its whole numbering:

==========  =======  ==================================================
region      codons   where a shorter region is gapped
==========  =======  ==================================================
FWR1        1-26     codon 10; an allele truncated at 5' starts later
CDR1        27-38    the middle, the extra codon staying on the left
FWR2        39-55    never
CDR2        56-65    the middle, the extra codon staying on the left
FWR3        66-104   codon 73
==========  =======  ==================================================
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import polars as pl

from .mutations import IMGT_V_LENGTH, IMGT_V_REGIONS

__all__ = ["imgt_positions", "to_imgt"]

_GAP, _DASH, _N = ord("."), ord("-"), ord("N")
#: Kappa V genes carry all 26 FWR1 codons; every other immunoglobulin V lacks codon 10.
_FULL_FWR1 = {"IGK"}


def _region_columns(name: str, start: int, end: int, length: int, locus: str) -> np.ndarray | None:
    """1-based IMGT positions of one region's ``length`` nucleotides; ``None`` if it cannot fit."""
    width = end - start + 1
    if name == "fwr1":
        # Right-aligned: what is missing beyond the codon-10 gap is a 5'-truncated allele.
        columns = np.arange(start, end + 1)
        if length < width and locus not in _FULL_FWR1:
            columns = np.delete(columns, slice(27, 30))
        return columns[len(columns) - length:] if length <= len(columns) else None
    if length % 3 or length > width:
        return None
    if name == "fwr2" and length != width:
        return None
    left = 21 if name == "fwr3" else 3 * ((length // 3 + 1) // 2)
    left = min(left, length)
    return np.concatenate([np.arange(start, start + left),
                           np.arange(end - (length - left) + 1, end + 1)])


@lru_cache(maxsize=8)
def imgt_positions(organism: str = "human") -> dict[str, np.ndarray]:
    """``{V allele: 1-based IMGT position of each germline nucleotide up to Cys104}``.

    Read from arda's reference markup. An allele whose region lengths cannot be numbered -- a
    frameshifted pseudogene, a region longer than its IMGT width -- is absent.
    """
    from arda.paths import vdj_dir

    names = [name for name, _, _ in IMGT_V_REGIONS]
    bounds = [f"{name}_{side}" for name in names for side in ("start", "end")]
    markup = (
        pl.read_csv(vdj_dir(organism) / "markup.tsv", separator="\t", infer_schema_length=0)
        .filter(pl.col("v_call").is_not_null() & (pl.col("v_call") != ""))
        .unique("v_call", keep="first", maintain_order=True)
        .select("locus", "v_call", pl.col(bounds).cast(pl.Int64, strict=False))
    )
    out: dict[str, np.ndarray] = {}
    for row in markup.iter_rows(named=True):
        parts, at = [], 1
        for name, start, end in IMGT_V_REGIONS:
            lo, hi = row[f"{name}_start"], row[f"{name}_end"]
            if lo is None or hi is None or lo != at:
                break
            columns = _region_columns(name, start, end, hi - lo + 1, row["locus"])
            if columns is None:
                break
            parts.append(columns)
            at = hi + 1
        else:
            positions = np.concatenate(parts)
            for allele in row["v_call"].split(","):
                out[allele.strip()] = positions
    return out


def to_imgt(df: pl.DataFrame, *, organism: str = "human") -> pl.DataFrame:
    """Rewrite ``sequence_alignment`` / ``germline_alignment`` in IMGT register.

    Needs arda's ``v_call`` and ``v_germline_start`` beside the two alignments. Up to Cys104
    (position 312) every column is an IMGT position: ``.`` where the numbering has no nucleotide
    or the read does not reach, ``-`` for a base deleted from the read. From position 313 on the
    columns are the read's own bases, so two reads with junctions of one length stay in register
    there; a germline base the read lacks is dropped, and one the germline lacks is ``N``.

    A base **inserted** in the V region has no IMGT position. It is removed and counted in
    ``n_v_inserted``, with ``n_v_deleted`` beside it, because an insertion silently absent from
    an alignment is an event the caller can no longer see.

    Rows with no V call, or a V allele :func:`imgt_positions` does not number, get null
    alignments rather than being dropped.
    """
    needed = {"v_call", "v_germline_start", "sequence_alignment", "germline_alignment"}
    if missing := needed - set(df.columns):
        raise ValueError(f"to_imgt needs column(s) {sorted(missing)}")
    table = imgt_positions(organism)
    sequences, germlines, inserted, deleted = [], [], [], []
    for call, start, seq, germ in zip(
        df["v_call"].to_list(), df["v_germline_start"].cast(pl.Int64, strict=False).to_list(),
        df["sequence_alignment"].to_list(), df["germline_alignment"].to_list(),
    ):
        positions = table.get(call.split(",")[0]) if call else None
        if positions is None or start is None or not seq or not germ:
            sequences.append(None)
            germlines.append(None)
            inserted.append(None)
            deleted.append(None)
            continue
        if len(seq) != len(germ):
            raise ValueError(f"alignment strings of unequal length, {len(seq)} and {len(germ)}")
        s = np.frombuffer(seq.encode(), np.uint8)
        g = np.frombuffer(germ.encode(), np.uint8)
        in_germline = g != _DASH
        # Germline index of each column; an inserted base shares its left neighbour's.
        index = np.cumsum(in_germline) + start - 2
        in_v = index < len(positions)
        kept = in_v & in_germline
        out_s = np.full(IMGT_V_LENGTH, _GAP, np.uint8)
        out_g = out_s.copy()
        columns = positions[index[kept]] - 1
        out_s[columns], out_g[columns] = s[kept], g[kept]
        after = ~in_v & (s != _DASH)
        rest = g[after]
        sequences.append(out_s.tobytes().decode() + s[after].tobytes().decode())
        germlines.append(out_g.tobytes().decode()
                         + np.where(rest == _DASH, _N, rest).astype(np.uint8).tobytes().decode())
        inserted.append(int((in_v & ~in_germline).sum()))
        deleted.append(int((kept & (s == _DASH)).sum()))
    return df.with_columns(
        pl.Series("sequence_alignment", sequences, pl.String),
        pl.Series("germline_alignment", germlines, pl.String),
        pl.Series("n_v_inserted", inserted, pl.Int64),
        pl.Series("n_v_deleted", deleted, pl.Int64),
    )
