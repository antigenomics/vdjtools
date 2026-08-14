"""Reading and writing VDJdb's shipped motif dialect.

VDJdb releases two motif artifacts, both produced by ``compute_vdjdb_motifs.Rmd``:
``cluster_members.txt`` (which junction is in which cluster) and ``motif_pwms.txt`` (the per-column
frequencies and heights that ``vdjdb-web`` renders). This module reads both and writes the second,
so a motif computed here can be compared column for column against the published one.

**Its ``I.norm`` is a cross-entropy, not a divergence.** VDJdb defines, in nats::

    I      = 1 - H(f)/ln20                      normalised information content, in [0,1] NOT bits
    I.norm = -sum_a f(a)*ln q(a) / ln20 / 2     "background-normalised"

The second is ``H(f, q)/(2 ln20)``, and ``H(f,q) = H(f) + D_KL(f||q)``. The observed-entropy term is
never subtracted, so ``I.norm`` is large whenever the observed letters are merely *rare* in the
background -- even when the observed distribution is itself flat and carries no motif at all. The
divergence is recoverable exactly::

    D_KL(f||q) [bits] = log2(20) * (2*I.norm + I - 1)

verified against the shipped file on all 13 columns of ``H.B.GILGFVFTL.1`` (pos 3: 0.330779,
pos 9: 1.642745, pos 11: 1.001410 nats), including the small negative value at pos 1 that the
truncated support produces. :func:`to_vdjdb_pwm` inverts it, so shipping the corrected quantity
costs no interop.

**Three traps in the shipped files**, all handled here and none of them cosmetic:

1. ``freq`` does **not** sum to 1 per ``(cid, pos)``. The R pipeline inner-joins the foreground onto
   its background pool, so ``(pos, aa)`` cells absent from the pool are silently dropped -- 9.68% of
   columns are affected, the worst losing 2.33%. :func:`from_vdjdb_pwm` reports ``coverage`` and
   does **not** renormalise: the dropped cells are precisely the zero-background, maximally enriched
   letters, so renormalising would bias every imported motif *toward* the background.
2. ``v.end`` / ``j.start`` in ``cluster_members.txt`` are **amino-acid** positions (2..5 and 6..11
   for a length-13 junction), unlike the nucleotide ``VEnd`` / ``JStart`` of the control
   repertoires. They are also sometimes comma-separated with ``-1`` meaning unknown (57 of the
   1,054 records in ``H.B.GILGFVFTL.1``).
3. ``csz`` is release-dependent -- 1,054 in ``2026-06-11-ZENODO``, 662 in the 2023 archive. Never
   hardcode it.
"""
from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path

import polars as pl

from ..io.schema import JUNCTION_AA, J_CALL, V_CALL

LOG2_20 = math.log2(20.0)

#: Default release pin. The zip's inner directory is dated 2026-06-03 even though the tag is not.
DEFAULT_RELEASE = "2026-06-11-ZENODO"

#: Where vdjmatch caches release zips.
_CACHE = Path.home() / ".cache" / "vdjmatch"


def _multi_int(col: str) -> pl.Expr:
    """Parse a possibly comma-separated, possibly ``-1`` integer column to a single value.

    Rule: drop every ``-1``, take the smallest of what remains (the most conservative germline
    boundary), and return null only when every entry was ``-1``.
    """
    return (pl.col(col).cast(pl.Utf8).str.split(",")
            .list.eval(pl.element().str.strip_chars().cast(pl.Int32, strict=False))
            .list.eval(pl.element().filter(pl.element() >= 0))
            .list.min().cast(pl.Int32))


def load_cluster_members(path: "str | Path | None" = None, *,
                         release: str = DEFAULT_RELEASE) -> pl.DataFrame:
    """Read VDJdb's ``cluster_members.txt``.

    NOTE: this file ships **only** inside the release zip, at member path
    ``<release-dir>/cluster_members.txt``; it is not in the HuggingFace mirror. See ``SOURCES.md``.

    Args:
        path: A ``cluster_members.txt``, or a release ``.zip`` to read it out of. ``None`` looks for
            ``~/.cache/vdjmatch/vdjdb-<release>.zip``, which :func:`vdjmatch.db.fetch_hf` populates.
        release: Release tag used to locate the cached zip.

    Returns:
        ``cid, csz, species, gene, epitope, antigen_gene, antigen_species, mhc_a, mhc_b, mhc_class,
        junction_aa, v_call, j_call, v_call_repr, j_call_repr, v_end, j_start`` — ``v_end`` and
        ``j_start`` as **amino-acid** positions (null where the source said ``-1``).

    Raises:
        FileNotFoundError: If no cluster_members.txt can be located.
    """
    if path is None:
        path = _CACHE / f"vdjdb-{release}.zip"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Fetch the release first, e.g. "
            f"`python -c \"import vdjmatch.db as d; d.fetch_hf(tag='{release}')\"`, or pass the "
            "path to a cluster_members.txt directly.")

    overrides = {"v.end": pl.Utf8, "j.start": pl.Utf8}
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith("cluster_members.txt")]
            if not names:
                raise FileNotFoundError(f"no cluster_members.txt inside {path}")
            raw = pl.read_csv(io.BytesIO(z.read(names[0])), separator="\t",
                              infer_schema_length=10_000, schema_overrides=overrides)
    else:
        raw = pl.read_csv(path, separator="\t", infer_schema_length=10_000,
                          schema_overrides=overrides)

    return raw.select(
        pl.col("cid"), pl.col("csz"),
        pl.col("species"), pl.col("gene"),
        pl.col("antigen.epitope").alias("epitope"),
        pl.col("antigen.gene").alias("antigen_gene"),
        pl.col("antigen.species").alias("antigen_species"),
        pl.col("mhc.a").alias("mhc_a"), pl.col("mhc.b").alias("mhc_b"),
        pl.col("mhc.class").alias("mhc_class"),
        pl.col("cdr3aa").alias(JUNCTION_AA),
        pl.col("v.segm").alias(V_CALL), pl.col("j.segm").alias(J_CALL),
        pl.col("v.segm.repr").alias("v_call_repr"), pl.col("j.segm.repr").alias("j_call_repr"),
        _multi_int("v.end").alias("v_end"), _multi_int("j.start").alias("j_start"),
    )


def load_motif_pwms(path: "str | Path") -> pl.DataFrame:
    """Read ``motif_pwms.txt(.gz)`` verbatim, with no column renaming."""
    return pl.read_csv(path, separator="\t", infer_schema_length=10_000)


def from_vdjdb_pwm(df: pl.DataFrame) -> pl.DataFrame:
    """Convert VDJdb ``motif_pwms`` rows to the quantities :func:`vdjtools.motif.pwm.motif_logo`
    produces, plus a ``coverage`` diagnostic.

    Args:
        df: Rows of ``motif_pwms.txt``, one or many ``cid``.

    Returns:
        ``cid, csz, position, symbol, count, freq, bg_freq, ic, h_ic, d_kl, h_sel, coverage`` —
        ``ic``/``d_kl``/``h_ic``/``h_sel`` in **bits** (VDJdb's ``I`` and ``I.norm`` are not), and
        ``coverage`` the column's ``sum(freq)``, which is below 1 wherever the generator's inner
        join dropped a zero-background cell.

        WARNING: the frequencies are **not** renormalised to the missing mass. The dropped cells are
        the maximally enriched letters, so renormalising biases the motif toward its background.
    """
    out = df.select(
        pl.col("cid"), pl.col("csz"),
        pl.col("pos").cast(pl.Int32).alias("position"),
        pl.col("aa").alias("symbol"),
        pl.col("count").cast(pl.Float64),
        pl.col("freq").cast(pl.Float64),
        pl.col("freq.bg").cast(pl.Float64).alias("bg_freq"),
        pl.col("I").cast(pl.Float64), pl.col("I.norm").cast(pl.Float64).alias("I_norm"),
    )
    return (out.with_columns(
        (pl.col("freq").sum().over(["cid", "position"])).alias("coverage"),
        (pl.col("I") * LOG2_20).alias("ic"),
        (LOG2_20 * (2 * pl.col("I_norm") + pl.col("I") - 1)).alias("d_kl"),
    ).with_columns(
        (pl.col("freq") * pl.col("ic")).alias("h_ic"),
        (pl.col("freq") * (pl.col("freq") / pl.col("bg_freq")).log(2)).alias("h_sel"),
    ).select("cid", "csz", "position", "symbol", "count", "freq", "bg_freq",
             "ic", "h_ic", "d_kl", "h_sel", "coverage"))


def to_vdjdb_pwm(logo: pl.DataFrame) -> pl.DataFrame:
    """Convert a :func:`vdjtools.motif.pwm.motif_logo` frame to VDJdb's five rendered columns.

    Emits only what ``vdjdb-web``'s ``Motifs.scala`` actually consumes — it skips every background
    column — plus the key. It does not pretend to regenerate the 27-column release file.

    Args:
        logo: Output of :func:`vdjtools.motif.pwm.motif_logo`.

    Returns:
        ``motif_id, position, symbol, freq, I, I_norm, height_I, height_I_norm`` in VDJdb's own
        units: ``I`` and ``I_norm`` normalised to [0,1] by ``ln 20``, not bits. The gap symbol is
        dropped, since VDJdb's alphabet has no gap.
    """
    if logo.is_empty():
        return pl.DataFrame(schema={"motif_id": pl.Int64, "position": pl.Int32, "symbol": pl.Utf8,
                                    "freq": pl.Float64, "I": pl.Float64, "I_norm": pl.Float64,
                                    "height_I": pl.Float64, "height_I_norm": pl.Float64})
    res = logo.filter(pl.col("symbol") != "-")
    # H(f) and H(f,q) in bits, from the residue-renormalised distributions, then divided by
    # log2(20) exactly as VDJdb divides its nats by ln 20 -- the two ratios are identical.
    with_h = res.with_columns(
        (-(pl.col("freq_res") * pl.col("freq_res").log(2)).fill_nan(0.0).fill_null(0.0)
         .sum().over(["motif_id", "position"])).alias("_H"),
        (-(pl.col("freq_res") * pl.col("bg_freq_res").log(2)).fill_nan(0.0).fill_null(0.0)
         .sum().over(["motif_id", "position"])).alias("_Hx"),
    )
    return with_h.with_columns(
        (1.0 - pl.col("_H") / LOG2_20).alias("I"),
        (pl.col("_Hx") / (2.0 * LOG2_20)).alias("I_norm"),
    ).with_columns(
        (pl.col("freq_res") * pl.col("I")).alias("height_I"),
        (pl.col("freq_res") * pl.col("I_norm")).alias("height_I_norm"),
    ).select("motif_id", "position", "symbol",
             pl.col("freq_res").alias("freq"), "I", "I_norm", "height_I", "height_I_norm")


def members_to_frame(members: pl.DataFrame, *, cid: "str | None" = None) -> pl.DataFrame:
    """Adapt :func:`load_cluster_members` output to the membership schema ``motif_frame`` expects.

    Args:
        members: Output of :func:`load_cluster_members`.
        cid: Keep only this cluster.

    Returns:
        ``motif_id`` (a dense integer per ``cid``), ``junction_aa``, ``v_call``, ``j_call``,
        ``v_end``, ``j_start``, ``cid`` — ready for :func:`vdjtools.motif.pwm.motif_frame`.
        V/J keep the plurality *representative* call, since the per-record call is often
        comma-ambiguous.
    """
    df = members.filter(pl.col("cid") == cid) if cid is not None else members
    ids = df.select("cid").unique(maintain_order=True).with_row_index("motif_id")
    return (df.join(ids, on="cid")
            .select(pl.col("motif_id").cast(pl.Int64), pl.col(JUNCTION_AA),
                    pl.col("v_call_repr").alias(V_CALL), pl.col("j_call_repr").alias(J_CALL),
                    "v_end", "j_start", "cid"))


def _demo() -> None:
    """The I / I.norm round trip, on a hand-built column."""
    import numpy as np

    rng = np.random.default_rng(1)
    f = rng.dirichlet(np.ones(20)); q = rng.dirichlet(np.ones(20))
    ln20 = math.log(20.0)
    I = 1 + (f * np.log(f)).sum() / ln20
    I_norm = -(f * np.log(q)).sum() / ln20 / 2
    d_kl_direct = (f * np.log2(f / q)).sum()
    d_kl_recov = LOG2_20 * (2 * I_norm + I - 1)
    assert abs(d_kl_direct - d_kl_recov) < 1e-12, (d_kl_direct, d_kl_recov)

    # And the inverse: our quantities back to theirs.
    H_bits = -(f * np.log2(f)).sum()
    assert abs((1 - H_bits / LOG2_20) - I) < 1e-12
    Hx_bits = -(f * np.log2(q)).sum()
    assert abs(Hx_bits / (2 * LOG2_20) - I_norm) < 1e-12
    print(f"vdjdb: D_KL round trip exact ({d_kl_direct:.6f} bits)")


if __name__ == "__main__":
    _demo()
