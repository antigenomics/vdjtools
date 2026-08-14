"""Position weight matrices for paratope motifs, and the background they are read against.

A plain information-content logo of a paratope motif is dominated by its germline: the V gene fixes
the first few residues and the J gene the last few, so ``CASS`` and ``YEQYF`` tower over whatever
the antigen actually selected. The fix is to read the observed column distribution ``f`` against a
**matched background** ``q`` -- what recombination plus ordinary selection would put at that
position for that V, that J and that length -- and plot the difference. Germline columns then
collapse to zero and the motif is what is left.

This module computes both, plus the pieces that make either trustworthy at the sizes real
paratope motifs come in (VDJdb releases clusters at 5 members).

**The frame.** Members of one paratope motif need not share a length, and a position weight matrix
needs a column index. :func:`seqtree.embed_in_frame` supplies one: a single contiguous gap block
opening at a fixed frame column ``c``, so columns ``[0, c)`` are left-anchored on the V side and the
rest right-anchored on the J side. ``c`` is swept over its whole admissible range and chosen to
minimise summed column entropy -- see :func:`frame_scan`, which returns the curve so the choice is
auditable. That sweep matters: a V-anchored motif lands in **one** column at the swept ``c`` and is
smeared across five at the fixed "block after residue 3-4" rule. :func:`frame_depth` reports whether
any single-block frame fits at all.

**The background is a mixture, not a lookup.** The obvious implementation -- match the
paratope motif's plurality V and J and read one background cell -- is wrong whenever the members are
not all that V and J, and they usually are not. VDJdb's own ``H.B.GILGFVFTL.1`` spans 16 J calls
with the plurality at only 30.4%; scoring it against a pure TRBJ2-7 background renders germline J
differences as selection. Instead the background is mixed over the members' own ``(V, J, L)``
strata with the members' own weights. That also makes gap columns exactly neutral:
gap-ness depends only on ``L`` and the strata partition the members, so ``q[j,gap] == f[j,gap]``
identically and ``h_sel`` at a gap is zero by construction rather than by a floor.

**Sparsity is handled by shrinkage, not a switch.** VDJdb's generator flips a per-cluster boolean
(``need.impute``) between the exact ``(V, J, L)`` cell and a fully V/J-marginal one. That is the
``kappa -> 0`` and ``kappa -> infinity`` limits of a continuous backoff, chosen by coin flip. Here
each level of the ladder shrinks toward the next coarser one with strength ``kappa``, terminating in
an interior amino-acid composition that is never zero -- which is also what bounds the enrichment
height, replacing the arbitrary ``1e-6`` floor that let a single rare residue draw a 19.9-bit glyph.

**Small samples are corrected, and gated.** At ``n = 5`` the classic Schneider correction
``(K-1)/(2 ln2 n)`` removes 2.74 of 4.32 bits from *every* column including a perfectly conserved
one. The Miller-Madow form on the *observed* support charges nothing for a conserved column and
0.29 bits for a three-letter one. It under-corrects at very small ``n``, so ``ic`` is emitted as
null below ``ic_min_neff`` (default 5, matching VDJdb's own ``csz >= 5`` release threshold): a
one-member cluster must not draw a full-height column.

WARNING: members of a paratope motif are edit-scope connected **by construction**, so they are not
independent draws. Both the entropy correction and the per-letter binomial here are therefore
anti-conservative. ``q_value`` sets glyph emphasis; it is not an inferential claim about the motif.
The inferential test at the paratope motif level is :func:`vdjtools.overlap.tcrnet.tcrnet` or
:func:`vdjtools.overlap.alice.alice`.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from ..biomarker.stats import fdr_bh
from ..io.schema import COUNT, JUNCTION_AA, J_CALL, V_CALL, strip_allele

#: The 20 standard amino acids, in the canonical order used for every matrix here.
AA = "ACDEFGHIKLMNPQRSTVWY"
#: The gap symbol; a real column state, not a missing value.
GAP = "-"
#: Frame alphabet: the 20 residues plus the gap.
ALPHABET = AA + GAP

LOG2_20 = math.log2(20.0)          # 4.3219280949
LN20 = math.log(20.0)              # 2.9957322736

_AA_IDX = {a: i for i, a in enumerate(ALPHABET)}
_BACKGROUNDS = ("control", "model", "parent")


# --------------------------------------------------------------------------- frame


def frame_scan(seqs: "list[str]", *, gap: str = GAP) -> pl.DataFrame:
    """Summed column entropy for **every** admissible frame column — the alignment, audited.

    A single contiguous gap block at frame column ``c`` makes columns ``[0, c)`` left-anchored on
    the V side and the rest right-anchored on the J side. Which ``c`` is right is not a convention
    to pick once; it depends on where the motif is anchored, and it is decided by the members.

    Measured on synthetic paratope motifs spanning lengths 12-16, 300 members, with a two-residue
    motif that cannot arise by chance:

    ==========================  ==========  =======================================================
    motif placement             argmin c    fraction of members with the motif in one column
    ==========================  ==========  =======================================================
    V-anchored, offset 5        7           **100%** at ``c*``; only 20% at the fixed ``c = 3`` or 4
    J-anchored, 6 from the end  5           100% at ``c*``; also 100% at ``c = 3`` or 4
    offset varies per member    6           30.7% at best -- no single-block frame can align it
    ==========================  ==========  =======================================================

    So the fixed rules -- "open the block after residue 3-4", "before the last 3-4", "pad the
    middle" -- are each one point of this curve, and picking one in advance is what smears a
    V-anchored motif across five columns. Sweeping ``c`` recovers it exactly, because the minimum
    lands *after* the motif, which is the same thing as saying the motif folds to the left.

    The third row is the case a single block genuinely cannot represent. It is detectable from the
    curve's ``depth`` (see below) but it is not fixable by a better ``c``: a motif at a member-varying
    offset carries no column-frame information at all, and needs a different object -- a gapped
    profile or a k-mer representation -- rather than a different frame.

    Args:
        seqs: The members. Frame width is the longest.
        gap: Gap symbol.

    Returns:
        ``c, entropy, best`` — one row per admissible frame column, ``entropy`` in nats summed over
        columns, ``best`` marking the minimum.
    """
    import seqtree

    width = max(len(s) for s in seqs)
    shortest = min(len(s) for s in seqs)
    rows = []
    for c in range(shortest + 1):
        emb = [seqtree.embed_in_frame(s, width, c, gap) for s in seqs]
        total = 0.0
        for j in range(width):
            cnt: dict[str, int] = {}
            for e in emb:
                cnt[e[j]] = cnt.get(e[j], 0) + 1
            n = sum(cnt.values())
            total -= sum((v / n) * math.log(v / n) for v in cnt.values() if v)
        rows.append((c, total))
    out = pl.DataFrame(rows, orient="row", schema=[("c", pl.Int32), ("entropy", pl.Float64)])
    return out.with_columns((pl.col("entropy") == pl.col("entropy").min()).alias("best"))


def frame_depth(scan: pl.DataFrame) -> float:
    """How much the best frame column beats the worst, as a fraction: ``1 - H_min / H_max``.

    A deep curve means the members agree on where the gap belongs, so the frame is meaningful.
    A flat one means they do not, and the paratope motif should be split by length or represented
    some other way. Measured on the synthetic series in :func:`frame_scan`: 0.470 (V-anchored),
    0.351 (J-anchored), 0.232 (offset varies), 0.215 (no motif at all).

    WARNING: this separates *anchored* from *not*, and cannot separate "a motif at a varying
    offset" from "no motif" -- under a column frame those two are the same thing.
    """
    if scan.is_empty():
        return 0.0
    hi = float(scan["entropy"].max())
    return 0.0 if hi <= 0 else 1.0 - float(scan["entropy"].min()) / hi


def _fit_frame(seqs: "list[str]", c: int | None) -> "tuple[int, int, float]":
    """``(c, width, depth)`` for one paratope motif's members.

    Equal-length members have no gap block, so ``c`` is irrelevant and the depth is 0 by definition.
    Otherwise ``c`` minimises summed column entropy over the whole admissible range (see
    :func:`frame_scan`) -- the same objective :meth:`seqtree.IslandProfile.fit` uses, computed here
    so the curve itself can be returned.
    """
    width = max(len(s) for s in seqs)
    if len(set(map(len, seqs))) == 1:
        return (c if c is not None else min(width, 4)), width, 0.0
    scan = frame_scan(seqs)
    depth = frame_depth(scan)
    if c is not None:
        return c, width, depth
    return int(scan.filter(pl.col("best"))["c"][0]), width, depth


def motif_frame(members: pl.DataFrame, *, weight: str = "uniform",
                junction_col: str = JUNCTION_AA, c: int | None = None,
                max_lengths: int = 5) -> pl.DataFrame:
    """Embed every paratope motif's members into a common column frame.

    Args:
        members: Membership frame from :func:`vdjtools.motif.pipeline.discover` — needs ``motif_id``
            and ``junction_aa``, and uses ``v_call`` / ``j_call`` / ``weight`` when present.
        weight: ``"uniform"`` (default, one vote per unique clonotype) or ``"count"``
            (``duplicate_count``). Uniform is the default because the control pools are sampled over
            *unique* clonotypes, so foreground and background must share a measure; because VDJdb's
            ``csz`` counts distinct junctions, so interop requires it; and because clone-size
            weighting collapses a profile onto its largest clone. A per-member ``weight`` column
            (from ``discover``'s extension stage) multiplies either choice.
        junction_col: Sequence column to embed.
        c: Force the frame column instead of fitting it. Applies to every paratope motif.
        max_lengths: Refuse a paratope motif spanning more than this many distinct lengths. A single
            gap block cannot honestly represent a wide length mixture; split it by length instead.

    Returns:
        ``motif_id, member_id, junction_aa, v_call, j_call, length, weight, embedded, frame_c,
        frame_width, frame_depth`` — one row per member, ``embedded`` the frame-width string with
        its gap block, and ``frame_depth`` (see :func:`frame_depth`) how well any single-block frame
        fits these members at all. A depth near 0 on a multi-length paratope motif means no column
        frame aligns them; split by length rather than trusting the columns.

    Raises:
        ValueError: If ``motif_id`` or ``junction_col`` is missing, or a paratope motif spans more
            than ``max_lengths`` distinct lengths.
    """
    for col in ("motif_id", junction_col):
        if col not in members.columns:
            raise ValueError(f"members must carry {col!r}")

    import seqtree

    w_in = members["weight"].to_list() if "weight" in members.columns else None
    out = []
    for sub in members.partition_by("motif_id", maintain_order=True):
        mid = sub.row(0, named=True)["motif_id"]
        seqs = sub[junction_col].to_list()
        n_len = len(set(map(len, seqs)))
        if n_len > max_lengths:
            raise ValueError(
                f"motif_id {mid} spans {n_len} distinct junction lengths (max_lengths="
                f"{max_lengths}). One contiguous gap block cannot represent that honestly -- "
                "split the paratope motif by length, or raise max_lengths deliberately.")
        cc, width, depth = _fit_frame(seqs, c)
        base = (np.ones(len(seqs)) if weight == "uniform"
                else sub[COUNT].to_numpy().astype(float))
        if w_in is not None:
            base = base * sub["weight"].to_numpy().astype(float)
        out.append(sub.select(
            pl.col("motif_id"),
            pl.col(junction_col).alias(JUNCTION_AA),
            *( [pl.col(V_CALL)] if V_CALL in sub.columns else [pl.lit(None, pl.Utf8).alias(V_CALL)]),
            *( [pl.col(J_CALL)] if J_CALL in sub.columns else [pl.lit(None, pl.Utf8).alias(J_CALL)]),
        ).with_columns(
            pl.col(JUNCTION_AA).str.len_chars().cast(pl.Int32).alias("length"),
            pl.Series("weight", base, dtype=pl.Float64),
            pl.Series("embedded", [seqtree.embed_in_frame(s, width, cc, GAP) for s in seqs]),
            pl.lit(cc, dtype=pl.Int32).alias("frame_c"),
            pl.lit(width, dtype=pl.Int32).alias("frame_width"),
            pl.lit(depth, dtype=pl.Float64).alias("frame_depth"),
        ))
    if not out:
        return pl.DataFrame(schema={"motif_id": pl.Int64, "member_id": pl.UInt32,
                                    JUNCTION_AA: pl.Utf8, V_CALL: pl.Utf8, J_CALL: pl.Utf8,
                                    "length": pl.Int32, "weight": pl.Float64,
                                    "embedded": pl.Utf8, "frame_c": pl.Int32,
                                    "frame_width": pl.Int32, "frame_depth": pl.Float64})
    return pl.concat(out).with_row_index("member_id").select(
        "motif_id", "member_id", JUNCTION_AA, V_CALL, J_CALL, "length", "weight", "embedded",
        "frame_c", "frame_width", "frame_depth")


# --------------------------------------------------------------------------- counting


def _counts(seqs: "list[str]", weights: np.ndarray, width: int) -> np.ndarray:
    """Weighted symbol counts, ``(width, 21)`` over :data:`ALPHABET`.

    Anything outside the alphabet (``*``, ``_``, ``X``) is dropped rather than mapped, so a
    non-productive junction contributes at its other positions instead of poisoning one column.
    """
    if not seqs:
        return np.zeros((width, len(ALPHABET)))
    arr = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), width)
    out = np.zeros((width, len(ALPHABET)))
    for a, i in _AA_IDX.items():
        out[:, i] = ((arr == ord(a)) * weights[:, None]).sum(axis=0)
    return out


def _embed_matrix(q: np.ndarray, width: int, c: int, length: int) -> np.ndarray:
    """Map a native-coordinate ``(length, 21)`` background into a ``(width, 21)`` frame.

    Uses exactly the map :func:`seqtree.embed_in_frame` applies to the members, so a gap column of
    the frame gets all its mass on the gap symbol and every other column gets the native column it
    actually corresponds to.
    """
    out = np.zeros((width, len(ALPHABET)))
    d = width - length
    for j in range(width):
        if j < c:
            p = j
        elif j >= c + d:
            p = j - d
        else:
            out[j, _AA_IDX[GAP]] = 1.0
            continue
        out[j] = q[p]
    return out


class _Background:
    """The ``(V, J, L)`` background ladder over one repertoire, cached across paratope motifs.

    Level 3 is the exact ``(V, J, L)`` cell, level 2 the V-only or J-only cell (chosen by which side
    of the frame column the position sits on), level 1 the length-only cell, and level 0 the pooled
    **interior** amino-acid composition -- positions ``1..L-2`` of every junction, so the invariant
    C and F/W anchors do not dominate it. Each level shrinks toward the one below::

        q_l[p,a] = (N_l[p,a] + kappa * q_{l-1}[p,a]) / (N_l[p] + kappa)

    There is no Laplace ``+1`` anywhere: level 0 is a proper composition, and adding uniform mass on
    top of it is exactly the wrong prior.
    """

    def __init__(self, frame: pl.DataFrame, *, kappa: float = 1.0) -> None:
        if kappa < 0:
            raise ValueError("kappa must be >= 0")
        self.kappa = kappa
        f = frame.select(
            pl.col(JUNCTION_AA),
            strip_allele(pl.col(V_CALL)).alias(V_CALL) if V_CALL in frame.columns
            else pl.lit(None, pl.Utf8).alias(V_CALL),
            strip_allele(pl.col(J_CALL)).alias(J_CALL) if J_CALL in frame.columns
            else pl.lit(None, pl.Utf8).alias(J_CALL),
        ).drop_nulls(JUNCTION_AA)
        self.frame = f.with_columns(pl.col(JUNCTION_AA).str.len_chars().cast(pl.Int32).alias("_L"))
        self._cache: dict = {}
        self._q0: np.ndarray | None = None

    @property
    def q0(self) -> np.ndarray:
        """Pooled interior amino-acid composition, a 20-vector that is never zero."""
        if self._q0 is None:
            tot = np.zeros(len(AA))
            for L, sub in self.frame.group_by("_L"):
                L = L[0] if isinstance(L, tuple) else L
                if L < 3:
                    continue
                seqs = sub[JUNCTION_AA].to_list()
                cnt = _counts(seqs, np.ones(len(seqs)), int(L))[1:int(L) - 1, :len(AA)].sum(axis=0)
                tot += cnt
            if tot.sum() == 0:
                tot = np.ones(len(AA))
            self._q0 = tot / tot.sum()
        return self._q0

    def _cell(self, v, j, L: int) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
        """Raw ``(L, 20)`` count matrices for levels 3, 2v/2j and 1."""
        key = (v, j, L)
        if key not in self._cache:
            byL = self.frame.filter(pl.col("_L") == L)
            def cnt(df):
                s = df[JUNCTION_AA].to_list()
                return _counts(s, np.ones(len(s)), L)[:, :len(AA)]
            n1 = cnt(byL)
            n2v = cnt(byL.filter(pl.col(V_CALL) == v)) if v is not None else n1
            n2j = cnt(byL.filter(pl.col(J_CALL) == j)) if j is not None else n1
            n3 = cnt(byL.filter((pl.col(V_CALL) == v) & (pl.col(J_CALL) == j))) \
                if v is not None and j is not None else n1
            self._cache[key] = (n3, n2v, n2j, n1)
        return self._cache[key]

    @staticmethod
    def _shrink(n: np.ndarray, parent: np.ndarray, kappa: float) -> np.ndarray:
        tot = n.sum(axis=1, keepdims=True)
        return (n + kappa * parent) / (tot + kappa)

    def stratum(self, v, j, L: int, c: int) -> "tuple[np.ndarray, np.ndarray]":
        """``(q, lam)`` for one ``(V, J, L)`` stratum: an ``(L, 20)`` distribution and its
        per-position level-3 weight ``N3/(N3+kappa)``, which reports how much the exact cell
        actually contributed."""
        n3, n2v, n2j, n1 = self._cell(v, j, L)
        q0 = np.broadcast_to(self.q0, (L, len(AA)))
        q1 = self._shrink(n1, q0, self.kappa)
        # Level 2 splits at the frame column: columns left of the gap block are V-anchored,
        # columns right of it J-anchored, so each half backs off through the segment that made it.
        n2 = np.where(np.arange(L)[:, None] < c, n2v, n2j)
        q2 = self._shrink(n2, q1, self.kappa)
        q3 = self._shrink(n3, q2, self.kappa)
        tot3 = n3.sum(axis=1)
        return q3, tot3 / (tot3 + self.kappa)


def _resolve_background(background, *, control, model, parent, species, locus, n_model, seed):
    """Turn the ``background=`` argument into ``(repertoire frame, source name)``."""
    if isinstance(background, pl.DataFrame):
        return background, "frame"
    if background not in _BACKGROUNDS:
        raise ValueError(
            f"background must be one of {_BACKGROUNDS} or a DataFrame; got {background!r}. "
            "There is deliberately no default: 'control' reads a healthy repertoire, 'model' "
            "generates from the recombination model (a Pgen null, which over-flags because real "
            "repertoires are pervasively convergent), and 'parent' uses the donor's own repertoire "
            "(the differential null). They answer different questions.")
    if background == "control":
        if control is not None:
            return control, "control"
        from .pipeline import load_control

        return load_control(species=species, locus=locus or "TRB"), "control"
    if background == "parent":
        if parent is None:
            raise ValueError("background='parent' needs parent=<the donor's repertoire frame>")
        return parent, "parent"
    from ..model import load_bundled
    from ..model.generate import generate

    m = model if model is not None else load_bundled(locus or "TRB", source="olga")
    gen = generate(m, n_model, seed=seed, productive_only=True)
    return gen, "model"


# --------------------------------------------------------------------------- the PWM


def motif_pwm(frame: pl.DataFrame, *, background, species: str = "human",
              locus: str | None = None, kappa: float = 1.0, control=None, model=None,
              parent=None, n_model: int = 200_000, seed: int = 0) -> pl.DataFrame:
    """Foreground and matched background frequencies, one row per ``(motif_id, position, symbol)``.

    Args:
        frame: Output of :func:`motif_frame`.
        background: **Required, no default.** ``"control"`` (a healthy repertoire, matched on
            V/J/length), ``"model"`` (generated from the bundled recombination model — an exact
            Pgen null, which over-flags because real repertoires are pervasively convergent),
            ``"parent"`` (the donor's own repertoire — the differential null that makes a
            day0-vs-day15 or B27+/B27- contrast readable), or a repertoire frame to use directly.
        species: Species for ``background="control"``.
        locus: Locus for ``background="control"`` / ``"model"``. ``None`` means TRB.
        kappa: Shrinkage strength of each ladder level toward the next coarser one. ``0`` uses the
            raw exact cell; large values back off to the marginal. The empirical-Bayes optimum
            measured on VDJdb's own 32,234 background cells with ``N >= 30`` is 0.70 (biased
            upward, since the parent cell contains the child); 1.0 is that rounded up, at which the
            exact cell still carries 0.99 of the weight at ``N = 100`` and 0.91 at ``N = 10``.
        control: A control repertoire frame, overriding the bundled one.
        model: A model object, overriding the bundled one.
        parent: The donor repertoire, required by ``background="parent"``.
        n_model: Sequences to generate for ``background="model"``.
        seed: Generation seed for ``background="model"``.

    Returns:
        ``motif_id, position, symbol, count, freq, bg_freq, bg_lambda, gap_frac, n_eff, n_eff_col,
        frame_c, frame_width, bg_source, bg_qmin`` — ``freq`` over all 21 symbols summing to 1 per
        column, ``bg_freq`` likewise, and ``bg_qmin`` the level-0 floor that bounds the enrichment
        height.

    Raises:
        ValueError: If ``background`` is not a known source, or ``"parent"`` is asked for without
            ``parent=``.
    """
    if frame.is_empty():
        return pl.DataFrame(schema={"motif_id": pl.Int64, "position": pl.Int32, "symbol": pl.Utf8,
                                    "count": pl.Float64, "freq": pl.Float64,
                                    "bg_freq": pl.Float64, "bg_lambda": pl.Float64,
                                    "gap_frac": pl.Float64, "n_eff": pl.Float64,
                                    "n_eff_col": pl.Float64, "frame_c": pl.Int32,
                                    "frame_width": pl.Int32, "bg_source": pl.Utf8,
                                    "bg_qmin": pl.Float64})

    rep, source = _resolve_background(background, control=control, model=model, parent=parent,
                                      species=species, locus=locus, n_model=n_model, seed=seed)
    bg = _Background(rep, kappa=kappa)
    qmin = float(bg.q0.min())

    rows = []
    for sub in frame.partition_by("motif_id", maintain_order=True):
        r0 = sub.row(0, named=True)
        mid, c, width = r0["motif_id"], int(r0["frame_c"]), int(r0["frame_width"])
        w = sub["weight"].to_numpy().astype(float)
        W = w.sum()
        if W <= 0:                       # every member down-weighted to zero (all extended, w_ext=0)
            w = np.ones(len(w)); W = w.sum()
        n_eff = W * W / (w * w).sum()

        f = _counts(sub["embedded"].to_list(), w, width) / W          # (width, 21), sums to 1
        gap = f[:, _AA_IDX[GAP]]

        # Background: mix the strata with the FOREGROUND's own weights. This is what makes
        # q[j,gap] == f[j,gap] exactly, and hence a gap column exactly neutral.
        strata = (sub.group_by([V_CALL, J_CALL, "length"])
                  .agg(pl.col("weight").sum().alias("_w")))
        q = np.zeros((width, len(ALPHABET)))
        lam = np.zeros(width)
        for s in strata.iter_rows(named=True):
            L = int(s["length"])
            qs, lam_s = bg.stratum(s[V_CALL], s[J_CALL], L, min(c, L))
            u = s["_w"] / W
            padded = np.zeros((L, len(ALPHABET))); padded[:, :len(AA)] = qs
            q += u * _embed_matrix(padded, width, c, L)
            lam += u * _embed_matrix(np.repeat(lam_s[:, None], len(ALPHABET), axis=1),
                                     width, c, L)[:, 0]

        for j in range(width):
            for a, i in _AA_IDX.items():
                rows.append((mid, j, a, f[j, i] * W, f[j, i], q[j, i], lam[j], gap[j],
                             n_eff, n_eff * (1.0 - gap[j]), c, width, source, qmin))

    return pl.DataFrame(rows, orient="row", schema=[
        ("motif_id", pl.Int64), ("position", pl.Int32), ("symbol", pl.Utf8),
        ("count", pl.Float64), ("freq", pl.Float64), ("bg_freq", pl.Float64),
        ("bg_lambda", pl.Float64), ("gap_frac", pl.Float64), ("n_eff", pl.Float64),
        ("n_eff_col", pl.Float64), ("frame_c", pl.Int32), ("frame_width", pl.Int32),
        ("bg_source", pl.Utf8), ("bg_qmin", pl.Float64)])


# --------------------------------------------------------------------------- heights


def motif_logo(pwm: pl.DataFrame, *, alpha: float = 20.0, fdr: float = 0.05,
               ic_min_neff: float = 5.0) -> pl.DataFrame:
    """Letter heights, column scores and per-letter significance.

    Args:
        pwm: Output of :func:`motif_pwm`.
        alpha: Dirichlet shrinkage of the foreground toward the background before the
            log-ratio: ``f_hat = (n*f + alpha*q)/(n + alpha)``. Under a flat ``q`` this is exactly
            Laplace add-one per letter -- a unit-information prior -- but centred on the background,
            so a column with no evidence gets an enrichment of exactly 0 instead of a large
            spurious height. At ``n_eff = 9`` a single observed residue against ``q = 0.002`` drops
            from 0.644 bits to 0.149.
        fdr: Benjamini-Hochberg level for the per-letter binomial. Sets ``supported``.
        ic_min_neff: Below this effective column count ``ic`` and ``h_ic`` are null. The
            observed-support entropy correction under-corrects at small ``n`` -- at ``n = 1`` every
            column has ``K_obs = 1``, so the correction is 0 and one sequence would draw a full
            4.32-bit column. The default 5 matches VDJdb's own release threshold (``csz >= 5``) and
            the presets' ``min_size``; it was 20 in the first cut, which silently blanked the
            information panel of a real 19-member family.

    Returns:
        ``pwm`` plus ``freq_res, bg_freq_res, freq_shrunk, log2_ratio, ic, h_ic, h_sel, jsd,
        k_obs, p_value, q_value, supported``. Column-level values (``ic``, ``jsd``) are broadcast
        across the column's 21 symbols.
    """
    if pwm.is_empty():
        return pwm

    from scipy.stats import binom

    # Sort by an EXPLICIT alphabet rank, never by the symbol string: '-' is ASCII 45 and would sort
    # before 'A', putting the gap at index 0 while _AA_IDX puts it at 20 -- silently mis-indexing
    # every reshaped matrix below.
    df = (pwm.with_columns(pl.col("symbol").replace_strict(_AA_IDX).alias("_rank"))
          .sort(["motif_id", "position", "_rank"]).drop("_rank"))
    n_sym = len(ALPHABET)
    n_col = df.height // n_sym
    f = df["freq"].to_numpy().reshape(n_col, n_sym)
    q = df["bg_freq"].to_numpy().reshape(n_col, n_sym)
    gap = df["gap_frac"].to_numpy().reshape(n_col, n_sym)[:, 0]
    neff_col = df["n_eff_col"].to_numpy().reshape(n_col, n_sym)[:, 0]
    gap_i = _AA_IDX[GAP]
    res = [i for i in range(n_sym) if i != gap_i]

    occ = np.maximum(1.0 - gap, 1e-12)[:, None]
    f_res = np.zeros_like(f); q_res = np.zeros_like(q)
    f_res[:, res] = f[:, res] / occ
    qs = q[:, res].sum(axis=1, keepdims=True)
    q_res[:, res] = q[:, res] / np.maximum(qs, 1e-300)

    # --- information content: Miller-Madow on the OBSERVED support, then a hard n_eff gate.
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(f_res > 0, f_res * np.log2(np.where(f_res > 0, f_res, 1.0)), 0.0)
    H = -terms.sum(axis=1)
    k_obs = (f_res > 0).sum(axis=1)
    e = np.where(neff_col > 0, (k_obs - 1) / (2.0 * math.log(2.0) * np.maximum(neff_col, 1e-12)), 0.0)
    ic = np.clip(LOG2_20 - H - e, 0.0, LOG2_20)
    ic = np.where((neff_col >= ic_min_neff) & (k_obs > 0), ic, np.nan)
    h_ic = (1.0 - gap)[:, None] * f_res * ic[:, None]

    # --- selection height: shrink f toward q, then the signed per-letter log-ratio.
    n = neff_col[:, None]
    f_hat = (n * f_res + alpha * q_res) / (n + alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((f_hat > 0) & (q_res > 0), np.log2(np.where(q_res > 0, f_hat / np.maximum(q_res, 1e-300), 1.0)), 0.0)
    h_sel = (1.0 - gap)[:, None] * f_hat * ratio
    h_sel[:, gap_i] = 0.0                     # exact by the mixture identity; never a floor
    f_hat[:, gap_i] = 0.0; ratio[:, gap_i] = 0.0

    # --- Jensen-Shannon, on the RAW f_res. f_hat is shrunk toward q by alpha/(n+alpha), so large
    # clusters shrink less and would score higher for that reason alone.
    # WARNING: scipy.spatial.distance.jensenshannon returns the square ROOT of this.
    def _H(p):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
        return -t.sum(axis=1)
    m = 0.5 * (f_res + q_res)
    jsd = np.clip(_H(m) - 0.5 * (_H(f_res) + _H(q_res)), 0.0, 1.0)

    # --- per-letter two-sided binomial, family fixed A PRIORI by expected count.
    N = np.maximum(1, np.round(neff_col)).astype(int)[:, None]
    k = np.clip(np.round(N * f_res), 0, N).astype(int)
    with np.errstate(invalid="ignore"):
        lo = binom.cdf(k, N, np.clip(q_res, 1e-300, 1.0))
        hi = binom.sf(k - 1, N, np.clip(q_res, 1e-300, 1.0))
    p = np.clip(2.0 * np.minimum(lo, hi), 0.0, 1.0)
    family = (N * q_res >= 1.0)
    family[:, gap_i] = False
    p = np.where(family, p, np.nan)

    qv = np.full(p.shape, np.nan)
    meta = df["motif_id"].to_numpy().reshape(n_col, n_sym)[:, 0]
    for mid in np.unique(meta):
        sel = meta == mid
        block = p[sel]
        mask = np.isfinite(block)
        if mask.any():
            adj = np.full(block.shape, np.nan)
            adj[mask] = fdr_bh(block[mask])
            qv[sel] = adj
    supported = np.where(np.isfinite(qv), qv < fdr, False)

    # "Not computed" is a null, not a NaN: polars' is_not_null() is true for NaN, so leaving the
    # gated `ic` and the out-of-family p-values as NaN makes every downstream filter silently
    # include them.
    return df.with_columns(
        pl.Series("freq_res", f_res.ravel()),
        pl.Series("bg_freq_res", q_res.ravel()),
        pl.Series("freq_shrunk", f_hat.ravel()),
        pl.Series("log2_ratio", ratio.ravel()),
        pl.Series("ic", np.repeat(ic, n_sym)).fill_nan(None),
        pl.Series("h_ic", h_ic.ravel()).fill_nan(None),
        pl.Series("h_sel", h_sel.ravel()),
        pl.Series("jsd", np.repeat(jsd, n_sym)),
        pl.Series("k_obs", np.repeat(k_obs, n_sym).astype(np.int32)),
        pl.Series("p_value", p.ravel()).fill_nan(None),
        pl.Series("q_value", qv.ravel()).fill_nan(None),
        pl.Series("supported", supported.ravel()),
    )


def motif_columns(logo: pl.DataFrame) -> pl.DataFrame:
    """One row per ``(motif_id, position)``: the column-level scores and the consensus letter."""
    if logo.is_empty():
        return logo
    return (logo.filter(pl.col("symbol") != GAP)
            .group_by(["motif_id", "position"])
            .agg(pl.col("ic").first(), pl.col("jsd").first(), pl.col("gap_frac").first(),
                 pl.col("n_eff_col").first(), pl.col("k_obs").first(),
                 pl.col("symbol").sort_by("freq_res", descending=True).first().alias("consensus"),
                 pl.col("h_sel").filter(pl.col("h_sel") > 0).sum().alias("h_sel_up"),
                 pl.col("h_sel").filter(pl.col("h_sel") < 0).sum().alias("h_sel_down"),
                 pl.col("supported").sum().alias("n_supported"))
            .sort(["motif_id", "position"]))


def motif_scores(logo: pl.DataFrame) -> pl.DataFrame:
    """One row per paratope motif: divergence from background, size, and the consensus string.

    ``d_js_mean`` is the occupancy-weighted mean column JSD and is the default gallery sort key —
    it is bounded in [0, 1] and comparable across paratope motifs of different widths, which
    ``d_js`` (the sum) is not.
    """
    if logo.is_empty():
        return pl.DataFrame(schema={"motif_id": pl.Int64, "d_js": pl.Float64,
                                    "d_js_mean": pl.Float64, "n_eff": pl.Float64,
                                    "width": pl.Int32, "consensus": pl.Utf8})
    cols = motif_columns(logo)
    return (cols.with_columns((1.0 - pl.col("gap_frac")).alias("_occ"))
            .group_by("motif_id")
            .agg((pl.col("jsd") * pl.col("_occ")).sum().alias("d_js"),
                 pl.col("_occ").sum().alias("_occ_sum"),
                 pl.col("n_eff_col").max().alias("n_eff"),
                 pl.len().cast(pl.Int32).alias("width"),
                 pl.col("consensus").sort_by("position").str.join("").alias("consensus"))
            .with_columns((pl.col("d_js") / pl.col("_occ_sum")).alias("d_js_mean"))
            .drop("_occ_sum")
            .select("motif_id", "d_js", "d_js_mean", "n_eff", "width", "consensus")
            .sort("d_js_mean", descending=True))


# --------------------------------------------------------------------------- germline source


#: Column source classes. D and N are not separable at amino-acid resolution, so a locus with a D
#: segment reports ``ND`` and one without reports ``N``.
SOURCES = ("V", "ND", "N", "J", "VJ", "unknown")

_HAS_D = ("TRB", "TRD", "IGH")


def germline_source(frame: pl.DataFrame, *, v_end: str = "v_end", j_start: str = "j_start",
                    locus: str | None = None) -> pl.DataFrame:
    """Per frame column, the fraction of members for which it is V-templated, N/D or J-templated.

    This is what background subtraction cannot tell you. A flat selection column is ambiguous on its
    own -- it can mean "germline, correctly cancelled" or "the background is bad here" -- and a
    conserved residue that is *not* templated is the strongest claim a motif figure can make. So the
    lane annotates; it never hides. Background subtraction still does what masking cannot: a
    V-templated column can genuinely be selected when the family uses a non-modal allele or an
    unusual trim.

    Boundaries must already be on the frame as **amino-acid** positions.
    :func:`vdjtools.motif.vdjdb.load_cluster_members` supplies them directly (VDJdb stores aa there);
    :func:`infer_boundaries` derives them from the recombination model for any other repertoire.
    NOTE: the control repertoires store *nucleotide* ``VEnd``/``JStart`` instead -- do not mix them.

    Args:
        frame: Output of :func:`motif_frame`, carrying ``v_end`` and ``j_start``.
        v_end: Column holding the 0-based aa index of the last V-templated residue.
        j_start: Column holding the 0-based aa index of the first J-templated residue.
        locus: Locus, to decide whether the non-templated class is ``"ND"`` or ``"N"``. ``None``
            infers it from ``v_call``.

    Returns:
        ``motif_id, position, frac_v, frac_nd, frac_j, frac_vj, frac_unknown, source`` — the five
        fractions on one denominator (all members, with unresolved boundaries carried explicitly in
        ``frac_unknown``) so they sum to 1, and ``source`` the plurality class.

    Raises:
        ValueError: If the boundary columns are absent.
    """
    for col in (v_end, j_start):
        if col not in frame.columns:
            raise ValueError(
                f"{col!r} missing. VDJdb cluster_members ships it; for any other repertoire call "
                "motif.pwm.infer_boundaries(frame, model) first.")

    rows = []
    for sub in frame.partition_by("motif_id", maintain_order=True):
        r0 = sub.row(0, named=True)
        mid, c, width = r0["motif_id"], int(r0["frame_c"]), int(r0["frame_width"])
        loc = locus or (r0[V_CALL][:3] if r0[V_CALL] else "TRB")
        nd = "ND" if loc in _HAS_D else "N"
        acc = np.zeros((width, 5))                       # V, ND/N, J, VJ, unknown
        w = sub["weight"].to_numpy().astype(float)
        W = w.sum() or 1.0
        for wi, L, ve, js in zip(w, sub["length"].to_list(), sub[v_end].to_list(),
                                 sub[j_start].to_list()):
            d = width - int(L)
            for j in range(width):
                if j < c:
                    p = j
                elif j >= c + d:
                    p = j - d
                else:
                    acc[j, 4] += wi                      # a gap column is templated by nothing
                    continue
                if ve is None or js is None:
                    acc[j, 4] += wi
                elif js <= ve:
                    acc[j, 3] += wi                      # overlapping markup: both segments claim it
                elif p <= ve:
                    acc[j, 0] += wi
                elif p >= js:
                    acc[j, 2] += wi
                else:
                    acc[j, 1] += wi
        acc /= W
        names = ["V", nd, "J", "VJ", "unknown"]
        for j in range(width):
            rows.append((mid, j, *acc[j].tolist(), names[int(np.argmax(acc[j]))]))
    if not rows:
        return pl.DataFrame(schema={"motif_id": pl.Int64, "position": pl.Int32,
                                    "frac_v": pl.Float64, "frac_nd": pl.Float64,
                                    "frac_j": pl.Float64, "frac_vj": pl.Float64,
                                    "frac_unknown": pl.Float64, "source": pl.Utf8})
    return pl.DataFrame(rows, orient="row", schema=[
        ("motif_id", pl.Int64), ("position", pl.Int32), ("frac_v", pl.Float64),
        ("frac_nd", pl.Float64), ("frac_j", pl.Float64), ("frac_vj", pl.Float64),
        ("frac_unknown", pl.Float64), ("source", pl.Utf8)])


def infer_boundaries(frame: pl.DataFrame, model=None, *, locus: str | None = None,
                     threads: int = 0) -> pl.DataFrame:
    """Add amino-acid ``v_end`` / ``j_start`` to a frame using the recombination model.

    Runs :func:`vdjtools.model.viterbi.infer_nt` to recover the most probable nucleotide
    rearrangement for each junction, then converts its V/J boundaries to amino-acid coordinates by
    the majority rule -- a codon counts as templated when at least 2 of its 3 nucleotides are::

        v_end_aa   = (VEnd + 1 - 2) // 3
        j_start_aa = L_aa - 1 - (L_nt - JStart - 2) // 3

    This is the part only vdjtools can do: VDJdb ships boundaries for its own clusters, but a
    paratope motif discovered in someone's repertoire has none.

    Args:
        frame: Output of :func:`motif_frame`.
        model: A loaded model, or ``None`` to load the bundled one for ``locus``.
        locus: Locus; ``None`` infers it from ``v_call``.
        threads: Worker threads for the native search.

    Returns:
        ``frame`` with ``v_end`` and ``j_start`` appended (null where inference failed).

    Raises:
        ImportError: If the native model extension is unavailable.
    """
    from ..model import load_bundled
    from ..model.viterbi import infer_nt

    loc = locus or (frame[V_CALL][0][:3] if frame[V_CALL][0] else "TRB")
    m = model if model is not None else load_bundled(loc, source="olga")

    ve, js = [], []
    for aa, v, j in zip(frame[JUNCTION_AA].to_list(), frame[V_CALL].to_list(),
                        frame[J_CALL].to_list()):
        try:
            # The model is keyed by ALLELE; a gene-level call must be promoted or it silently
            # marginalises over every allele (the documented `_gene_idx` trap).
            best = infer_nt(m, aa, v=_allele(v), j=_allele(j), n_best=1, threads=threads)
        except Exception:
            ve.append(None); js.append(None); continue
        if not best:
            ve.append(None); js.append(None); continue
        b = best[0] if isinstance(best, list) else best
        v_nt = b.get("v_end") if isinstance(b, dict) else getattr(b, "v_end", None)
        j_nt = b.get("j_start") if isinstance(b, dict) else getattr(b, "j_start", None)
        if v_nt is None or j_nt is None:
            ve.append(None); js.append(None); continue
        n_aa, n_nt = len(aa), 3 * len(aa)
        ve.append(max(0, (int(v_nt) + 1 - 2) // 3))
        js.append(min(n_aa - 1, n_aa - 1 - (n_nt - int(j_nt) - 2) // 3))
    return frame.with_columns(pl.Series("v_end", ve, dtype=pl.Int32),
                              pl.Series("j_start", js, dtype=pl.Int32))


def _allele(call: "str | None") -> "str | None":
    """Promote a gene-level call to its ``*01`` allele; the model is keyed by allele."""
    if call is None:
        return None
    first = call.split(",")[0]
    return first if "*" in first else f"{first}*01"


def _demo() -> None:
    """The identities that make the enrichment logo meaningful, checked on synthetic data."""
    rng = np.random.default_rng(0)
    aa = list(AA)
    # A background repertoire with no motif, and a "paratope motif" drawn from the same process.
    bgseqs = ["C" + "".join(rng.choice(aa, 11)) + "F" for _ in range(4000)]
    rep = pl.DataFrame({JUNCTION_AA: bgseqs, V_CALL: ["TRBV19"] * len(bgseqs),
                        J_CALL: ["TRBJ2-7"] * len(bgseqs)})
    members = pl.DataFrame({
        "motif_id": [0] * 40,
        JUNCTION_AA: bgseqs[:40],
        V_CALL: ["TRBV19"] * 40, J_CALL: ["TRBJ2-7"] * 40,
    })
    fr = motif_frame(members)
    pwm = motif_pwm(fr, background=rep, kappa=1.0)
    logo = motif_logo(pwm)
    assert abs(logo.filter(pl.col("symbol") == GAP)["h_sel"].abs().max()) == 0.0

    # Mixed lengths: the gap identity q[j,gap] == f[j,gap] must hold EXACTLY.
    mixed = pl.DataFrame({
        "motif_id": [1] * 6,
        JUNCTION_AA: ["CASSLGQAYEQYF", "CASSLGQAYEQYF", "CASSLGQYEQYF",
                      "CASSLGQYEQYF", "CASSLGAYEQYF", "CASSLGQAAYEQYF"],
        V_CALL: ["TRBV19"] * 6, J_CALL: ["TRBJ2-7"] * 6})
    mrep = pl.DataFrame({JUNCTION_AA: ["C" + "".join(rng.choice(aa, n)) + "F"
                                       for n in (10, 11, 12) for _ in range(1500)],
                         V_CALL: ["TRBV19"] * 4500, J_CALL: ["TRBJ2-7"] * 4500})
    mp = motif_pwm(motif_frame(mixed), background=mrep)
    g = mp.filter(pl.col("symbol") == GAP)
    err = (g["freq"] - g["bg_freq"]).abs().max()
    assert err < 1e-12, f"gap identity broken by {err:.2e}"
    ml = motif_logo(mp)
    assert ml.filter(pl.col("symbol") == GAP)["h_sel"].abs().max() == 0.0

    # Null: control == members => no enrichment anywhere, with no floor and no clipping.
    same = pl.DataFrame({JUNCTION_AA: bgseqs[:40], V_CALL: ["TRBV19"] * 40,
                         J_CALL: ["TRBJ2-7"] * 40})
    nl = motif_logo(motif_pwm(fr, background=same, kappa=0.0))
    assert nl["h_sel"].abs().max() < 1e-9, nl["h_sel"].abs().max()

    # Column height is (1 - gap) * ic, i.e. occupancy applied ONCE.
    tot = (ml.group_by("position").agg(pl.col("h_ic").sum().alias("s"),
                                       pl.col("ic").first(), pl.col("gap_frac").first()))
    for r in tot.iter_rows(named=True):
        if r["ic"] is not None and not math.isnan(r["ic"]):
            assert abs(r["s"] - (1 - r["gap_frac"]) * r["ic"]) < 1e-9

    # IC is gated: one member must not draw a full-height column.
    one = pl.DataFrame({"motif_id": [2], JUNCTION_AA: ["CASSLGQAYEQYF"],
                        V_CALL: ["TRBV19"], J_CALL: ["TRBJ2-7"]})
    ol = motif_logo(motif_pwm(motif_frame(one), background=rep))
    assert ol["ic"].is_null().all() or ol["ic"].is_nan().all()

    # The background is never zero, so the enrichment height is genuinely bounded.
    assert pwm["bg_qmin"].min() > 0
    print(f"pwm: gap identity {err:.1e}, null |h_sel| {nl['h_sel'].abs().max():.1e}, "
          f"bg_qmin {pwm['bg_qmin'][0]:.4f}")


if __name__ == "__main__":
    _demo()
