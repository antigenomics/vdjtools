"""Named stringency levels for paratope motif discovery.

Discovery has half a dozen coupled knobs -- the edit scope, whether V and J must match, the grouping
the enrichment test calibrates within, the community algorithm, the significance cut -- and most
combinations are wrong. A preset is one coherent setting, documented and **ranked**, so a choice is
made by intent rather than by guessing at parameters.

Ranks follow :mod:`vdjtools.signature.presets`:

``recommended``
    Use this unless you have a reason not to.
``specific``
    Correct for a stated purpose and wrong outside it.
``avoid``
    Present as a control or a reproduction target. Named so choosing it is deliberate.

**The coupling that matters.** ``grouping`` must describe the same neighbourhood the edges do, or
the expected degree is calibrated against a different ball than the one being clustered. That is why
``strict`` (substitution-only) and ``indel`` (Levenshtein) both use ``"vj"``, and why ``"l"``
(length-only) is rejected outright under an indel scope: a length-``L`` control degree is not the
null for a degree counted across ``L-1, L, L+1``.
"""
from __future__ import annotations

from dataclasses import dataclass

#: TCRnet groupings that are coherent with a scope allowing insertions or deletions. A grouping
#: that fixes junction length cannot calibrate a neighbourhood that crosses lengths.
_INDEL_SAFE_GROUPING = ("none", "v", "vj")


@dataclass(frozen=True)
class MotifPreset:
    """One named discovery setting, with everything a user needs to judge it."""

    name: str
    rank: str                   # recommended | specific | avoid
    summary: str
    use_cases: str
    notes: str = ""
    # graph
    scope: str = "1,0,0,1"      # vdjmatch "subs,ins,dels,total"
    match_v: bool = True
    match_j: bool = True
    method: str = "components"  # motif.cluster.communities method
    resolution: float = 1.0
    # tcrnet prefilter
    grouping: str = "vj"        # none | l | v | vj | vjl
    by: str = "q_value"         # which tcrnet column the significance cut applies to
    alpha: float = 0.05
    min_degree: int = 2
    # assembly
    extend_rounds: int = 1
    w_ext: float = 0.0          # PWM weight of an extension-recruited member
    min_size: int = 3

    def __post_init__(self) -> None:
        allows_indel = self.scope.split(",")[1] != "0" or self.scope.split(",")[2] != "0"
        if allows_indel and self.grouping not in _INDEL_SAFE_GROUPING:
            raise ValueError(f"preset {self.name!r}: grouping={self.grouping!r} fixes junction "
                             f"length but scope={self.scope!r} crosses it")


PRESETS: dict[str, MotifPreset] = {}


def _add(p: MotifPreset) -> MotifPreset:
    PRESETS[p.name] = p
    return p


_add(MotifPreset(
    name="strict",
    rank="recommended",
    summary="Fixed V, J and junction length. One substitution joins two clonotypes.",
    use_cases="Recovering a known public motif; any comparison against VDJdb's own clusters, which "
              "are built this way; the tightest paratope motif a repertoire will support.",
    scope="1,0,0,1", match_v=True, match_j=True, grouping="vj", min_size=3,
    notes="Hamming distance is only defined between equal-length strings, so length is fixed by "
          "the scope and does not need to be in the partition key -- adding it was measured to "
          "return a bitwise identical edge set for 5x the wall-clock. grouping is 'vj' rather than "
          "'vjl' for the same reason on the calibration side.",
))

_add(MotifPreset(
    name="indel",
    rank="recommended",
    summary="Same V and J, junction lengths may differ by one. The general-purpose setting.",
    use_cases="De-novo discovery in a real repertoire, where a motif's members differ by an "
              "N-region insertion or a deletion as well as by substitution.",
    scope="1,1,1,1", match_v=True, match_j=True, grouping="vj", min_size=3,
    notes="Levenshtein-1 on both sides -- the graph and the background describe the same "
          "neighbourhood, which is what makes the expected degree meaningful. This is the default.",
))

_add(MotifPreset(
    name="wide",
    rank="specific",
    summary="Two substitutions. Dense enough that modularity communities beat connected components.",
    use_cases="A motif whose members are known to be diverse, or a small epitope-specific set where "
              "a one-substitution graph leaves everything a singleton.",
    scope="2,0,0,2", match_v=True, match_j=True, method="leiden", grouping="vj", min_size=5,
    notes="Requires the TCRnet prefilter: mean degree reaches roughly 30 without it, and "
          "single-linkage then chains unrelated families into one component. method='leiden' needs "
          "`pip install 'vdjtools[cluster]'`.",
))

_add(MotifPreset(
    name="legacy_vdjdb",
    rank="avoid",
    summary="The algorithm behind VDJdb's shipped motif_pwms.txt, for comparison only.",
    use_cases="Reproducing the published clustering to see what changed. Not for new analysis.",
    scope="1,0,0,1", match_v=False, match_j=False, grouping="none", by="p_enrichment",
    min_degree=2, extend_rounds=2, w_ext=1.0, min_size=5,
    notes="Reproduces the METHOD of compute_vdjdb_motifs.Rmd -- Hamming-1 with no V/J constraint, "
          "an uncorrected p-value, degree >= 2, two expansion rounds, csz >= 5, and extended "
          "members at full PWM weight. It cannot reproduce that pipeline's OUTPUT, which ran per "
          "epitope over VDJdb subsets against a control pool pinned only by a Zenodo DOI. Ranked "
          "'avoid' because the uncorrected p and the missing V/J constraint are both defects.",
))


def get(name: str) -> MotifPreset:
    """Look up a preset, with the valid names in the error."""
    if name not in PRESETS:
        raise KeyError(f"unknown motif preset {name!r}; available: {', '.join(sorted(PRESETS))}")
    return PRESETS[name]


def params(name: str) -> dict:
    """A preset's tunable fields as a plain dict, ready to splat into :func:`~.discover.discover`."""
    p = get(name)
    return {k: getattr(p, k) for k in
            ("scope", "match_v", "match_j", "method", "resolution", "grouping", "by", "alpha",
             "min_degree", "extend_rounds", "w_ext", "min_size")}


def table():
    """Every preset as a polars DataFrame — the documentation, machine-readable."""
    import polars as pl

    order = {"recommended": 0, "specific": 1, "avoid": 2}
    rows = [{"preset": p.name, "rank": p.rank, "scope": p.scope, "match_v": p.match_v,
             "match_j": p.match_j, "grouping": p.grouping, "method": p.method, "by": p.by,
             "alpha": p.alpha, "min_degree": p.min_degree, "min_size": p.min_size,
             "extend_rounds": p.extend_rounds, "w_ext": p.w_ext, "summary": p.summary,
             "use_cases": p.use_cases, "notes": p.notes}
            for p in PRESETS.values()]
    return pl.DataFrame(rows).sort(pl.col("rank").replace_strict(order, default=3))


def _demo() -> None:
    """Presets must be distinct, well-ranked, and internally coherent."""
    seen = {}
    for name, p in PRESETS.items():
        assert p.rank in ("recommended", "specific", "avoid"), (name, p.rank)
        assert len(p.scope.split(",")) == 4, f"{name}: malformed scope {p.scope!r}"
        assert p.by in ("q_value", "p_enrichment"), (name, p.by)
        assert 0.0 <= p.w_ext <= 1.0, (name, p.w_ext)
        assert p.min_size >= 1 and p.min_degree >= 0
        assert p.summary and p.use_cases, f"{name} is undocumented"
        seen[name] = tuple(sorted(params(name).items()))
    assert len(set(seen.values())) == len(seen), "two presets resolve identically"
    assert params("indel")["scope"] == "1,1,1,1"
    assert get("legacy_vdjdb").by == "p_enrichment", "the legacy path is uncorrected by design"
    assert not get("legacy_vdjdb").match_v, "the legacy path had no V constraint"
    assert get("strict").grouping == "vj", "vjl was measured to buy nothing over vj"

    # The coupling guard must actually fire: an indel scope with a length-fixing grouping.
    try:
        MotifPreset(name="bad", rank="avoid", summary="x", use_cases="x",
                    scope="1,1,1,1", grouping="vjl")
    except ValueError as e:
        assert "crosses it" in str(e)
    else:
        raise AssertionError("an indel scope with grouping='vjl' must be rejected")

    assert table().height == len(PRESETS)
    print("motif presets: " + ", ".join(f"{n}({PRESETS[n].rank})" for n in sorted(PRESETS)))


if __name__ == "__main__":
    _demo()
