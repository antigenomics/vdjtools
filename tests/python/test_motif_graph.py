"""Discovery stage: edges, communities, presets, the tcrnet grouping, and the E floor."""
from __future__ import annotations

import random

import numpy as np
import polars as pl
import pytest

pytest.importorskip("vdjmatch")

from vdjtools.biomarker.paratope import paratope_motifs  # noqa: E402
from vdjtools.io.schema import COUNT, FREQ, JUNCTION_AA, J_CALL, V_CALL  # noqa: E402
from vdjtools.motif import communities, discover, edges, presets  # noqa: E402
from vdjtools.motif.pipeline import summarize  # noqa: E402
from vdjtools.overlap.tcrnet import GroupedControl, build_grouped_control, tcrnet  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"


def _frame(seqs, v="TRBV19", j="TRBJ2-7"):
    n = len(seqs)
    return pl.DataFrame({
        JUNCTION_AA: seqs,
        V_CALL: [v] * n if isinstance(v, str) else v,
        J_CALL: [j] * n if isinstance(j, str) else j,
        COUNT: [10] * n,
        FREQ: [1.0 / n] * n,
    })


def _star(centre="CASSLGQAYEQYF", letters="LIVMFYWK", pos=4):
    """One-substitution variants of ``centre`` at ``pos`` — a clique under Hamming-1."""
    return [centre[:pos] + r + centre[pos + 1:] for r in letters]


def _noise(n, length=13, seed=0):
    rng = random.Random(seed)
    return ["CASS" + "".join(rng.choice(AA) for _ in range(length - 4)) for _ in range(n)]


# --------------------------------------------------------------------------- edges


def test_edges_are_canonical_deduplicated_and_length_matched():
    """Under a substitution-only scope every edge joins equal-length junctions.

    This is why `edges` has no `same_length` option and why the `strict` preset groups on (V, J)
    rather than (V, J, L): Hamming distance is undefined between unequal lengths, so adding length
    to the partition key can only cost time.
    """
    df = _frame(_star() + _noise(200))
    e = edges(df, scope="1,0,0,1")
    assert e.height > 0
    assert (e["a_idx"] < e["b_idx"]).all()
    assert e.height == e.unique(subset=["a_idx", "b_idx"]).height
    assert (e["len_diff"] == 0).all(), "a substitution-only scope produced a length-crossing edge"
    assert (e["dist"] == 1).all()


def test_edges_respect_the_vj_partition():
    df = _frame(["CASSLGQAYEQYF"] * 3, v=["TRBV19", "TRBV19", "TRBV5-1"],
                j=["TRBJ2-7", "TRBJ2-7", "TRBJ2-7"])
    pairs = set(zip(*edges(df, scope="1,0,0,1").select("a_idx", "b_idx").to_numpy().T.tolist()))
    assert (0, 1) in pairs
    assert (0, 2) not in pairs, "identical junctions with different V must not be joined"
    free = edges(df, scope="1,0,0,1", match_v=False)
    assert (0, 2) in set(zip(*free.select("a_idx", "b_idx").to_numpy().T.tolist()))


def test_edges_dist_is_null_above_one_total_edit():
    """`dist` is a real distance or nothing — never a substitution count masquerading as one."""
    e = edges(_frame(_star() + _noise(50)), scope="2,0,0,2")
    assert e.height > 0
    assert e["dist"].null_count() == e.height


def test_levenshtein_scope_admits_an_indel():
    seqs = ["CASSLGQAYEQYF", "CASSLGQYEQYF"]      # one deletion apart
    e = edges(_frame(seqs), scope="1,1,1,1")
    assert e.height == 1 and e["len_diff"].to_list() == [-1]
    assert edges(_frame(seqs), scope="1,0,0,1").height == 0


# --------------------------------------------------------------------------- communities


def test_communities_reproduce_the_paratope_motif_partition():
    """The public `paratope_motifs()` grouping is unchanged by the reimplementation.

    `paratope_motifs` used a hand-rolled union-find; it now calls `edges` + scipy connected
    components. Same input, same partition -- checked as a set of frozensets so the arbitrary
    label numbering cannot make this pass or fail spuriously.
    """
    df = _frame(_star() + _star("CASSPRTGELFFX"[:13], "AG") + _noise(400, seed=3))
    meta = paratope_motifs(df, scope="1,0,0,1")
    assert meta.height == df.select(JUNCTION_AA, V_CALL, J_CALL).unique().height

    uniq = df.select(JUNCTION_AA, V_CALL, J_CALL).unique(maintain_order=True)
    lab = communities(edges(uniq, scope="1,0,0,1"), uniq.height, method="components")
    direct = {frozenset(np.flatnonzero(lab == k).tolist()) for k in set(lab.tolist())}
    by_id = (meta.join(uniq.with_row_index("_i"), on=[JUNCTION_AA, V_CALL, J_CALL])
             .group_by("motif_id").agg(pl.col("_i")))
    viaapi = {frozenset(r) for r in by_id["_i"].to_list()}
    assert viaapi == direct

    # The planted 8-member star must be one group and must not have swallowed the noise.
    sizes = sorted(len(s) for s in direct)
    assert sizes[-1] == 8, f"largest component is {sizes[-1]}, expected the planted 8-star"


def test_communities_never_merge_components():
    e = pl.DataFrame({"a_idx": [0, 1, 3, 4], "b_idx": [1, 2, 4, 5],
                      "n_subs": [1] * 4, "len_diff": [0] * 4, "dist": [1] * 4},
                     schema_overrides={"a_idx": pl.UInt32, "b_idx": pl.UInt32,
                                       "n_subs": pl.UInt32, "len_diff": pl.Int32,
                                       "dist": pl.Int32})
    for method in ("components", "leiden", "louvain", "dbscan"):
        try:
            lab = communities(e, 7, method=method, min_samples=2)
        except ImportError:
            continue                                  # optional extra not installed
        assert len(set(lab[:3].tolist())) == 1, method
        assert not set(lab[:3].tolist()) & set(lab[3:6].tolist()), f"{method} merged components"
        assert lab[6] not in lab[:6], f"{method} attached the isolate"


def test_leiden_is_seeded():
    pytest.importorskip("leidenalg")
    e = edges(_frame(_star() + _noise(120, seed=7)), scope="1,0,0,1")
    a = communities(e, 128, method="leiden", seed=0)
    b = communities(e, 128, method="leiden", seed=0)
    assert (a == b).all()


def test_communities_rejects_a_bad_method():
    with pytest.raises(ValueError, match="method must be one of"):
        communities(pl.DataFrame(schema={"a_idx": pl.UInt32, "b_idx": pl.UInt32}), 1, method="x")


# --------------------------------------------------------------------------- presets


def test_preset_grouping_is_coherent_with_its_scope():
    """A length-fixing grouping cannot calibrate a length-crossing neighbourhood."""
    from vdjtools.motif.presets import MotifPreset

    with pytest.raises(ValueError, match="crosses it"):
        MotifPreset(name="bad", rank="avoid", summary="s", use_cases="u",
                    scope="1,1,1,1", grouping="vjl")
    assert presets.get("indel").grouping in ("none", "v", "vj")


def test_presets_are_distinct_and_documented():
    seen = set()
    for name in presets.PRESETS:
        p = presets.get(name)
        assert p.rank in ("recommended", "specific", "avoid")
        assert p.summary and p.use_cases
        key = tuple(sorted(presets.params(name).items()))
        assert key not in seen, f"{name} duplicates another preset"
        seen.add(key)
    assert presets.table().height == len(presets.PRESETS)


# --------------------------------------------------------------------------- tcrnet grouping


def _control_frame(n=4000, seed=11):
    rng = random.Random(seed)
    vs = [f"TRBV{i}" for i in range(1, 21)]
    js = [f"TRBJ{i}-{k}" for i in (1, 2) for k in range(1, 7)]
    seqs = ["CASS" + "".join(rng.choice(AA) for _ in range(9)) for _ in range(n)]
    return pl.DataFrame({JUNCTION_AA: seqs,
                         V_CALL: [rng.choice(vs) for _ in range(n)],
                         J_CALL: [rng.choice(js) for _ in range(n)]})


def test_grouped_control_backs_off_and_caches():
    gc = GroupedControl(_control_frame(), grouping="vj", min_control=100)
    idx, level, n = gc.index_for({"v": "TRBV1", "j": "TRBJ1-1", "l": 13})
    # 4000 sequences over 20 V x 12 J is ~17 per cell, well under min_control -> back off.
    assert level in ("v", "none") and n >= 100
    assert gc.index_for({"v": "TRBV1", "j": "TRBJ1-1", "l": 13})[0] is idx, "index not cached"

    coarse = GroupedControl(_control_frame(), grouping="vj", min_control=1)
    _, level2, n2 = coarse.index_for({"v": "TRBV1", "j": "TRBJ1-1", "l": 13})
    assert level2 == "vj" and n2 < 100, "a permissive min_control must stay at the vj level"


def test_grouping_is_reported_and_control_is_built_once():
    ctl = _control_frame()
    gc = build_grouped_control(ctl, grouping="v", min_control=50)
    df = _frame(_star() + _noise(100, seed=5))
    res = tcrnet(df, control=gc, locus="TRB", scope="1,0,0,1", grouping="v")
    assert set(res["grouping_used"].unique().to_list()) <= {"v", "none"}
    assert (res["n_control_group"] > 0).all()

    # Reusing one GroupedControl across samples must not rebuild the level tables.
    before = len(gc._cache)
    tcrnet(_frame(_noise(80, seed=6)), control=gc, locus="TRB", grouping="v")
    assert len(gc._cache) == before, "a second sample rebuilt control indexes"


def test_empty_control_ball_uses_the_rule_of_three_not_zero():
    """With no control neighbour, E must be 3N/M — not 0, which makes every p_enrichment 0."""
    import seqtree

    df = _frame(_star())
    far = seqtree.Index.build(["CWWWWWWWWWWWF", "CYYYYYYYYYYYF"], alphabet="aa")
    res = tcrnet(df, control=far, locus="TRB", scope="1,0,0,1")
    assert (res["n_control"] == 0).all()
    assert (res["E"] > 0).all(), "E collapsed to 0 on an empty control ball"
    assert np.allclose(res["E"].to_numpy(), 3.0 * df.height / 2)
    assert (res["p_enrichment"] > 0).all(), "p_enrichment == 0 from an uninformative control"


def test_prebuilt_index_degrades_to_ungrouped_rather_than_raising():
    import seqtree

    idx = seqtree.Index.build(_noise(300, seed=9), alphabet="aa")
    res = tcrnet(_frame(_star()), control=idx, locus="TRB", grouping="vj")
    assert set(res["grouping_used"].unique().to_list()) == {"none"}


def test_allele_resolved_sample_still_groups():
    """An allele-resolved sample must group against a gene-level control, not fall back.

    `generate()` emits `TRBV10-1*01` while every control repertoire stores `TRBV10-1`. Comparing
    them verbatim matches nothing, so the whole sample would silently drop to grouping='none' --
    the `_gene_idx` failure class. Group keys are therefore stripped to gene resolution; the
    reported v_call keeps its allele.
    """
    ctl = _control_frame()
    sample = _frame(_star(), v="TRBV19*01", j="TRBJ1-1")
    res = tcrnet(sample, control=ctl, locus="TRB", grouping="v", min_control=10)
    assert set(res["grouping_used"].unique().to_list()) == {"v"}, "grouping fell back on alleles"
    assert res[V_CALL].to_list()[0] == "TRBV19*01", "the reported v_call lost its allele"


def test_incompatible_gene_naming_raises():
    """Genuinely disjoint naming (not mere allele resolution) must be an error, not a silent fallback."""
    ctl = _control_frame()
    sample = _frame(_star(), v="TCRBV19-01")           # Adaptive-style name, no IMGT overlap
    with pytest.raises(ValueError, match="the control does not contain"):
        tcrnet(sample, control=ctl, locus="TRB", grouping="vj")


def test_the_overlap_guard_is_on_clonotype_mass_not_gene_names():
    """A single gene can be a large share of a repertoire while being one name out of fifty.

    The control repertoires collapse germline-identical paralogs onto one representative -- they
    carry TRBV12-4 but not TRBV12-3 -- and TRBV12-3 alone is 7.3% of a real sample. A name-based
    check passes that (49 of 50 names known) and the mass is silently miscalibrated.
    """
    ctl = _control_frame()
    known = ctl[V_CALL].unique().to_list()
    # 49 of 50 names shared, but the unknown one carries most of the clonotypes.
    seqs = _noise(400, seed=41)
    v = ["TRBV12-3"] * 300 + [known[i % len(known)] for i in range(100)]
    with pytest.raises(ValueError, match="the control does not contain"):
        tcrnet(_frame(seqs, v=v), control=ctl, locus="TRB", grouping="vj")
    # The same sample with the mass inside the control's vocabulary is fine.
    v_ok = [known[i % len(known)] for i in range(400)]
    tcrnet(_frame(seqs, v=v_ok), control=ctl, locus="TRB", grouping="v", min_control=10)


def test_indel_scope_rejects_a_length_fixing_grouping():
    with pytest.raises(ValueError, match="grouping must be one of"):
        tcrnet(_frame(_star()), control=_control_frame(), locus="TRB", grouping="nonsense")


# --------------------------------------------------------------------------- discover


def test_discover_recovers_a_planted_motif_and_nothing_else():
    motif = _star()
    df = _frame(motif + _noise(400, seed=13))
    gc = GroupedControl(_frame(_noise(400, seed=13)), grouping="none")
    members, summary = discover(df, preset="strict", control=gc, top_n=12, min_size=3,
                                extend=False)
    assert members.height and summary.height >= 1
    top = summary.row(0, named=True)
    got = set(members.filter(pl.col("motif_id") == top["motif_id"])[JUNCTION_AA].to_list())
    assert got <= set(motif), f"noise leaked into the motif: {sorted(got - set(motif))}"
    assert len(got) >= 5
    assert top["lengths"] == "13" and top["n_len"] == 1
    assert top["n_v"] == 1 and top["n_j"] == 1
    assert summary["size"].sum() == members.height
    assert set(members["member_role"].unique().to_list()) == {"core"}


def test_discover_extension_labels_and_weights_recruits():
    motif = _star(letters="LIVM")
    extra = _star(letters="PQ")                       # same star, weaker members
    df = _frame(motif + extra + _noise(400, seed=17))
    gc = GroupedControl(_frame(_noise(400, seed=17)), grouping="none")
    members, _ = discover(df, preset="strict", control=gc, top_n=4, min_size=3, extend=True)
    roles = dict(zip(members[JUNCTION_AA].to_list(), members["member_role"].to_list()))
    assert any(r == "extended" for r in roles.values()), "extension recruited nothing"
    ext = members.filter(pl.col("member_role") == "extended")
    assert (ext["weight"] == 0.0).all(), "extended members must carry the preset w_ext (0)"
    assert (members.filter(pl.col("member_role") == "core")["weight"] == 1.0).all()


def test_discover_returns_empty_frames_when_nothing_is_enriched():
    df = _frame(_noise(200, seed=19))
    gc = GroupedControl(_frame(_noise(5000, seed=20)), grouping="none")
    members, summary = discover(df, preset="strict", control=gc, min_size=50)
    assert members.height == 0 and summary.height == 0


def test_summarize_is_empty_safe():
    out = summarize(pl.DataFrame(schema={"motif_id": pl.Int64}))
    assert out.height == 0 and "freq_sum" in out.columns
