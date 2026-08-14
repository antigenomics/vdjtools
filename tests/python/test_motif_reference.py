"""The reference validations: known motifs must come back, or the algorithm is wrong.

These are not "does it return something" tests. Each one names a motif that is established in the
literature or shipped in a database, and demands that blind discovery recover it. Every threshold is
a measured number with the measurement recorded beside it.

Gated on ``RUN_COHORT=1`` except the VDJdb bundle reproduction, which is marked ``slow``.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("vdjmatch")

from vdjtools.io import read  # noqa: E402
from vdjtools.model.reference import collapse_paralogs  # noqa: E402
from vdjtools.motif import (  # noqa: E402
    communities, discover_cohort, edges, motif_frame, motif_logo, motif_pwm, motif_scores,
)
from vdjtools.motif.pipeline import load_control  # noqa: E402
from vdjtools.motif.vdjdb import load_cluster_members  # noqa: E402
from vdjtools.overlap.tcrnet import build_grouped_control  # noqa: E402

cohort = pytest.mark.skipif(not os.getenv("RUN_COHORT"),
                            reason="set RUN_COHORT=1 to run the reference validations")

ANKS = Path.home() / "hf/airr_ankspond/new"
TBEV = Path.home() / "hf/airr_tbev_vac"

#: The published ankylosing-spondylitis TRBV9/TRBJ2-3 motif (Komech 2018 Rheumatology 57:1097,
#: plus CASSVGTYSTDTQYF added by Yang 2022 Nature). The eight the owner names are the first eight.
AS_MOTIF = ["CASSVGLYSTDTQYF", "CASSVATYSTDTQYF", "CASSVGVYSTDTQYF", "CASSLGLFSTDTQYF",
            "CASSAGLFSTDTQYF", "CASSPGLFSTDTQYF", "CASSVGLFSTDTQYF", "CASSAGLYSTDTQYF"]
AS_EXTRA = ["CASSVGGFGDTQYF", "CASSVGTYSTDTQYF"]


@pytest.fixture(scope="module")
def control():
    try:
        return build_grouped_control(load_control(species="human", locus="TRB"),
                                     grouping="vj", locus="TRB")
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"control repertoire unavailable: {e}")


# --------------------------------------------------------------------------- paralogs


def test_germline_identical_paralogs_collapse_to_one_representative():
    """TRBV12-3 and TRBV12-4 have identical CDR3-region germline and MUST share a group.

    This is not a nicety. The control repertoires are annotated with TRBV12-4 and never TRBV12-3,
    while MiXCR-derived samples use TRBV12-3 for the same sequences -- and TRBV12-3 alone is 7.3% of
    a real TCRB repertoire. Without collapsing, 7.3% of every sample lands in a V/J group the
    control has never seen, backs off to the ungrouped control, and is then scored as a
    V-restricted degree against a whole-repertoire expectation. Measured consequence before the
    fix: yellow-fever discovery returned 301 families of up to 3,096 members, every top family
    TRBV12-3. After: 76 families, median size 5.
    """
    m = collapse_paralogs("TRB")
    assert m["TRBV12-3"] == m["TRBV12-4"], "the paralog pair did not collapse"
    assert m["TRBV6-2"] == m["TRBV6-3"] == m["TRBV6-5"]
    assert "TRBV9" not in m, "TRBV9 has no germline twin and must not be remapped"
    assert len({v for v in m.values()}) < len(m), "the map must be many-to-one"
    # Idempotent: applying it twice changes nothing.
    assert all(m.get(v, v) == v for v in m.values())


# --------------------------------------------------------------------------- VDJdb bundle


@pytest.mark.slow
def test_the_vdjdb_motif_bundle_is_reproduced_exactly():
    """Every shipped VDJdb cluster must come back from our graph, member for member.

    VDJdb's ``cluster_members.txt`` is built by an independent R pipeline (Hamming-1, no V/J
    constraint, connected components, csz >= 5). Running the same construction through
    ``motif.graph.edges`` + ``motif.cluster.communities`` on the same input must give the same
    partition. Measured 2026-08-14 over the first 40 human epitopes: **1,060 of 1,060** reference
    clusters reproduced at recall 1.000 and precision 1.000.
    """
    import vdjmatch.db as db

    cm = load_cluster_members()
    v = (db.load(asset="slim").filter(pl.col("species") == "HomoSapiens")
         .select(pl.col("cdr3").alias("junction_aa"), "gene",
                 pl.col("v").alias("v_call"), pl.col("j").alias("j_call"), "epitope")
         .drop_nulls(["junction_aa", "v_call", "j_call"]).unique())

    checked = exact = 0
    eps = cm.filter(pl.col("species") == "HomoSapiens")["epitope"].unique().to_list()[:40]
    for ep in eps:
        ref_ep = cm.filter((pl.col("epitope") == ep) & (pl.col("species") == "HomoSapiens"))
        for gene in ref_ep["gene"].unique().to_list():
            ref = ref_ep.filter(pl.col("gene") == gene)
            pool = (v.filter((pl.col("epitope") == ep) & (pl.col("gene") == gene))
                    .unique(subset="junction_aa"))
            if pool.height < 5:
                continue
            lab = communities(edges(pool, scope="1,0,0,1", match_v=False, match_j=False),
                              pool.height, method="components")
            ours = pool.with_columns(pl.Series("cl", lab))
            for cid, grp in ref.group_by("cid"):
                mem = set(grp["junction_aa"].to_list())
                got = ours.filter(pl.col("junction_aa").is_in(pl.Series(sorted(mem)).implode()))
                if not got.height:
                    continue
                top = got.group_by("cl").len().sort("len", descending=True)
                best, ourset = int(top["len"][0]), ours.filter(pl.col("cl") == top["cl"][0])
                checked += 1
                exact += (best == len(mem) and ourset.height == len(mem))
    assert checked >= 500, f"only {checked} reference clusters checked"
    assert exact == checked, f"only {exact}/{checked} clusters reproduced exactly"


# --------------------------------------------------------------------------- ankylosing spondylitis


@cohort
def test_the_ankylosing_spondylitis_motif_is_recovered_with_every_named_member(control):
    """The canonical TRBV9/TRBJ2-3 AS motif, found blind, with all eight published members.

    Measured 2026-08-14, ``discover_cohort(preset="strict", extend_rounds=2)`` over the 26 AS/B27+
    donors of ``airr_ankspond/new`` against a healthy control: 186 families; the family containing
    CASSVGLYSTDTQYF has 175 length-15 members across 23 donors, contains **8/8** of the named
    sequences plus CASSVGTYSTDTQYF, and its PWM consensus is exactly ``CASSVGLYSTDTQYF``.
    In the 12 healthy B27+ donors, **zero** canonical members appear in any family, in any role.

    WARNING: B27 is 26/27 confounded with AS here, so only this B27-matched contrast separates
    disease from carriage; and only ``new/`` is loaded, since 38 of the 40 ``old/`` donors reappear.
    """
    if not ANKS.exists():
        pytest.skip(f"{ANKS} not available")
    md = pl.read_csv(ANKS / "metadata.tsv", separator="\t", infer_schema_length=10_000)

    def load(status, b27):
        sel = md.filter((pl.col("disease_status") == status) & (pl.col("b27") == b27))
        return {r["donor_id"]: read(ANKS / f"{r['sample_name']}.tsv.gz", fmt="airr")
                for r in sel.iter_rows(named=True)
                if (ANKS / f"{r['sample_name']}.tsv.gz").exists()}

    as_pos, hd_pos = load("as", "pos"), load("hd", "pos")
    assert len(as_pos) >= 20 and len(hd_pos) >= 10

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, s = discover_cohort(as_pos, control=control, preset="strict", locus="TRB",
                               min_donors=2, min_size=3, extend_rounds=2)
        mh, _ = discover_cohort(hd_pos, control=control, preset="strict", locus="TRB",
                                min_donors=2, min_size=3, extend_rounds=2)

    tgt = m.filter(pl.col("junction_aa") == "CASSVGLYSTDTQYF")
    assert tgt.height, "the canonical clonotype is not in any paratope motif"
    fam = m.filter(pl.col("motif_id") == tgt["motif_id"][0])
    present = set(fam["junction_aa"].to_list())

    missing = [x for x in AS_MOTIF if x not in present]
    assert not missing, f"the family is missing published members: {missing}"
    row = s.filter(pl.col("motif_id") == tgt["motif_id"][0]).row(0, named=True)
    assert row["n_donors"] >= 15, f"only {row['n_donors']} donors; measured 23"
    assert row["v_call"] == "TRBV9" and row["j_call"] == "TRBJ2-3"

    # The PWM consensus IS the canonical clonotype.
    fam15 = (fam.unique(subset="junction_aa").filter(pl.col("junction_aa").str.len_chars() == 15)
             .with_columns(pl.lit(1.0).alias("weight")))
    logo = motif_logo(motif_pwm(motif_frame(fam15), background=load_control(locus="TRB"),
                                locus="TRB"))
    assert motif_scores(logo)["consensus"][0] == "CASSVGLYSTDTQYF"
    # Germline flanks flat, non-templated core selected.
    res = logo.filter(pl.col("symbol") != "-")
    flank = res.filter(pl.col("position").is_in(pl.Series([0, 1, 2, 3, 12, 13, 14]).implode()))
    core = res.filter((pl.col("position") >= 4) & (pl.col("position") <= 8))
    assert float(flank["h_sel"].abs().max()) < 0.3
    assert float(core["h_sel"].max()) > 0.5

    # And it is absent from the B27-matched healthy controls.
    n_hd = mh.filter(pl.col("junction_aa").is_in(pl.Series(AS_MOTIF + AS_EXTRA).implode())).height
    assert n_hd == 0, f"{n_hd} canonical members surfaced in healthy B27+ donors; expected 0"


# --------------------------------------------------------------------------- yellow fever


@cohort
def test_yellow_fever_paratope_motifs_contain_tetramer_confirmed_llw_tcrs(control):
    """Day-15 discovery recovers the LLWNGPMAV public response, verified against tetramer data.

    The reference is VDJdb's 2,138 unique TRB CDR3aa for LLWNGPMAV (HLA-A*02:01, NS4b), 100%
    tetramer/dextramer-sorted -- see SOURCES.md, which also records that 2,071 of them are
    donor-disjoint from this cohort.

    Measured 2026-08-14 over day-15 libraries of donors P1, P2, Q1, S1: 76 families, median size 5;
    **10 reference TCRs recovered across 2 families**, the larger being ``motif_id`` 599 --
    TRBV15/TRBJ2-7, length 13, 17 members of which **8 are tetramer-confirmed**, best q = 5.6e-11.
    TRBV15/TRBJ2-7 is the second-commonest V/J pairing for this epitope in VDJdb (95 records), so
    the family is the known public response and not an artefact.
    """
    import vdjmatch.db as db
    from huggingface_hub import hf_hub_download

    slim = db.load(asset="slim")
    llw = (slim.filter((pl.col("epitope") == "LLWNGPMAV") & (pl.col("gene") == "TRB"))
           ["cdr3"].drop_nulls().unique())
    assert llw.len() > 1_500, f"only {llw.len()} LLWNGPMAV records; is the release stale?"

    try:
        samples = {d: read(hf_hub_download("isalgo/airr_yfv19", f, repo_type="dataset"),
                           fmt="airr")
                   for d, f in {"P1": "P1_15_F1.airr.tsv.gz", "P2": "P2_15_F1.airr.tsv.gz",
                                "Q1": "Q1_15_F1.airr.tsv.gz", "S1": "S1_15_F1.airr.tsv.gz"}.items()}
    except Exception as e:                                   # offline
        pytest.skip(f"yellow-fever samples unavailable: {e}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, s = discover_cohort(samples, control=control, preset="indel", locus="TRB",
                               min_donors=1, min_size=3, extend_rounds=1)

    # The paralog fix is what keeps this sane; without it families reached 3,096 members.
    assert int(s["size"].median()) <= 30, f"median family size {int(s['size'].median())}; measured 5"
    assert int(s["size"].max()) < 1_000, f"largest family {int(s['size'].max())}; measured 193"

    hit = m.filter(pl.col("junction_aa").is_in(llw.implode()))
    assert hit["junction_aa"].n_unique() >= 5, (
        f"only {hit['junction_aa'].n_unique()} tetramer-confirmed LLWNGPMAV TCRs recovered; "
        "measured 10")
    best = (hit.group_by("motif_id").agg(pl.col("junction_aa").n_unique().alias("n"))
            .sort("n", descending=True).row(0, named=True))
    assert best["n"] >= 4, f"the best family carries {best['n']} reference TCRs; measured 8"
    top = s.filter(pl.col("motif_id") == best["motif_id"]).row(0, named=True)
    assert top["v_call"] == "TRBV15" and top["j_call"] == "TRBJ2-7", (top["v_call"], top["j_call"])

    # ---- and the enrichment test has to say so, against a control repertoire annotated the same
    # way. Listing hits proves nothing: public high-Pgen junctions match VDJdb in every repertoire.
    # Measured 2026-08-14 -- all records, per clonotype: 10/38 matched sample clonotypes are
    # LLWNGPMAV against 479/10,743 in the control, log2 OR +2.98, q = 8.0e-5, rank 1 of 12 tested
    # and the only significant one. Restricting VDJdb to its OWN motif clusters sharpens it to
    # 10/11 vs 192/2,740, log2 OR +6.53, q = 7.3e-11, with 2 epitopes left to test.
    from vdjtools.motif import annotate, epitope_enrichment

    ctl = load_control(species="human", locus="TRB")
    # Filter the frame already loaded; a second db.load() is a second network round trip and the
    # only thing in this test that has ever failed for a reason unrelated to the algorithm.
    full = slim.filter((pl.col("species") == "HomoSapiens") & (pl.col("gene") == "TRB"))
    e = epitope_enrichment(annotate(m, full, scope="0,0,0,0"),
                           annotate(ctl, full, scope="0,0,0,0"), db=full)
    assert e["epitope"][0] == "LLWNGPMAV", f"top epitope is {e['epitope'][0]}, expected LLWNGPMAV"
    llw = e.row(0, named=True)
    assert llw["q_value"] < 1e-3, f"LLWNGPMAV q = {llw['q_value']:.2g}; measured 8.0e-5"
    assert llw["log_odds_lo"] > 0, "the enrichment interval must exclude 1"

    dbm = (load_cluster_members()
           .filter((pl.col("species") == "HomoSapiens") & (pl.col("gene") == "TRB")))
    em = epitope_enrichment(annotate(m, dbm, scope="0,0,0,0"),
                            annotate(ctl, dbm, scope="0,0,0,0"), db=dbm)
    mrow = em.filter(pl.col("epitope") == "LLWNGPMAV").row(0, named=True)
    assert mrow["log_odds"] > llw["log_odds"], (
        "restricting VDJdb to its own motif clusters must sharpen the signal, not blunt it: "
        f"{mrow['log_odds']:.2f} vs {llw['log_odds']:.2f} bits; measured 6.53 vs 2.98")


# --------------------------------------------------------------------------- EBV / influenza


@cohort
def test_ebv_and_influenza_specificities_are_found_under_donor_hla(control):
    """Known EBV and influenza A epitopes surface in donors carrying the restricting allele.

    Measured 2026-08-14 over the 10 TBE-cohort donors' day-0 bulk libraries (full class I typing in
    the metadata): 328 families; VDJdb-annotated members cover EBV (YVLDHLIVV/A*02, GLCTLVAML/A*02,
    AVFDRKSDAK/A*11, RAKFKQLL/B*08, FLRGRAYGL/B*08) and influenza A (GILGFVFTL/A*02,
    LPRRSGAAGA/B*07), each seen in donors carrying the allele.

    WARNING, measured and recorded rather than assumed: at **day 0 there is nothing to find**, and
    the enrichment test correctly says so. Per donor, `hla_enrichment` of that donor's motif members
    against the control repertoire annotated identically gives a median log2 odds ratio of -0.42
    over VDJdb's motif clusters (+0.003 over whole repertoires at exact-CDR3 matching), 0 of 10
    donors significant. Exact CDR3 matches to VDJdb are dominated by public, high-Pgen sequences
    that occur in everyone -- GILGFVFTL hits appear in all 10 donors including the 8 who are not
    A*02 -- so a VDJdb hit is evidence the sequence is public, not that this donor is responding.
    This test therefore asserts the specificities are FOUND and pins the baseline null; the positive
    control for the same machinery is the yellow-fever day-15 test above, where LLWNGPMAV reaches
    q = 7.3e-11 against the same control.
    """
    if not TBEV.exists():
        pytest.skip(f"{TBEV} not available")
    import vdjmatch.db as db

    md = (pl.read_csv(TBEV / "metadata.tsv", separator="\t", infer_schema_length=10_000)
          .filter((pl.col("cell_subset") == "bulk") & (pl.col("day") == 0))
          .sort("reads", descending=True).unique(subset="donor", keep="first"))

    def first_field(x):
        return None if x in (None, "nan", "") else (
            str(x).split(":")[0] if "*" in str(x).split(":")[0] else None)

    samples, hla = {}, {}
    for r in md.iter_rows(named=True):
        p = TBEV / "samples" / r["file_name"]
        if not p.exists():
            continue
        samples[r["donor"]] = read(p, fmt="airr")
        hla[r["donor"]] = {h for c in ("HLA-A_1", "HLA-A_2", "HLA-B_1", "HLA-B_2",
                                       "HLA-C_1", "HLA-C_2") if (h := first_field(r[c]))}
    assert len(samples) >= 8, f"only {len(samples)} donors with a day-0 bulk library"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, _ = discover_cohort(samples, control=control, preset="strict", locus="TRB",
                               min_donors=1, min_size=3, extend_rounds=1)

    v = (db.load(asset="slim")
         .filter((pl.col("species") == "HomoSapiens") & (pl.col("gene") == "TRB"))
         .select("cdr3", "epitope", "antigen_species", "mhc_a").drop_nulls("cdr3").unique()
         .with_columns(pl.col("mhc_a").str.replace("^HLA-", "").str.split(":")
                       .list.first().alias("hla1")))
    j = m.join(v, left_on="junction_aa", right_on="cdr3")
    j = j.with_columns(pl.struct("hla1", "donor").map_elements(
        lambda r: r["hla1"] in hla.get(r["donor"], set()), return_dtype=pl.Boolean).alias("carrier"))
    matched = j.filter("carrier")

    for species, epitopes in (("EBV", {"GLCTLVAML", "YVLDHLIVV", "RAKFKQLL",
                                       "FLRGRAYGL", "AVFDRKSDAK"}),
                              ("InfluenzaA", {"GILGFVFTL"})):
        got = set(matched.filter(pl.col("antigen_species") == species)["epitope"].to_list())
        assert got & epitopes, f"no HLA-matched {species} epitope found; expected some of {epitopes}"

    # The null, pinned. If this ever starts passing, the annotation became discriminating and the
    # docstring above needs rewriting -- do not silently flip it.
    donors = sorted(hla)
    rng = np.random.default_rng(0)
    obs = matched.height / j.height
    null = np.array([
        np.mean([r["hla1"] in hla[p] for r, p in
                 zip(j.iter_rows(named=True),
                     [dict(zip(donors, rng.permutation(donors)))[x] for x in j["donor"].to_list()])])
        for _ in range(50)])
    assert obs <= null.mean() + 3 * null.std(), (
        f"HLA agreement ({obs:.2%}) now exceeds the permutation null ({null.mean():.2%}); the "
        "caveat in this docstring is stale and the annotation may have become discriminating")
