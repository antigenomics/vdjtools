"""Conformance tests for the legacy-format converters (vdjtools.io.convert).

Oracles are worked examples extracted from the legacy Groovy parsers + their sample fixtures
(tests/python/fixtures/legacy/*.txt.gz, carried over from the legacy-1.x branch).
"""
from pathlib import Path

import polars as pl
import pytest

from vdjtools.io import convert
from vdjtools.io.schema import COLUMNS, LOCUS

FIX = Path(__file__).parent / "fixtures" / "legacy"

# format -> (reader, fixture, [expected clonotypes present in the output]).
# Each expected row is a verified worked example (input row -> canonical values).
CASES = {
    "mixcr": (convert.read_mixcr, "mixcr.txt.gz", [
        dict(v="TRBV13", j="TRBJ2-4", c="TRBC1", aa="CASSLGENIQYF",
             nt="TGTGCCAGCAGCTTAGGGGAAAACATTCAGTACTTC", count=16988),
    ]),
    "mixcr3": (convert.read_mixcr, "mixcr.3.txt.gz", None),
    "migec": (convert.read_migec, "migec.txt.gz", None),
    # MiTCR / tcR dotted dialect. `D.gene` here is the ambiguous "TRBD1, TRBD2" -> first call.
    "mitcr": (convert.read_mitcr, "mitcr.txt.gz", [
        dict(v="TRBV13", j="TRBJ2-4", d="TRBD1", aa="CASSLGENIQYF",
             nt="TGTGCCAGCAGCTTAGGGGAAAACATTCAGTACTTC", count=4354),
        dict(v="TRBV29-1", j="TRBJ2-1", d="TRBD1", aa="CSVEIWDSSYNEQFF",
             nt="TGCAGCGTTGAAATTTGGGATAGCTCCTACAATGAGCAGTTCTTC", count=2312),
        dict(v="TRBV7-6", j="TRBJ1-4", d="TRBD2", aa="CASSLAPGATNEKLFF", count=1435),
    ]),
    "rtcr": (convert.read_rtcr, "rtcr.txt.gz", [
        dict(v="TRBV19", j="TRBJ2-7", aa="CARMGQLSYEQYF",
             nt="TGTGCCAGGATGGGACAACTTTCCTACGAGCAGTACTTC", count=11),
        dict(v="TRBV7-9", j="TRBJ2-5", aa="CATLAQDQETQYF",
             nt="TGTGCCACGTTAGCTCAGGATCAAGAGACCCAGTACTTC", count=7),
    ]),
    "imgt": (convert.read_imgt, "imgthighvquest.txt.gz", [
        dict(v="IGHV2-26", d="IGHD1-20", j="IGHJ1", aa="CA**L_TFQHW",
             nt="TGTGCATAATAACTGGAACCTTCCAGCACTGG"),
    ]),
    "immunoseqv2": (convert.read_immunoseq, "immunoseqv2.txt.gz", [
        dict(v="TRBV29-1", j="TRBJ2-6", aa="CSVEDSGANVLTF",
             nt="TGCAGCGTCGAAGACTCTGGGGCCAACGTCCTGACTTTC"),
    ]),
    "immunoseq": (convert.read_immunoseq, "immunoseq.txt.gz", [
        dict(v="TRBV29-1", j="TRBJ2-6", aa="CSVEDSGANVLTF"),  # same underlying data as v2
    ]),
    # NB: two Vidjil clones share this junction, so the collapsed count (201582) exceeds the
    # per-clone reads (189991) — presence + nt is the oracle here, not the pre-collapse count.
    "vidjil": (convert.read_vidjil, "vidjil.txt.gz", [
        dict(v="IGHV3-9", j="IGHJ6", aa="CAPGGMDVW", nt="TGTGCACCCGGAGGTATGGACGTCTGG"),
    ]),
    # TRUST4 report: CDR3 = junction (anchors included); C is the constant/isotype hit.
    "trust4": (convert.read_trust4, "trust4.txt.gz", [
        dict(v="TRBV13", j="TRBJ2-4", c="TRBC2", aa="CASSLGENIQYF",
             nt="TGTGCCAGCAGCTTAGGGGAAAACATTCAGTACTTC", count=152),
        dict(v="TRBV19", j="TRBJ2-7", c="TRBC1", aa="CARMGQLSYEQYF", count=88),
    ]),
}


_SNIFF = {
    "mixcr.txt.gz": "mixcr", "mixcr.3.txt.gz": "mixcr", "migec.txt.gz": "migec",
    "mitcr.txt.gz": "mitcr",
    "rtcr.txt.gz": "rtcr", "imgthighvquest.txt.gz": "imgt", "vidjil.txt.gz": "vidjil",
    "immunoseq.txt.gz": "immunoseq", "immunoseqv2.txt.gz": "immunoseq",
    "trust4.txt.gz": "trust4",
}


@pytest.mark.parametrize("fixture,fmt", list(_SNIFF.items()))
def test_sniff_and_autoread(fixture, fmt):
    """io.read(fmt='auto') detects each legacy format and returns the canonical frame."""
    from vdjtools import io as vio
    assert vio.sniff_format(FIX / fixture) == fmt
    df = vio.read(FIX / fixture)  # auto-detect + dispatch
    assert df.columns == [*COLUMNS, LOCUS]
    assert df.height > 0


@pytest.mark.parametrize("name", list(CASES))
def test_converter_conformance(name):
    reader, fixture, oracles = CASES[name]
    df = reader(FIX / fixture)

    # structural: canonical schema, non-empty, no null keys, clean nt.
    assert df.columns == [*COLUMNS, LOCUS], df.columns
    assert df.height > 0
    assert df[["v_call", "j_call", "junction_aa", "junction_nt"]].null_count().sum_horizontal()[0] == 0
    assert df["junction_nt"].str.contains(r"^[ACGT]+$").all()
    assert (df["duplicate_count"] > 0).all()
    assert abs(df["frequency"].sum() - 1.0) < 1e-9

    for want in oracles or []:
        hit = df.filter(pl.col("junction_aa") == want["aa"])
        assert hit.height >= 1, f"{name}: {want['aa']} not found; sample={df.head(3).to_dicts()}"
        row = hit.row(0, named=True)
        assert row["v_call"] == want["v"], f"{name} v_call: {row['v_call']} != {want['v']}"
        assert row["j_call"] == want["j"], f"{name} j_call: {row['j_call']} != {want['j']}"
        if "d" in want:
            assert row["d_call"] == want["d"], f"{name} d_call: {row['d_call']} != {want['d']}"
        if "c" in want:
            assert row["c_call"] == want["c"], f"{name} c_call: {row['c_call']} != {want['c']}"
        if "nt" in want:
            assert row["junction_nt"] == want["nt"], f"{name} junction_nt mismatch"
        if "count" in want:
            assert row["duplicate_count"] == want["count"], \
                f"{name} count: {row['duplicate_count']} != {want['count']}"


def test_reader_rejects_wrong_columns(tmp_path):
    """Each TSV reader fails loudly on a table whose columns don't match its format."""
    p = tmp_path / "wrong.tsv"
    p.write_text("colA\tcolB\n1\t2\n")
    for reader in (convert.read_mixcr, convert.read_migec, convert.read_mitcr,
                   convert.read_rtcr, convert.read_imgt, convert.read_immunoseq):
        with pytest.raises(ValueError, match="not a|not an"):
            reader(p)


def test_mitcr_not_confused_with_migec(tmp_path):
    """MiGEC and MiTCR both carry a CDR3-nt column; the dialects differ only by dots vs spaces,
    so each sniff must reject the other's header rather than mis-dispatch."""
    from vdjtools import io as vio
    migec_hdr = ("Count\tCDR3 nucleotide sequence\tCDR3 amino acid sequence\t"
                 "V segments\tJ segments\tD segments\n1\tTGT\tC\tTRBV9\tTRBJ2-3\tTRBD1\n")
    p = tmp_path / "m.tsv"
    p.write_text(migec_hdr)
    assert vio.sniff_format(p) == "migec"
    with pytest.raises(ValueError, match="not a MiTCR"):
        convert.read_mitcr(p)


def test_read_vidjil_skips_segless_clones(tmp_path):
    """A Vidjil clone with no ``seg`` (or no ``seg.junction``) is skipped."""
    import json
    p = tmp_path / "x.vidjil"
    p.write_text(json.dumps({"clones": [{"sequence": "ACGT"}, {"seg": {}}]}))
    assert convert.read_vidjil(p).height == 0


def test_convert_helper_edges():
    """Translation / normalisation / count helpers on their edge inputs."""
    # `_finalize` takes the frame the reader built with expressions, not a list of row dicts.
    assert convert._finalize(pl.DataFrame()).columns == [*COLUMNS, LOCUS]
    assert convert._finalize(pl.DataFrame()).height == 0
    assert convert.translate("") == ""
    assert convert.to_unified_cdr3aa(None) is None
    assert convert._to_int("9007199254740993.0") == 9007199254740993
    assert convert._to_int("null", "x") == 0          # nothing numeric → 0
    assert convert._to_int("0", "50") == 50           # skip non-positive → fallback


def test_mixcr_reads_c_gene_and_bcr_isotype():
    """MiXcr C-hit column → ``c_call``: TCR constant (v1/2) and BCR isotype (v3/4)."""
    tcr = convert.read_mixcr(FIX / "mixcr.txt.gz")
    assert tcr["c_call"].drop_nulls().is_in(["TRBC1", "TRBC2"]).all()
    bcr = convert.read_mixcr(FIX / "mixcr.3.txt.gz")            # allCHitsWithScore = isotype
    assert bcr.filter(pl.col("junction_aa") == "CARKKLEGRFDYW")["c_call"][0] == "IGHG4"
    assert bcr["c_call"].drop_nulls().str.starts_with("IGH").all()


def test_trust4_skips_partial_and_missing_segment_clones():
    """TRUST4 ``partial`` / non-ACGT CDR3s and gene-less (``*``) clones are dropped."""
    df = convert.read_trust4(FIX / "trust4.txt.gz")
    assert df.height == 2                                        # 2 of 4 rows survive
    assert set(df["c_call"]) == {"TRBC1", "TRBC2"}
    assert df["junction_nt"].str.contains(r"^[ACGT]+$").all()


def test_read_arda_maps_airr_and_nulls_empty_calls(tmp_path):
    """arda's AIRR output reads via read_arda; its literal ``\"\"`` empty gene call → null."""
    p = tmp_path / "x.airr.tsv"
    p.write_text(
        "sequence_id\tlocus\tv_call\td_call\td2_call\tj_call\tc_call\tjunction\tjunction_aa\tduplicate_count\n"
        'r1\tIGK\tIGKV1-33*01\t""\t\tIGKJ2*02\tIGKC\tTGTCAACAGTATGACAATCTCCCGTACACTTTT\tCQQYDNLPYTF\t40\n'
    )
    from vdjtools import io as vio
    assert vio.sniff_format(p) == "arda"                        # d2_call routes to read_arda
    df = vio.read(p)                                            # auto-detect + dispatch
    assert df.columns == [*COLUMNS, LOCUS]
    r = df.row(0, named=True)
    assert r["d_call"] is None                                  # arda's ``""`` empty-D nulled
    assert (r["c_call"], r["junction_aa"], r["duplicate_count"], r["locus"]) == \
        ("IGKC", "CQQYDNLPYTF", 40, "IGK")


def test_immunoseq_count_falls_back_when_templates_zero(tmp_path):
    """immunoSEQ v1 count uses ``reads`` when ``templates`` is 'null' OR '0' (regression)."""
    hdr = ("rearrangement\tamino_acid\tframe_type\tv_index\tcdr3_length\t"
           "v_gene\tj_gene\ttemplates\treads\n")
    nt = "TGTGCCAGCAGCTTAGGGGAAAACATTCAGTACTTC"
    for templ in ("null", "0"):
        p = tmp_path / f"is_{templ}.tsv"
        p.write_text(hdr + f"{nt}\tCASSLGENIQYF\tIn\t0\t15\tTCRBV13-01\tTCRBJ02-04\t{templ}\t50\n")
        df = convert.read_immunoseq(p)
        assert df.height == 1, f"templates={templ!r} dropped the clonotype"
        assert df["duplicate_count"][0] == 50


def test_read_vidjil_raises_on_out_of_range_sample(tmp_path):
    """An out-of-range sample_id must raise, not silently return sample 0's counts."""
    import json
    import pytest
    from vdjtools.io.convert import read_vidjil
    doc = {"clones": [{"seg": {"5": "TRBV19*01", "3": "TRBJ2-7*01",
                               "junction": {"aa": "CASSF", "start": 1, "stop": 15}},
                       "sequence": "TGTGCCAGCAGCTTT", "reads": [100, 7]}]}
    p = tmp_path / "s.vidjil"; p.write_text(json.dumps(doc))
    assert read_vidjil(p, sample_id=1)["duplicate_count"][0] == 7      # in range
    with pytest.raises(IndexError, match="out of range"):
        read_vidjil(p, sample_id=2)


# MiXcr's current field API exposes `-readCount` (there is no `-cloneCount` field any
# more) while the default preset still labels the column `cloneCount`, and a UMI export
# may carry only `uniqueTagCountMolecule`. All three must parse to the same abundance.
_MIXCR_HEAD = ("cloneId\t{count}\tallVHitsWithScore\tallDHitsWithScore\tallJHitsWithScore\t"
               "allCHitsWithScore\tnSeqCDR3\taaSeqCDR3\n"
               "0\t42\tTRBV13*00(1000)\tTRBD1*00(50)\tTRBJ2-4*00(900)\tTRBC1*00(10)\t"
               "TGTGCCAGCAGCTTAGGGGAAAACATTCAGTACTTC\tCASSLGENIQYF\n")


@pytest.mark.parametrize("count_col", ["cloneCount", "readCount", "uniqueTagCountMolecule"])
def test_read_mixcr_accepts_every_count_spelling(tmp_path, count_col):
    """v3/4 count columns all resolve; a v4 `-readCount` export used to raise outright."""
    p = tmp_path / f"{count_col}.txt"
    p.write_text(_MIXCR_HEAD.format(count=count_col))
    df = convert.read_mixcr(p)
    assert df.height == 1
    r = df.row(0, named=True)
    assert r["duplicate_count"] == 42
    assert (r["v_call"], r["d_call"], r["j_call"], r["c_call"]) == \
           ("TRBV13", "TRBD1", "TRBJ2-4", "TRBC1")
    assert r["junction_aa"] == "CASSLGENIQYF"
    assert r["locus"] == "TRB"


def test_read_mixcr_prefers_read_count_over_molecule_count(tmp_path):
    """With both present the read-based count wins — the pre-existing behaviour."""
    p = tmp_path / "both.txt"
    p.write_text("cloneId\tuniqueTagCountMolecule\tcloneCount\tallVHitsWithScore\t"
                 "allJHitsWithScore\tnSeqCDR3\taaSeqCDR3\n"
                 "0\t7\t42\tTRBV13*00(1000)\tTRBJ2-4*00(900)\t"
                 "TGTGCCAGCAGCTTAGGGGAAAACATTCAGTACTTC\tCASSLGENIQYF\n")
    assert convert.read_mixcr(p)["duplicate_count"][0] == 42


# Adaptive token -> IMGT gene. The legacy zero-strip re-emits every trailing `-01` as a subgroup,
# which is a gene name that does not exist for 100 of the 161 tokens of IMMREP25 + pairSEQ.
# Oracles: the CDR-validated resources/adaptive_imgt_map.tsv (appendix/adaptive_imgt_map.md).
@pytest.mark.parametrize("token,gene", [
    ("TCRBV29-01", "TRBV29-1"),        # trailing group genuinely IS a subgroup — must not regress
    ("TCRAV01-01", "TRAV1-1"),         # ditto
    ("TCRAJ39-01", "TRAJ39"),          # allele read as subgroup; no human TRAJ has a subgroup
    ("TCRAV22-01", "TRAV22"),          # ditto, V
    ("TCRBV09-01", "TRBV9"),           # ditto, the most frequent offender
    ("TCRBD01-01", "TRBD1"),           # ditto, D genes (read_immunoseq maps D_CALL too)
    ("TCRBV03-01/03-02", "TRBV3-1"),   # slash tie was passed through verbatim
    ("TCRBV12-X", "TRBV12-3"),         # family-only call was passed through verbatim
    ("TCRAV38-02", "TRAV38-2/DV8"),    # co-locus name was not reconstructed
    ("TCRBJ02-06*01", "TRBJ2-6"),      # allele suffix on the token
    ("TCRBV99-99", "TRBV99-99"),       # off-table -> legacy rewrite, behaviour unchanged
    ("unresolved", None),
    (None, None),
])
def test_adaptive_to_imgt(token, gene):
    assert convert._adaptive_to_imgt(token) == gene


def test_read_immunoseq_uses_the_validated_gene_map(tmp_path):
    """End-to-end: V, D and J calls all go through the table (`TRBV9`, not `TRBV9-1`)."""
    p = tmp_path / "is.tsv"
    p.write_text("rearrangement\tamino_acid\tframe_type\tv_index\tcdr3_length\t"
                 "v_gene\td_gene\tj_gene\ttemplates\treads\n"
                 "TGTGCCAGCAGCTTAGGGGAAAACATTCAGTACTTC\tCASSLGENIQYF\tIn\t0\t15\t"
                 "TCRBV09-01\tTCRBD01-01\tTCRBJ02-04\t50\t50\n")
    r = convert.read_immunoseq(p).row(0, named=True)
    assert (r["v_call"], r["d_call"], r["j_call"]) == ("TRBV9", "TRBD1", "TRBJ2-4")


def test_tcr_best_gene_column_aliases(tmp_path):
    from vdjtools import io
    p = tmp_path / "tcr.tsv"
    p.write_text("Rank\tRead.count\tRead.proportion\tCDR3.nucleotide.sequence\tCDR3.amino.acid.sequence\tbestVGene\tbestJGene\n"
                 "1\t7\t1.0\tTGTGCCAGCAGCTTT\tCASSF\tTRBV2*01\tTRBJ1-1*01\n")
    for frame in (convert.read_mitcr(p), io.read(p)):
        assert frame.height == 1
        assert frame["junction_aa"].item() == "CASSF"
        assert frame["v_call"].item() == "TRBV2"
        assert frame["j_call"].item() == "TRBJ1-1"
        assert frame["duplicate_count"].item() == 7


def test_mitcr_preserve_source_rows_when_not_collapsing(tmp_path):
    p = tmp_path / "raw.tsv"
    p.write_text("Read.count\tCDR3.nucleotide.sequence\tCDR3.amino.acid.sequence\tbestVGene\tbestJGene\n"
                 "7\tTGTGCCAGCAGCTTT\tCASSF\tTRBV2\tTRBJ1-1\n"
                 "8\tTGTGCCAGCAGCTTT\tCASSF\tTRBV2\tTRBJ1-1\n"
                 "9\tTGTGCCAGCAGCTTT\tCASSF\tTRBV2,TRBV3\t\n")
    frame = convert.read_mitcr(p, collapse=False)
    assert frame.height == 3 and frame["duplicate_count"].to_list() == [7,8,9]
    assert frame["j_call"].null_count() == 1
    assert frame["v_call"].to_list() == ["TRBV2", "TRBV2", "TRBV2,TRBV3"]
    assert convert.read_mitcr(p)["duplicate_count"].to_list() == [15]


def test_mitcr_source_counts_do_not_round_through_float(tmp_path):
    p=tmp_path/'exact.tsv'
    header='Read.count\tCDR3.nucleotide.sequence\tCDR3.amino.acid.sequence\tbestVGene\tbestJGene\n'
    for value in ('9007199254740993','9007199254740993.0'):
        p.write_text(header+value+'\tTGTGCCAGCAGCTTT\tCASSF\tTRBV2\tTRBJ1-1\n')
        assert convert.read_mitcr(p,collapse=False)['duplicate_count'].item()==9007199254740993
    for value in ('-1','1.5','9223372036854775808',''):
        p.write_text(header+value+'\tTGTGCCAGCAGCTTT\tCASSF\tTRBV2\tTRBJ1-1\n')
        with pytest.raises(ValueError,match='integer counts'):
            convert.read_mitcr(p,collapse=False)


def test_mitcr_expressions_preserve_streamed_header_aliases():
    raw = pl.DataFrame({
        "#CDR3.amino.acid.sequence": ["CASSF"],
        "bestVGene": ["trbv1*01"],
        "bestJGene": ["trbj1*01"],
    })
    mapped = raw.select(convert.mitcr_junction_expressions(raw.columns))
    assert mapped.row(0, named=True) == {
        "junction_aa": "CASSF", "v_call": "TRBV1*01", "j_call": "TRBJ1*01",
    }
