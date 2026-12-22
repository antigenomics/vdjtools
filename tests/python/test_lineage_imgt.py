"""arda's ungapped V alignments rewritten in IMGT register."""
import polars as pl
import pytest

pytest.importorskip("arda")

from vdjtools.lineage import IMGT_V_LENGTH, imgt_positions, to_imgt

#: IGHV3-23*01 as IMGT publishes it, up to Cys104.
IGHV3_23 = (
    "GAGGTGCAGCTGTTGGAGTCTGGGGGA...GGCTTGGTACAGCCTGGGGGGTCCCTGAGACTCTCCTGTGCAGCCTCTGGATTC"
    "ACCTTT............AGCAGCTATGCCATGAGCTGGGTCCGCCAGGCTCCAGGGAAGGGGCTGGAGTGGGTCTCAGCTATT"
    "AGTGGTAGT......GGTGGTAGCACATACTACGCAGACTCCGTGAAG...GGCCGGTTCACCATCTCCAGAGACAATTCCAAG"
    "AACACGCTGTATCTGCAAATGAACAGCCTGAGAGCCGAGGACACGGCCGTATATTACTGT"
)
V = IGHV3_23.replace(".", "")


def _row(sequence, germline, start=1, call="IGHV3-23*01"):
    return to_imgt(pl.DataFrame({
        "v_call": [call], "v_germline_start": [start],
        "sequence_alignment": [sequence], "germline_alignment": [germline],
    })).row(0, named=True)


def test_the_numbering_reproduces_the_published_one():
    assert len(IGHV3_23) == IMGT_V_LENGTH
    row = _row(V + "GCGAAA", V + "GCGNNN")
    assert row["germline_alignment"] == IGHV3_23 + "GCGNNN"
    assert row["sequence_alignment"] == IGHV3_23 + "GCGAAA"
    assert (row["n_v_inserted"], row["n_v_deleted"]) == (0, 0)


def test_a_read_starting_inside_the_v_lands_on_the_same_columns():
    whole, part = _row(V, V), _row(V[100:], V[100:], start=101)
    assert part["sequence_alignment"].lstrip(".") == whole["sequence_alignment"][-len(
        part["sequence_alignment"].lstrip(".")):]


def test_indels_do_not_move_anything_downstream_and_are_counted():
    inserted = _row(V[:200] + "AAA" + V[200:], V[:200] + "---" + V[200:])
    assert inserted["sequence_alignment"] == IGHV3_23
    assert (inserted["n_v_inserted"], inserted["n_v_deleted"]) == (3, 0)
    deleted = _row(V[:200] + "---" + V[203:], V)
    assert deleted["sequence_alignment"].count("-") == 3
    assert deleted["sequence_alignment"][250:] == IGHV3_23[250:]
    assert (deleted["n_v_inserted"], deleted["n_v_deleted"]) == (0, 3)


def test_an_unnumbered_allele_is_null_and_a_ragged_alignment_is_refused():
    assert _row(V, V, call="IGHV99-1*01")["sequence_alignment"] is None
    with pytest.raises(ValueError, match="unequal length"):
        _row(V, V[:-1])


def test_every_numbered_allele_stays_inside_the_v_region_in_order():
    table = imgt_positions()
    assert len(table) > 700
    for allele, positions in table.items():
        assert (positions[1:] > positions[:-1]).all(), allele
        assert positions[0] >= 1 and positions[-1] == IMGT_V_LENGTH, allele
