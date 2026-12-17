"""``vdjtools lineage`` exercised with REAL argv, not ``--help``.

typer short-circuits ``--help`` before argument parsing, so a help smoke test cannot catch a
wrong option name, a bad default or a command that cannot read its own input. Every test here
runs the command for real against a written file and reads what it wrote.
"""
from __future__ import annotations

import random

import polars as pl
import pytest
from typer.testing import CliRunner

from vdjtools.cli import app

runner = CliRunner()

GERMLINE = ("CAGGTGCAGCTGGTGCAGTCTGGGGCTGAGGTGAAGAAGCCTGGGGCCTCAGTGAAGGTCTCCTGCAAGGCTTCTGGA"
            "TACACCTTCACCGGCTACTATATGCACTGGGTGCGACAGGCCCCTGGACAAGGGCTTGAGTGGATGGGATGGATCAAC"
            "CCTAACAGTGGTGGCACAAACTATGCACAGAAGTTTCAGGGCAGGGTCACCATGACCAGGGACACGTCCATCAGCACA"
            "GCCTACATGGAGCTGAGCAGGCTGAGATCTGACGACACGGCCGTGTATTACTGTGCGAGAGA")[:312]


@pytest.fixture
def airr(tmp_path):
    rng = random.Random(20261217)
    rows = []
    for i in range(40):
        seq = list(GERMLINE)
        for _ in range(rng.randint(2, 12)):
            p = rng.randrange(len(seq))
            seq[p] = rng.choice([b for b in "ACGT" if b != seq[p]])
        junction = list("TGTGCGAGAGA" + "ACGT" * 4 + "TGGGGC")
        for _ in range(rng.randint(0, 2)):
            junction[rng.randrange(len(junction))] = rng.choice("ACGT")
        rows.append({"sequence_id": f"seq{i}", "sequence_alignment": "".join(seq),
                     "germline_alignment": GERMLINE, "junction_nt": "".join(junction),
                     "v_call": f"IGHV1-{2 + i % 3}*01", "j_call": "IGHJ4*02"})
    path = tmp_path / "airr.tsv"
    pl.DataFrame(rows).write_csv(path, separator="\t")
    return path


def run(*args):
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, f"exit {result.exit_code}: {result.output}\n{result.exception}"
    return result


def read(path):
    return pl.read_csv(path, separator="\t", infer_schema_length=0)


def test_profile_writes_a_per_sequence_summary(airr, tmp_path):
    out = tmp_path / "p.tsv"
    run("lineage", "profile", str(airr), "--max-position", "312", "-o", str(out))
    got = read(out)
    assert got.height == 40
    assert {"sequence_id", "n_callable", "n_mutations", "mu_freq"} <= set(got.columns)


def test_profile_without_summary_writes_one_row_per_mutation(airr, tmp_path):
    out = tmp_path / "m.tsv"
    run("lineage", "profile", str(airr), "--no-summary", "-o", str(out))
    got = read(out)
    assert {"position", "germline_base", "observed_base", "rs_class"} <= set(got.columns)
    assert got.height > 40


def test_motifs_reports_every_declared_motif(airr, tmp_path):
    from vdjtools.lineage import MOTIFS
    out = tmp_path / "mo.tsv"
    run("lineage", "motifs", str(airr), "-o", str(out))
    assert read(out)["motif"].to_list() == [m[0] for m in MOTIFS]


def test_targeting_writes_both_tables(airr, tmp_path):
    mu, sub = tmp_path / "mu.tsv", tmp_path / "sub.tsv"
    run("lineage", "targeting", str(airr), "--no-synonymous-only",
        "-o", str(mu), "--substitution-out", str(sub))
    assert read(mu).height == 1024          # every 5-mer, covered or not
    assert {"context_5mer", "to_base", "probability"} <= set(read(sub).columns)


def test_a_targeting_model_round_trips_through_the_cli_into_selection(airr, tmp_path):
    # The two commands have to agree on a file format or the pair is useless; this is the only
    # test that checks the handoff rather than each end separately.
    mu = tmp_path / "mu.tsv"
    run("lineage", "targeting", str(airr), "--no-synonymous-only", "-o", str(mu))
    out = tmp_path / "sel.tsv"
    run("lineage", "selection", str(airr), "--targeting", str(mu), "-o", str(out))
    got = read(out)
    assert "sigma" in got.columns
    assert got.height > 1


def test_selection_without_a_model_still_runs_and_warns(airr, tmp_path):
    out = tmp_path / "sel.tsv"
    result = run("lineage", "selection", str(airr), "-o", str(out))
    assert "flat" in result.output
    assert "sigma" in read(out).columns


def test_selection_over_the_whole_table_is_one_row(airr, tmp_path):
    out = tmp_path / "sel.tsv"
    run("lineage", "selection", str(airr), "--by", "", "-o", str(out))
    got = read(out)
    assert got.height == 1
    assert "region" not in got.columns


def test_families_is_compact_by_default_and_full_on_request(airr, tmp_path):
    compact, full = tmp_path / "c.tsv", tmp_path / "f.tsv"
    run("lineage", "families", str(airr), "-o", str(compact))
    run("lineage", "families", str(airr), "--full", "-o", str(full))
    c, f = read(compact), read(full)
    assert c.height == f.height == 40
    assert "sequence_alignment" not in c.columns
    assert "sequence_alignment" in f.columns
    assert {"clone_id", "clone_size", "junction_threshold"} <= set(c.columns)


def test_the_family_threshold_reaches_the_result(airr, tmp_path):
    # A knob that does nothing is the bug this repo keeps finding, so the flag is checked by
    # its effect rather than by being accepted.
    loose, tight = tmp_path / "l.tsv", tmp_path / "t.tsv"
    run("lineage", "families", str(airr), "--threshold", "0.4", "-o", str(loose))
    run("lineage", "families", str(airr), "--threshold", "0.0", "-o", str(tight))
    assert read(loose)["clone_id"].n_unique() < read(tight)["clone_id"].n_unique()


def test_distances_emits_a_distance_column_not_a_partition(airr, tmp_path):
    out = tmp_path / "d.tsv"
    run("lineage", "families", str(airr), "--distances", "-o", str(out))
    got = read(out)
    assert "distance_to_nearest" in got.columns
    assert "clone_id" not in got.columns


def test_bucket_by_reaches_the_bucketing(airr, tmp_path):
    a, b = tmp_path / "a.tsv", tmp_path / "b.tsv"
    run("lineage", "families", str(airr), "--bucket-by", "v_call,j_call", "-o", str(a))
    run("lineage", "families", str(airr), "--bucket-by", "j_call", "-o", str(b))
    # Dropping V from the bucket can only merge families, never split them.
    assert read(b)["clone_id"].n_unique() <= read(a)["clone_id"].n_unique()


def test_an_oversized_bucket_fails_loudly_through_the_cli(airr):
    result = runner.invoke(app, ["lineage", "families", str(airr), "--max-bucket", "2"])
    assert result.exit_code != 0
