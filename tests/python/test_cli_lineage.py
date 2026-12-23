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


@pytest.fixture
def clonal(tmp_path):
    """A frame with two real families and a per-sequence compartment label."""
    germ = GERMLINE
    rows, cid = [], 0
    for family, base_pos in enumerate((0, 40)):
        for k in range(4):
            seq = list(germ)
            for p in range(base_pos, base_pos + 1 + k):
                seq[p] = "T" if germ[p] != "T" else "A"
            rows.append({"sequence_id": f"f{family}s{k}", "clone_id": f"C{family}",
                         "sequence_alignment": "".join(seq), "germline_alignment": germ,
                         "tissue": "blood" if k < 2 else "tumour",
                         "timepoint": ("d0", "d0", "d14", "d28")[k]})
            cid += 1
    path = tmp_path / "clonal.tsv"
    pl.DataFrame(rows).write_csv(path, separator="\t")
    return path


def test_trees_writes_an_edge_table(clonal, tmp_path):
    out = tmp_path / "e.tsv"
    run("lineage", "trees", str(clonal), "-o", str(out))
    got = read(out)
    assert set(got["clone_id"].to_list()) == {"C0", "C1"}
    assert {"parent", "child", "distance", "reconstructed"} <= set(got.columns)


def test_trees_writes_newick_and_dot(clonal, tmp_path):
    nwk, dot = tmp_path / "t.nwk", tmp_path / "t.dot"
    run("lineage", "trees", str(clonal), "-o", str(tmp_path / "e.tsv"),
        "--newick", str(nwk), "--dot", str(dot))
    lines = nwk.read_text().strip().split("\n")
    assert len(lines) == 2
    for line in lines:
        clone, tree = line.split("\t")
        assert clone in ("C0", "C1")
        assert tree.endswith("germline;")
        assert tree.count("(") == tree.count(")")
    assert dot.read_text().startswith("digraph")


def test_the_nj_method_reaches_the_result(clonal, tmp_path):
    mst, nj = tmp_path / "m.tsv", tmp_path / "n.tsv"
    run("lineage", "trees", str(clonal), "--method", "mst", "-o", str(mst))
    run("lineage", "trees", str(clonal), "--method", "nj", "-o", str(nj))
    # nj adds unobserved internal nodes, so it must have more edges and something reconstructed.
    assert read(nj).height > read(mst).height
    assert "true" in [v.lower() for v in read(nj)["reconstructed"].to_list()]


def test_switches_counts_per_family(clonal, tmp_path):
    out = tmp_path / "s.tsv"
    run("lineage", "switches", str(clonal), "--label", "tissue", "-o", str(out))
    got = read(out)
    assert set(got["clone_id"].to_list()) == {"C0", "C1"}
    assert all(int(v) >= 1 for v in got["n_switches"].to_list())
    assert all(int(v) == 2 for v in got["n_states"].to_list())


def test_switches_names_a_missing_label_column(clonal):
    result = runner.invoke(app, ["lineage", "switches", str(clonal), "--label", "nosuch"])
    assert result.exit_code != 0


def test_min_size_reaches_the_tree_builder(clonal, tmp_path):
    out = tmp_path / "e.tsv"
    run("lineage", "trees", str(clonal), "--min-size", "99", "-o", str(out))
    assert read(out).height == 0


def test_genotype_finds_a_shared_position(tmp_path):
    germ = GERMLINE
    rows = []
    for i in range(20):
        s = list(germ)
        s[9] = "T" if germ[9] != "T" else "A"          # shared: a germline difference
        s[30 + i] = "T" if germ[30 + i] != "T" else "A"  # private
        rows.append({"sequence_id": f"s{i}", "sequence_alignment": "".join(s),
                     "germline_alignment": germ, "v_call": "IGHV1-2*01",
                     "clone_id": f"c{i}", "subject_id": "d1"})
    path = tmp_path / "g.tsv"
    pl.DataFrame(rows).write_csv(path, separator="\t")
    out = tmp_path / "cand.tsv"
    run("lineage", "genotype", str(path), "--clone", "clone_id", "-o", str(out))
    got = read(out)
    assert got.height == 1
    assert int(got["position"][0]) == 10
    assert got["counted"][0] == "clones"


def test_genotype_subject_and_thresholds_reach_the_call(tmp_path):
    germ = GERMLINE
    rows = [{"sequence_id": f"s{i}", "sequence_alignment": germ[:9] + "T" + germ[10:],
             "germline_alignment": germ, "v_call": "IGHV1-2*01", "clone_id": f"c{i}",
             "subject_id": "d1"} for i in range(6)]
    path = tmp_path / "g2.tsv"
    pl.DataFrame(rows).write_csv(path, separator="\t")
    low, high = tmp_path / "lo.tsv", tmp_path / "hi.tsv"
    run("lineage", "genotype", str(path), "--clone", "clone_id", "--subject", "subject_id",
        "--min-observations", "6", "-o", str(low))
    run("lineage", "genotype", str(path), "--clone", "clone_id", "--min-observations", "50",
        "-o", str(high))
    assert read(low).height == 1
    assert read(high).height == 0


def test_families_takes_an_auto_threshold(tmp_path):
    germ = GERMLINE
    rows = [{"sequence_id": f"s{i}",
             "sequence_alignment": germ[:20] + "T" * 10 + germ[30:],
             "germline_alignment": germ, "junction_nt": "TGTGCGAGAGGGTTT",
             "v_call": "IGHV1-2*01", "j_call": "IGHJ4*02"} for i in range(8)]
    path = tmp_path / "auto.tsv"
    pl.DataFrame(rows).write_csv(path, separator="\t")
    out = tmp_path / "fam.tsv"
    run("lineage", "families", str(path), "--threshold", "auto", "-o", str(out))
    assert "clone_id" in read(out).columns


def test_a_fixed_threshold_still_works_as_a_number(tmp_path):
    germ = GERMLINE
    rows = [{"sequence_id": f"s{i}", "sequence_alignment": germ, "germline_alignment": germ,
             "junction_nt": "TGTGCGAGAGGGTTT", "v_call": "IGHV1-2*01", "j_call": "IGHJ4*02"}
            for i in range(4)]
    path = tmp_path / "fixed.tsv"
    pl.DataFrame(rows).write_csv(path, separator="\t")
    out = tmp_path / "fam2.tsv"
    run("lineage", "families", str(path), "--threshold", "0.12", "-o", str(out))
    assert read(out).height == 4


def test_compartment_reports_occupancy_per_family(clonal, tmp_path):
    out = tmp_path / "c.tsv"
    run("lineage", "compartment", str(clonal), "--label", "tissue", "-o", str(out))
    got = read(out)
    assert set(got["clone_id"].to_list()) == {"C0", "C1"}
    assert set(got["compartment"].to_list()) == {"blood", "tumour"}
    assert all(v == "observed" for v in got["status"].to_list())
    assert all(int(v) == 2 for v in got["n_observations"].to_list())


def test_declaring_the_compartments_turns_an_absence_into_not_detected(clonal, tmp_path):
    out = tmp_path / "c.tsv"
    run("lineage", "compartment", str(clonal), "--label", "tissue",
        "--compartments", "blood,tumour,lymph", "-o", str(out))
    got = read(out).filter(pl.col("compartment") == "lymph")
    assert got.height == 2
    assert set(got["status"].to_list()) == {"not_detected"}


def test_persistence_needs_the_order_and_uses_it(clonal, tmp_path):
    out = tmp_path / "p.tsv"
    run("lineage", "persistence", str(clonal), "--label", "timepoint",
        "--order", "d0,d14,d28", "-o", str(out))
    got = read(out)
    assert set(got["clone_id"].to_list()) == {"C0", "C1"}
    assert all(v == "ok" for v in got["status"].to_list())
    assert all(int(v) == 3 for v in got["n_timepoints_occupied"].to_list())
    assert all(v.lower() == "true" for v in got["contiguous"].to_list())


def test_persistence_refuses_an_order_that_omits_a_timepoint(clonal):
    result = runner.invoke(app, ["lineage", "persistence", str(clonal), "--label", "timepoint",
                                 "--order", "d0,d14"])
    assert result.exit_code != 0


def test_persistence_without_an_order_is_not_callable(clonal):
    result = runner.invoke(app, ["lineage", "persistence", str(clonal), "--label", "timepoint"])
    assert result.exit_code != 0


def test_spectrum_writes_a_site_table(clonal, tmp_path):
    out = tmp_path / "s.tsv"
    run("lineage", "spectrum", str(clonal), "-o", str(out))
    got = read(out)
    assert {"clone_id", "position", "ancestral_base", "derived_base", "n_sequences",
            "n_callable", "frequency", "root"} <= set(got.columns)
    assert set(got["root"].to_list()) == {"germline"}
    assert all(float(f) <= 1.0 for f in got["frequency"].to_list())


def test_spectrum_bins_and_writes_branch_events(clonal, tmp_path):
    out, ev = tmp_path / "b.tsv", tmp_path / "e.tsv"
    run("lineage", "spectrum", str(clonal), "--bins", "5", "--per-clone",
        "--events", str(ev), "-o", str(out))
    got = read(out)
    assert got.height == 2 * 5                      # two families, five bins each
    assert {"clone_id", "bin_index", "lower", "upper", "n_sites"} <= set(got.columns)
    assert {"n_events", "n_ambiguous_edges"} <= set(read(ev).columns)


def test_spectrum_writes_the_selection_table_beside_the_sites(clonal, tmp_path):
    out, pi = tmp_path / "s.tsv", tmp_path / "pi.tsv"
    run("lineage", "spectrum", str(clonal), "--selection", str(pi), "--selection-bins", "5",
        "--pseudocount", "0.5", "-o", str(out))
    got = read(pi)
    assert got.height == 5
    assert {"bin_index", "lower", "upper", "n_replacement", "n_silent", "pi_n", "pi_s",
            "pi_n_pi_s", "pseudocount", "opportunity_convention"} <= set(got.columns)
    assert {float(x) for x in got["pseudocount"]} == {0.5}
    # The pseudocount is in both counts, so no bin can be a refusal here.
    assert all(x not in (None, "") for x in got["pi_n_pi_s"].to_list())


def test_spectrum_takes_the_mrca_root(clonal, tmp_path):
    out = tmp_path / "m.tsv"
    run("lineage", "spectrum", str(clonal), "--root", "mrca", "-o", str(out))
    assert set(read(out)["root"].to_list()) == {"mrca"}


def test_per_clone_without_bins_is_refused(clonal):
    result = runner.invoke(app, ["lineage", "spectrum", str(clonal), "--per-clone"])
    assert result.exit_code != 0


def test_export_writes_the_whole_auditable_set(clonal, tmp_path):
    out = tmp_path / "export"
    run("lineage", "export", str(clonal), "-o", str(out), "--annotate", "tissue,timepoint")
    for name in ("nodes.tsv", "edges.tsv", "membership.tsv", "annotations.tsv", "legend.tsv"):
        assert (out / name).stat().st_size > 0
    assert (out / "tree.dot").read_text().startswith("digraph")
    # Every input sequence is in the membership map exactly once.
    m = read(out / "membership.tsv").filter(pl.col("sequence_id").is_not_null())
    assert sorted(m["sequence_id"].to_list()) == sorted(read(clonal)["sequence_id"].to_list())


def test_export_renders_a_vector_file_when_graphviz_is_there(clonal, tmp_path):
    import shutil
    if shutil.which("dot") is None:
        pytest.skip("Graphviz is not installed")
    out, svg = tmp_path / "export", tmp_path / "tree.svg"
    run("lineage", "export", str(clonal), "-o", str(out), "--image", str(svg))
    assert svg.stat().st_size > 0


def test_export_declares_a_collapse_rather_than_doing_it_quietly(clonal, tmp_path):
    out = tmp_path / "export"
    run("lineage", "export", str(clonal), "-o", str(out), "--collapse", "2")
    if (out / "collapsed.tsv").exists():
        prov = read(out / "collapsed.tsv")
        assert {"node_id", "collapsed_node", "n_nodes", "n_observations"} <= set(prov.columns)
    # Whatever was folded for the picture, the full tree is still in the tables.
    assert read(out / "nodes.tsv").height == 2 * 5        # two families, germline + four nodes


def test_export_names_an_unknown_clone(clonal, tmp_path):
    result = runner.invoke(app, ["lineage", "export", str(clonal), "-o",
                                 str(tmp_path / "e"), "--clone", "nosuch"])
    assert result.exit_code != 0


def test_selection_on_branches_counts_each_event_once(clonal, tmp_path):
    per_seq, per_branch = tmp_path / "s.tsv", tmp_path / "b.tsv"
    run("lineage", "selection", str(clonal), "-o", str(per_seq))
    run("lineage", "selection", str(clonal), "-o", str(per_branch), "--on", "branch")
    seq, branch = read(per_seq), read(per_branch)
    totals = [t.select(pl.col("observed_r").cast(pl.Int64).sum()
                       + pl.col("observed_s").cast(pl.Int64).sum()).item()
               for t in (seq, branch)]
    assert totals[1] <= totals[0]        # an inherited mutation stops being counted twice
    assert set(seq.columns) == set(branch.columns)


def test_profile_on_branches_needs_clonal_families(tmp_path):
    path = tmp_path / "noclone.tsv"
    read_frame = pl.DataFrame({
        "sequence_id": ["a", "b"],
        "sequence_alignment": ["ACGTTGCAAC", "ACGTTGCAAG"],
        "germline_alignment": ["ACGTTGCAAC", "ACGTTGCAAC"]})
    read_frame.write_csv(path, separator="\t")
    result = runner.invoke(app, ["lineage", "profile", str(path), "--on", "branch"])
    assert result.exit_code != 0
    assert "lineage families" in result.output


def test_an_unknown_counting_unit_is_refused(clonal, tmp_path):
    result = runner.invoke(app, ["lineage", "selection", str(clonal), "--on", "codon"])
    assert result.exit_code != 0


@pytest.fixture
def clonal_full(tmp_path):
    """Two families whose alignments reach past the junction, as the candidate emitter needs."""
    # GERMLINE is 296 nt; the emitter needs the junction to open at IMGT position 310,
    # so pad the V region to exactly 309 in frame.
    v = (GERMLINE + "GCTACCGGTTTAAGCCAGGTGAAGCTGGAA" * 2)[:309]
    junction = "TGTGCGAGAGAACGTTCGTCCTATAGCTGGTTCGACCCCTGG"
    fr4 = "GGCCAAGGGACCACGGTCACCGTCTCCTCA"
    germ = v + junction[:3] + "N" * (len(junction) - 6) + junction[-3:] + fr4
    rows = []
    for family, base_pos in enumerate((0, 40)):
        for k in range(4):
            seq = list(v + junction + fr4)
            for p in range(base_pos, base_pos + 1 + k):
                seq[p] = "T" if seq[p] != "T" else "A"
            rows.append({"sequence_id": f"f{family}s{k}", "clone_id": f"C{family}",
                         "sequence_alignment": "".join(seq), "germline_alignment": germ,
                         "junction": junction, "v_call": "IGHV1-2*01", "j_call": "IGHJ4*02",
                         "c_call": "IGHM", "locus": "IGH", "duplicate_count": 1 + k})
    path = tmp_path / "clonal_full.tsv"
    pl.DataFrame(rows).write_csv(path, separator="\t")
    return path


def test_candidates_writes_the_contract_and_what_separates_them(clonal_full, tmp_path):
    out = tmp_path / "cand"
    run("lineage", "candidates", str(clonal_full), "-o", str(out), "--method", "nj")
    frame = pl.read_parquet(out / "candidates.parquet")
    assert tuple(frame.columns[:10]) == ("clone_id", "seq", "nt_seq", "cdr3_seq", "cdr3_start",
                                         "cdr3_end", "region_ids", "v_name", "j_name", "c_name")
    assert set(frame["lineage_family_id"]) == {"C0", "C1"}
    assert set(frame["candidate_source"]) == {"observed", "family_consensus",
                                              "inferred_ancestor"}
    assert frame["clone_id"].n_unique() == frame.height
    sep = read(out / "discriminating.tsv")
    assert sep.height > 0
    assert set(sep.columns) == {"lineage_family_id", "residue", "region_id", "clone_id", "aa",
                                "n_distinct"}


def test_candidates_can_emit_observed_only(clonal_full, tmp_path):
    out = tmp_path / "cand"
    run("lineage", "candidates", str(clonal_full), "-o", str(out), "--include", "observed")
    frame = pl.read_parquet(out / "candidates.parquet")
    assert set(frame["candidate_source"]) == {"observed"}
    assert frame.height == 8
    assert frame["c_name"].to_list() == ["IGHM"] * 8


def test_candidates_let_no_abundance_column_through(clonal_full, tmp_path):
    out = tmp_path / "cand"
    run("lineage", "candidates", str(clonal_full), "-o", str(out))
    frame = pl.read_parquet(out / "candidates.parquet")
    assert "duplicate_count" in read(clonal_full).columns
    assert not {"duplicate_count", "consensus_count", "umi_count", "cell_count",
                "n_observations"} & set(frame.columns)


def test_candidates_refuse_a_table_with_no_junction(clonal, tmp_path):
    result = runner.invoke(app, ["lineage", "candidates", str(clonal), "-o",
                                 str(tmp_path / "cand")])
    assert result.exit_code != 0
    assert "junction" in result.output or "junction" in str(result.exception)


def test_omega_fits_a_codon_model_per_region(clonal, tmp_path):
    out = tmp_path / "omega.tsv"
    run("lineage", "omega", str(clonal), "-o", str(out), "--partition", "fwr_cdr")
    frame = pl.read_csv(out, separator="\t")
    assert set(frame["partition"]) <= {"fwr", "cdr"}
    assert frame["estimator"].unique().to_list() == ["codon_ml"]
    assert frame["omega"].null_count() == 0
    assert (frame["n_branches"] > 0).all()
    # Without --interval the bounds are holes, never zeros.
    assert frame["omega_lower"].null_count() == frame.height


def test_omega_needs_clonal_families(airr, tmp_path):
    result = runner.invoke(app, ["lineage", "omega", str(airr)])
    assert result.exit_code != 0
    assert "clone_id" in result.output
