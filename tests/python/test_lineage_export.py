"""Auditable export: membership, node and edge tables, DOT, legend and declared collapse.

The acceptance cases from the export issue, as fixtures: mixed compartments, an observed
internal node, duplicate sequence states, a zero-length branch, an unknown isotype and a large
polytomy. Every one of them is checked for membership and count conservation, not only for
producing output.
"""
from __future__ import annotations

import polars as pl
import pytest

from vdjtools.lineage import (PALETTE, UNKNOWN_COLOUR, collapse_subtrees, edge_table,
                              family_trees, lineage_tree, membership, node_annotations,
                              node_table, render, to_graphviz)

G = "ACGTTGCAACGGTTACCAGTGACATCGGATTACCGGATCA" * 3


def mut(seq: str, *changes) -> str:
    out = list(seq)
    for pos, base in changes:
        assert out[pos] != base
        out[pos] = base
    return "".join(out)


#: a and b are the SAME sequence from two compartments; c descends from them; d is separate
#: and has no isotype call.
MEMBERS = {"a": ((5, "T"),), "b": ((5, "T"),), "c": ((5, "T"), (10, "A")), "d": ((30, "A"),)}
TISSUE = {"a": "blood", "b": "tumour", "c": "tumour", "d": "blood"}
ISOTYPE = {"a": "IGHG1", "b": "IGHG1", "c": "IGHA1", "d": None}
READS = {"a": 7, "b": 2, "c": 5, "d": 1}


@pytest.fixture
def df():
    return pl.DataFrame([
        {"sequence_id": sid, "clone_id": "C1", "sequence_alignment": mut(G, *changes),
         "germline_alignment": G, "tissue": TISSUE[sid], "c_call": ISOTYPE[sid],
         "duplicate_count": READS[sid]}
        for sid, changes in MEMBERS.items()])


@pytest.fixture
def trees(df):
    return family_trees(df, method="mst")


# ------------------------------------------------------------------ membership

def test_every_observation_appears_exactly_once(trees, df):
    m = membership(trees, df)
    observed = m.filter(pl.col("sequence_id").is_not_null())
    assert sorted(observed["sequence_id"].to_list()) == sorted(MEMBERS)
    assert observed["sequence_id"].n_unique() == len(MEMBERS)


def test_weights_sum_back_to_the_input(trees, df):
    m = membership(trees, df)
    assert m["duplicate_count"].sum() == df["duplicate_count"].sum() == 15


def test_a_collapsed_node_is_reversible(trees, df):
    # a and b are identical and share one node; the map is how a reader gets back to both.
    m = membership(trees, df)
    shared = m.filter(pl.col("node_id") == "a|b")
    assert sorted(shared["sequence_id"].to_list()) == ["a", "b"]
    assert shared["duplicate_count"].sum() == 9


def test_an_inferred_node_carries_no_weight_and_no_id(df):
    trees = family_trees(df, method="nj")
    m = membership(trees, df)
    inferred = m.filter(pl.col("state_source") == "reconstructed")
    assert inferred.height >= 1
    assert inferred["sequence_id"].null_count() == inferred.height
    # Null, never 0: a 0 would sum into a total as though somebody had counted it.
    assert inferred["duplicate_count"].null_count() == inferred.height
    assert m["duplicate_count"].sum() == df["duplicate_count"].sum()


def test_the_germline_root_is_its_own_state_source(trees, df):
    m = membership(trees, df)
    assert m.filter(pl.col("node_id") == "germline")["state_source"].to_list() == ["germline"]


def test_a_zero_length_edge_does_not_merge_two_nodes(df):
    # Neighbour joining puts a reconstructed ancestor at distance 0 from an observed node.
    # They are still two nodes, and membership must not fold one into the other.
    trees = family_trees(df, method="nj")
    tree = trees["C1"]
    zero = [(p, c) for p, c, d in zip(tree.edges["parent"], tree.edges["child"],
                                      tree.edges["distance"]) if d == 0]
    assert zero, "fixture no longer produces a zero-length branch"
    m = membership(trees, df)
    for parent, child in zero:
        assert parent in m["node_id"].to_list() and child in m["node_id"].to_list()


# ------------------------------------------------------------------ node and edge tables

def test_the_node_table_counts_what_the_membership_holds(trees, df):
    nodes, m = node_table(trees), membership(trees, df)
    counted = m.filter(pl.col("sequence_id").is_not_null()) \
               .group_by("node_id").len().sort("node_id")
    declared = nodes.filter(pl.col("n_observations") > 0) \
                    .select("node_id", "n_observations").sort("node_id")
    assert counted["len"].to_list() == declared["n_observations"].to_list()


def test_an_observed_internal_node_is_observed_and_not_a_tip(trees):
    nodes = node_table(trees)
    internal = nodes.filter(pl.col("node_id") == "a|b").row(0, named=True)
    assert internal["state_source"] == "observed" and internal["is_tip"] is False


def test_the_edge_table_keeps_the_distances(trees):
    edges = edge_table(trees)
    assert edges.height == len(trees["C1"]) - 1
    assert edges["distance"].to_list() == trees["C1"].edges["distance"].to_list()


def test_node_and_edge_cardinality_agree_with_the_tree(trees):
    assert node_table(trees).height == len(trees["C1"])
    assert edge_table(trees).height == trees["C1"].edges.height


# ------------------------------------------------------------------ annotations

def test_a_node_two_compartments_keeps_both_values(trees, df):
    ann = node_annotations(trees, df, columns=["tissue"])
    shared = ann.filter(pl.col("node_id") == "a|b").sort("value")
    assert shared["value"].to_list() == ["blood", "tumour"]
    assert shared["n_observations"].to_list() == [1, 1]


def test_an_unknown_call_stays_a_row_with_a_null_value(trees, df):
    ann = node_annotations(trees, df, columns=["c_call"])
    row = ann.filter(pl.col("node_id") == "d").row(0, named=True)
    assert row["value"] is None and row["n_observations"] == 1


def test_an_inferred_node_acquires_no_isotype(df):
    trees = family_trees(df, method="nj")
    ann = node_annotations(trees, df, columns=["c_call", "tissue"])
    inferred = set(node_table(trees).filter(pl.col("state_source") != "observed")["node_id"])
    assert inferred and not (inferred & set(ann["node_id"].to_list()))


def test_annotations_conserve_the_observations(trees, df):
    for col in ("tissue", "c_call"):
        ann = node_annotations(trees, df, columns=[col])
        assert ann["n_observations"].sum() == df.height


def test_a_missing_annotation_column_is_named(trees, df):
    with pytest.raises(ValueError, match="nosuch"):
        node_annotations(trees, df, columns=["nosuch"])


# ------------------------------------------------------------------ DOT and legend

def test_the_dot_states_what_its_geometry_means(trees):
    topo, _ = to_graphviz(trees["C1"], view="topology")
    phylo, _ = to_graphviz(trees["C1"], view="phylogram")
    assert "Edge length carries no information" in topo
    assert "one rank step = one substitution" in phylo
    assert "minlen=" in phylo and "minlen=" not in topo


def test_the_title_and_the_caption_are_two_lines(trees):
    # The first rendered figure ran them together with a literal backslash-n in the middle:
    # the caption was escaped after being joined, which doubles DOT's own line break.
    dot, _ = to_graphviz(trees["C1"], title="C1")
    assert 'label="C1\\nEdge length' in dot
    assert "\\\\n" not in dot


def test_a_quote_in_a_title_cannot_break_the_dot(trees):
    dot, _ = to_graphviz(trees["C1"], title='a "quoted" clone')
    assert '\\"quoted\\"' in dot


def test_the_legend_names_every_channel_the_dot_uses(trees):
    dot, legend = to_graphviz(trees["C1"], view="topology",
                              annotation={"a|b": "blood", "c": "tumour"})
    assert set(legend["channel"].to_list()) >= {"shape", "edge label", "geometry", "fill"}
    for key in legend.filter(pl.col("channel") == "shape")["key"]:
        assert f"shape={key}" in dot
    for colour in legend.filter(pl.col("channel") == "fill")["meaning"]:
        assert colour in dot


def test_an_unannotated_node_is_a_visible_category(trees):
    dot, legend = to_graphviz(trees["C1"], annotation={"a|b": "blood"})
    assert UNKNOWN_COLOUR in dot
    assert "unknown or not annotated" in legend["key"].to_list()
    assert PALETTE[0] in dot


def test_an_inferred_node_is_never_coloured_by_a_trait(df):
    trees = family_trees(df, method="nj")
    tree = trees["C1"]
    inferred = [n for n, o in zip(tree.nodes["node_id"], tree.nodes["observed"]) if not o]
    # Even asked to colour one, the drawing refuses: it has no trait to show.
    dot, _ = to_graphviz(tree, annotation={n: "blood" for n in inferred})
    for node in inferred:
        line = next(line for line in dot.split("\n") if line.strip().startswith(f'"{node}"'))
        assert 'fillcolor="white"' in line


def test_an_unknown_view_is_refused(trees):
    with pytest.raises(ValueError, match="view must be one of"):
        to_graphviz(trees["C1"], view="cladogram")


# ------------------------------------------------------------------ large trees

@pytest.fixture
def polytomy():
    """Sixty single-mutation children of the germline: one wide polytomy."""
    seqs, ids = [], []
    for i in range(60):
        pos = i * 2
        seqs.append(mut(G, (pos, next(b for b in "ACGT" if b != G[pos]))))
        ids.append(f"p{i}")
    return lineage_tree(seqs, G, ids=ids, clone_id="BIG")


def test_a_tree_larger_than_max_nodes_is_refused_not_cropped(polytomy):
    with pytest.raises(ValueError, match="cropped drawing"):
        to_graphviz(polytomy, max_nodes=10)
    dot, _ = to_graphviz(polytomy, max_nodes=100)       # raising it is deliberate, and allowed
    assert dot.count("->") == 60


def test_collapse_folds_a_clade_and_says_what_it_folded():
    chain = {"a": ((5, "T"),), "b": ((5, "T"), (10, "A")), "c": ((5, "T"), (10, "A"), (20, "C")),
             "d": ((30, "A"),)}
    tree = lineage_tree([mut(G, *v) for v in chain.values()], G, ids=list(chain),
                        clone_id="C1")
    reduced, provenance = collapse_subtrees(tree, min_size=3)
    assert len(reduced) < len(tree)
    assert set(provenance["collapsed_node"].to_list()) == \
        set(tree.nodes["node_id"].to_list()) - set(reduced.nodes["node_id"].to_list())
    assert reduced.method.endswith("+collapsed")
    # The complete record is untouched: the original tree still has every node and edge.
    assert node_table(tree).height == len(tree)


def test_collapse_never_merges_across_the_label_being_looked_at():
    chain = {"a": ((5, "T"),), "b": ((5, "T"), (10, "A")), "c": ((5, "T"), (10, "A"), (20, "C"))}
    tree = lineage_tree([mut(G, *v) for v in chain.values()], G, ids=list(chain), clone_id="C1")
    mixed = {"a": "blood", "b": "blood", "c": "tumour"}
    reduced, provenance = collapse_subtrees(tree, min_size=2, labels=mixed)
    assert provenance.height == 0 or \
        all(len({mixed.get(n) for n in [row["node_id"], row["collapsed_node"]]}) == 1
            for row in provenance.iter_rows(named=True))


def test_collapse_refuses_a_nonsensical_size(polytomy):
    with pytest.raises(ValueError, match="at least 2"):
        collapse_subtrees(polytomy, min_size=1)


def test_a_collapsed_drawing_can_say_how_many_it_stands_for(polytomy):
    dot, legend = to_graphviz(polytomy, max_nodes=100, sizes={"p0": 12})
    assert 'label="12"' in dot
    assert "observations behind a collapsed clade" in legend["meaning"].to_list()


def test_nodes_are_unlabelled_by_default_so_the_topology_is_readable(trees):
    # Found by rendering a real family: a node id is a read name, a collapsed node is all of
    # them joined, and Graphviz sizes a circle to its text -- so labelled nodes swamp the
    # topology the figure exists to show.
    plain, _ = to_graphviz(trees["C1"])
    assert 'label=""' in plain and '"a|b" [shape=circle' in plain
    assert 'label="a|b"' not in plain
    assert "fixedsize=true" in plain
    named, _ = to_graphviz(trees["C1"], node_label="id")
    assert 'label="a|b"' in named


def test_an_unknown_node_label_mode_is_refused(trees):
    with pytest.raises(ValueError, match="node_label must be"):
        to_graphviz(trees["C1"], node_label="sequence")


# ------------------------------------------------------------------ rendering

def test_render_writes_a_vector_file_or_names_what_to_install(trees, tmp_path):
    import shutil as _shutil
    dot, _ = to_graphviz(trees["C1"])
    out = tmp_path / "tree.svg"
    if _shutil.which("dot") is None:
        with pytest.raises(RuntimeError, match="Graphviz"):
            render(dot, out)
        assert not out.exists()          # and nothing was quietly written
    else:
        assert render(dot, out) == out and out.stat().st_size > 0
        assert out.read_text().lstrip().startswith(("<?xml", "<svg"))


def test_render_refuses_a_raster_format(trees, tmp_path):
    dot, _ = to_graphviz(trees["C1"])
    with pytest.raises(ValueError, match="vector"):
        render(dot, tmp_path / "tree.png")
