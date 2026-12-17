"""Lineage trees: the topology, the reconstruction, and what it refuses to invent."""
from __future__ import annotations

import random

import itertools

import polars as pl
import pytest

from vdjtools.lineage.trees import (ROOT, ancestral, consensus, discriminating_positions,
                                    family_trees, from_newick, hamming_matrix, lineage_tree,
                                    switch_count, to_dot, to_newick)

G = "ACGTACGTACGTACGTACGTACGT"


def mutate(base, **changes):
    s = list(base)
    for pos, ch in changes.items():
        s[int(pos)] = ch
    return "".join(s)


def edges_of(tree):
    return {(p, c): d for p, c, d in zip(tree.edges["parent"], tree.edges["child"],
                                         tree.edges["distance"])}


# ------------------------------------------------------------------ shape

def test_the_root_is_the_germline_and_is_always_present():
    t = lineage_tree([mutate(G, **{"0": "T"})], G, ids=["a"])
    assert t.root == ROOT
    assert ROOT in t.nodes["node_id"].to_list()
    assert t.nodes.filter(pl.col("node_id") == ROOT)["observed"].item() is False


def test_a_family_of_one_still_has_a_root():
    # Dropping the root for the one-member case would make it a different shape from every
    # other tree, and every traversal would then need a special case.
    t = lineage_tree([mutate(G, **{"3": "A"})], G, ids=["only"])
    assert len(t) == 2
    assert edges_of(t) == {(ROOT, "only"): 1}


def test_it_is_a_tree_every_node_reachable_once():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"0": "T", "4": "T"}), mutate(G, **{"8": "G"})]
    t = lineage_tree(seqs, G, ids=list("abc"))
    assert t.edges.height == len(t) - 1
    assert t.edges["child"].n_unique() == t.edges.height      # each node has one parent
    assert ROOT not in t.edges["child"].to_list()             # except the root


def test_identical_sequences_collapse_onto_one_node():
    same = mutate(G, **{"0": "T"})
    t = lineage_tree([same, same, mutate(G, **{"8": "G"})], G, ids=["a", "b", "c"])
    ids = t.nodes["node_id"].to_list()
    assert "a|b" in ids
    assert len(t) == 3                                         # root + collapsed pair + c


def test_an_observed_sequence_equal_to_the_germline_is_the_root():
    # It IS the root, not a child of it at distance zero.
    t = lineage_tree([G, mutate(G, **{"0": "T"})], G, ids=["naive", "mut"])
    assert len(t) == 2
    assert edges_of(t) == {(ROOT, "mut"): 1}


def test_distances_are_hamming_and_accumulate_along_the_path():
    child = mutate(G, **{"0": "T"})
    grand = mutate(G, **{"0": "T", "4": "T"})
    t = lineage_tree([child, grand], G, ids=["c", "g"])
    assert edges_of(t) == {(ROOT, "c"): 1, ("c", "g"): 1}
    d = dict(zip(t.nodes["node_id"], t.nodes["distance_from_root"]))
    assert d["g"] == 2 and d["c"] == 1 and d[ROOT] == 0


def test_the_tree_really_is_the_minimum_spanning_one():
    # Brute force every spanning tree of the 4-node graph and check none is lighter. Without
    # this the test suite would accept any connected tree at all.
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"0": "T", "4": "T"}), mutate(G, **{"12": "G"})]
    t = lineage_tree(seqs, G, ids=list("abc"))
    ours = sum(t.edges["distance"].to_list())
    labels = t.nodes["node_id"].to_list()
    seq = dict(zip(labels, t.nodes["sequence"].to_list()))
    order = [ROOT] + [n for n in labels if n != ROOT]
    d = hamming_matrix([seq[n] for n in order])
    n = len(order)
    all_edges = list(itertools.combinations(range(n), 2))
    best = min(
        sum(int(d[i][j]) for i, j in combo)
        for combo in itertools.combinations(all_edges, n - 1)
        if _connected(n, combo))
    assert ours == best


def _connected(n, edges):
    seen, stack, adj = {0}, [0], {i: [] for i in range(n)}
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)
    while stack:
        for nxt in adj[stack.pop()]:
            if nxt not in seen:
                seen.add(nxt); stack.append(nxt)
    return len(seen) == n


def test_unequal_lengths_are_refused_by_name():
    with pytest.raises(ValueError, match="aligned sequences"):
        lineage_tree([G, G[:-1]], G, ids=["a", "b"])


def test_mismatched_id_count_is_refused():
    with pytest.raises(ValueError, match="ids for"):
        lineage_tree([G, G], G, ids=["only-one"])


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="mst"):
        lineage_tree([G], G, method="upgma")


def test_building_is_deterministic():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"4": "T"}), mutate(G, **{"8": "G"})]
    a = lineage_tree(seqs, G, ids=list("abc"))
    b = lineage_tree(seqs, G, ids=list("abc"))
    assert edges_of(a) == edges_of(b)


# ------------------------------------------------------- neighbour joining + parsimony

def test_neighbour_joining_creates_unobserved_internal_nodes():
    # The point of this topology: a plasma cell's antibody need not be in the repertoire, so an
    # inferred intermediate has to be expressible.
    seqs = [mutate(G, **{"0": "T", "4": "T"}), mutate(G, **{"0": "T", "8": "G"}),
            mutate(G, **{"12": "A"}), mutate(G, **{"16": "C"})]
    t = lineage_tree(seqs, G, ids=list("abcd"), method="nj")
    anc = ancestral(t)
    assert anc.filter(pl.col("reconstructed")).height >= 1
    assert all(len(s) == len(G) for s in anc["sequence"].to_list())


def test_a_reconstructed_ancestor_sits_between_the_germline_and_its_descendants():
    # Two sequences sharing one mutation and differing in another: their common ancestor must
    # carry the shared mutation and not the private ones.
    a = mutate(G, **{"0": "T", "4": "T"})
    b = mutate(G, **{"0": "T", "8": "G"})
    t = lineage_tree([a, b, mutate(G, **{"20": "C"})], G, ids=["a", "b", "far"], method="nj")
    seqs = t.sequences()
    inferred = [s for n, s in seqs.items() if n.startswith("inferred")]
    assert inferred, "neighbour joining produced no internal node"
    # The shared mutation at 0 belongs to the ancestor; the private ones at 4 and 8 do not, so
    # those positions must still hold the germline base. Asserted against G rather than against
    # literal bases, so the test cannot drift from the germline it is checking.
    assert any(s[0] == "T" and s[4] == G[4] and s[8] == G[8] for s in inferred)


def test_the_root_keeps_the_germline_sequence_exactly():
    # The germline is known, not estimated. Letting parsimony re-infer it would throw away the
    # one fixed point the problem gives us.
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"4": "T"}), mutate(G, **{"8": "G"})]
    for method in ("mst", "nj"):
        t = lineage_tree(seqs, G, ids=list("abc"), method=method)
        assert t.sequences()[ROOT] == G, method


def test_ancestral_on_an_mst_reconstructs_nothing_and_says_so():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"0": "T", "4": "T"})]
    anc = ancestral(lineage_tree(seqs, G, ids=["a", "b"]))
    assert anc["reconstructed"].sum() == 0
    assert anc.filter(pl.col("node_id") != ROOT)["observed"].all()


# --------------------------------------------------------------- switch counting

def test_one_compartment_requires_no_switches():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"0": "T", "4": "T"})]
    t = lineage_tree(seqs, G, ids=["a", "b"])
    assert switch_count(t, {"a": "blood", "b": "blood"})["n_switches"].item() == 0


def test_a_single_clean_split_is_one_switch():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"0": "T", "4": "T"}), mutate(G, **{"12": "G"})]
    t = lineage_tree(seqs, G, ids=list("abc"))
    got = switch_count(t, {"a": "blood", "b": "blood", "c": "tumour"})
    assert got["n_switches"].item() == 1
    assert got["n_states"].item() == 2


def test_more_interleaving_needs_more_switches():
    # A chain whose labels alternate cannot be explained by one change.
    chain, ids, labels = [], [], {}
    for i in range(6):
        chain.append(mutate(G, **{str(k): "T" for k in range(i + 1)}))
        ids.append(f"n{i}")
        labels[f"n{i}"] = "blood" if i % 2 == 0 else "tumour"
    t = lineage_tree(chain, G, ids=ids)
    assert switch_count(t, labels)["n_switches"].item() > 1


def test_an_unlabelled_node_is_free_and_does_not_force_a_switch():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"0": "T", "4": "T"})]
    t = lineage_tree(seqs, G, ids=["a", "b"])
    # The germline is never labelled; a labelling scheme that charged for it would report 1 here.
    assert switch_count(t, {"a": "blood", "b": "blood"})["n_switches"].item() == 0


def test_no_labels_at_all_is_a_null_count_not_a_zero():
    seqs = [mutate(G, **{"0": "T"})]
    t = lineage_tree(seqs, G, ids=["a"])
    got = switch_count(t, {})
    assert got["n_switches"].item() is None
    assert got["n_labelled"].item() == 0


def test_switch_count_reports_what_it_rests_on():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"12": "G"})]
    t = lineage_tree(seqs, G, ids=["a", "b"], clone_id="C7")
    got = switch_count(t, {"a": "blood"})
    assert got["clone_id"].item() == "C7"
    assert got["n_labelled"].item() == 1
    assert got["n_nodes"].item() == 3


# ------------------------------------------------------------------ queries

def test_consensus_takes_the_majority_base():
    a, b, c = mutate(G, **{"0": "T"}), mutate(G, **{"0": "T"}), G
    assert consensus([a, b, c])[0] == "T"


def test_a_consensus_tie_is_an_iupac_code_not_an_arbitrary_pick():
    # Resolving by sort order invents a sequence no member has and no evidence supports.
    assert consensus([mutate(G, **{"0": "T"}), G])[0] == "W"      # A or T


def test_consensus_of_nothing_is_refused():
    with pytest.raises(ValueError, match="undefined"):
        consensus([])


def test_discriminating_positions_finds_only_the_differing_columns():
    a = mutate(G, **{"0": "T", "4": "T"})
    b = mutate(G, **{"0": "T"})
    got = discriminating_positions([a, b], ids=["a", "b"])
    assert sorted(set(got["position"].to_list())) == [5]          # 1-based
    assert dict(zip(got["node_id"], got["base"])) == {"a": "T", "b": "A"}


def test_a_single_member_discriminates_nothing():
    got = discriminating_positions([G], ids=["a"])
    assert got.height == 0
    assert got.schema["position"] == pl.Int64


# ------------------------------------------------------------------- export

def test_newick_is_balanced_and_rooted_at_the_germline():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"0": "T", "4": "T"}), mutate(G, **{"12": "G"})]
    nwk = to_newick(lineage_tree(seqs, G, ids=list("abc")))
    assert nwk.endswith(f"{ROOT};")
    assert nwk.count("(") == nwk.count(")")
    assert ":1" in nwk


def test_a_label_needing_quotes_gets_them():
    same = mutate(G, **{"0": "T"})
    nwk = to_newick(lineage_tree([same, same], G, ids=["a b", "c"]))
    assert "'" in nwk


def test_dot_marks_root_observed_and_inferred_differently():
    seqs = [mutate(G, **{"0": "T", "4": "T"}), mutate(G, **{"0": "T", "8": "G"}),
            mutate(G, **{"12": "A"}), mutate(G, **{"16": "C"})]
    dot = to_dot(lineage_tree(seqs, G, ids=list("abcd"), method="nj"))
    assert "digraph" in dot and dot.rstrip().endswith("}")
    assert "doublecircle" in dot              # the root
    assert "diamond" in dot                   # an inferred ancestor


# -------------------------------------------------------------- cohort entry

def airr(rows):
    return pl.DataFrame(rows, orient="row",
                        schema={"sequence_id": pl.String, "clone_id": pl.String,
                                "sequence_alignment": pl.String,
                                "germline_alignment": pl.String})


def test_family_trees_builds_one_tree_per_clone():
    df = airr([("a", "C1", mutate(G, **{"0": "T"}), G),
               ("b", "C1", mutate(G, **{"0": "T", "4": "T"}), G),
               ("c", "C2", mutate(G, **{"12": "G"}), G),
               ("d", "C2", mutate(G, **{"12": "G", "16": "A"}), G)])
    trees = family_trees(df)
    assert sorted(trees) == ["C1", "C2"]
    assert trees["C1"].clone_id == "C1"


def test_families_below_the_floor_are_skipped_by_default():
    df = airr([("a", "C1", mutate(G, **{"0": "T"}), G),
               ("b", "C1", mutate(G, **{"0": "T", "4": "T"}), G),
               ("c", "C2", mutate(G, **{"12": "G"}), G)])
    assert sorted(family_trees(df)) == ["C1"]
    assert sorted(family_trees(df, min_size=1)) == ["C1", "C2"]


def test_a_family_with_two_germlines_is_refused_by_name():
    df = airr([("a", "C1", mutate(G, **{"0": "T"}), G),
               ("b", "C1", mutate(G, **{"4": "T"}), mutate(G, **{"20": "G"}))])
    with pytest.raises(ValueError, match="distinct germline"):
        family_trees(df)


def test_a_missing_column_is_named():
    with pytest.raises(ValueError, match="sequence_alignment"):
        family_trees(pl.DataFrame({"sequence_id": ["a"], "clone_id": ["C1"],
                                   "germline_alignment": [G]}))


# -------------------------------------------------------------- newick import

def test_newick_round_trips_exactly():
    seqs = [mutate(G, **{"0": "T"}), mutate(G, **{"0": "T", "4": "T"}), mutate(G, **{"12": "G"})]
    nwk = to_newick(lineage_tree(seqs, G, ids=list("abc")))
    assert to_newick(from_newick(nwk)) == nwk


def test_an_imported_tree_keeps_its_own_root_name():
    # The root is whatever the file called it. Defaulting it to this module's constant makes
    # every traversal start from a node that does not exist.
    t = from_newick("((a:1,b:1)inner:2,c:1)myroot;")
    assert t.root == "myroot"
    assert switch_count(t, {"a": "x", "b": "x", "c": "y"})["n_switches"].item() == 1


def test_an_unrooted_tree_can_be_rerooted_on_the_germline_tip():
    # Published B-cell trees often carry the germline as an ordinary tip; re-rooting on it is
    # what turns a phylogeny into a lineage.
    t = from_newick("((a:1,b:1)n:2,germline:1);", root="germline")
    assert t.root == "germline"
    assert ROOT not in t.edges["child"].to_list()


def test_unnamed_internal_nodes_get_stable_ids():
    a = from_newick("((a:1,b:1):2,c:1);")
    b = from_newick("((a:1,b:1):2,c:1);")
    assert a.nodes["node_id"].to_list() == b.nodes["node_id"].to_list()


def test_quoted_labels_survive_import():
    t = from_newick("('a b':1,c:1)root;")
    assert "a b" in t.nodes["node_id"].to_list()


def test_sequences_fill_where_known_and_are_null_elsewhere():
    t = from_newick("((a:1,b:1)n:2)germline;", sequences={"germline": G, "a": G, "b": G})
    seqs = dict(zip(t.nodes["node_id"], t.nodes["sequence"]))
    assert seqs["a"] == G
    assert seqs["n"] is None
    assert t.nodes.filter(pl.col("node_id") == "n")["observed"].item() is False


@pytest.mark.parametrize("bad,match", [
    ("", "empty"),
    ("((a:1,b:1)", "unbalanced"),
    ("(a:1,b:1);extra", "trailing"),
])
def test_malformed_newick_is_refused_with_a_reason(bad, match):
    with pytest.raises(ValueError, match=match):
        from_newick(bad)


def test_an_unknown_reroot_target_is_refused():
    with pytest.raises(ValueError, match="not a node"):
        from_newick("(a:1,b:1)r;", root="nosuch")


@pytest.mark.parametrize("seed", [0, 1, 7, 23])
def test_a_neighbour_joining_tree_of_a_real_size_assembles(seed):
    """Regression: NJ broke on every family of ~16 or more sequences.

    NJ numbers its internal nodes in join order, so once the tree is rooted at the germline a
    parent's index is often higher than its child's. The edge list was emitted sorted by
    parent index, which reaches a child before the parent whose depth it needs -- a KeyError,
    found by running the builder over published families rather than over fixtures, because
    the fixtures were all small enough that the two orders coincided.
    """
    rng = random.Random(seed)
    base = "ACGTTGCAACGGTTACCAGTGACATCGGATTACCGGATCA" * 3
    seqs = []
    for _ in range(16):
        s = list(base)
        for _ in range(rng.randint(1, 6)):
            p = rng.randrange(len(s))
            s[p] = rng.choice([b for b in "ACGT" if b != s[p]])
        seqs.append("".join(s))
    tree = lineage_tree(seqs, base, ids=[f"s{i}" for i in range(16)], clone_id="X",
                        method="nj")
    assert tree.nodes["depth"].null_count() == 0
    assert tree.nodes["distance_from_root"].null_count() == 0
    # And the edge table reads top-down, which every consumer assumes.
    seen = {tree.root}
    for parent, child in zip(tree.edges["parent"], tree.edges["child"]):
        assert parent in seen
        seen.add(child)


def test_an_edge_list_that_is_not_one_rooted_tree_is_refused():
    from vdjtools.lineage.trees import _assemble
    with pytest.raises(ValueError, match="not reachable from the root"):
        _assemble(["AC", "AG", "AT"], ["germline", "a", "b"], [(0, 1, 1)], "X", "mst",
                  observed=[False, True, True])


def test_an_imgt_numbering_gap_stays_a_gap_through_consensus_and_reconstruction():
    """A column nobody has a base in is structure, not an unread base.

    The Fitch encoding maps a gap to all four bases, which is right for a deletion in one
    member and wrong for a numbering gap every member and the germline share: the ancestor
    came back claiming `N`, an unread base at a position the numbering says does not exist.
    Found on real IMGT-gapped families; every fixture here was ungapped and agreed with it.
    """
    from vdjtools.lineage import consensus, lineage_tree

    germ = "ACGTTGCAAC" + "..." + "GGTTACCAGTGACATCGGAT"

    def at(*sites):
        out = list(germ)
        for pos, base in sites:
            assert out[pos] != base and out[pos] not in ".-"
            out[pos] = base
        return "".join(out)

    members = [germ, at((3, "A")), at((3, "A"), (16, "C")), at((20, "C"))]
    assert all(len(m) == len(germ) for m in members)
    assert consensus(members)[10:13] == "...", "an all-gap column is a gap"
    assert "N" not in consensus(members)

    tree = lineage_tree(members, germ, ids=list("abcd"), clone_id="g", method="nj")
    inferred = [s for s, o, n in zip(tree.nodes["sequence"], tree.nodes["observed"],
                                     tree.nodes["node_id"]) if not o and n != tree.root]
    assert inferred, "the fixture must actually produce a reconstructed node"
    for seq in inferred:
        assert seq[10:13] == "..."
        assert len(seq) == len(germ)
