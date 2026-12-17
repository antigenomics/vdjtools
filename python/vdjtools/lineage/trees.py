"""Germline-rooted lineage trees, ancestral reconstruction, and tree export.

A clonal family is a set of sequences descended from one rearrangement, so its natural shape is
a tree rooted at the **germline** -- the unmutated rearrangement every member descends from.
Having the germline makes the root known rather than estimated, which is the one thing B-cell
phylogenetics has that most phylogenetics does not, and it is why these trees are rooted by
construction instead of by an outgroup argument.

Two topologies, because they answer different questions:

``method="mst"`` builds the minimum spanning tree over the germline and the observed sequences
and orients it away from the germline. Every node is something that was actually sequenced, so
an observed sequence can be the ancestor of another -- which in a B-cell lineage is often true
and is exactly what you want when the question is "who descends from whom". For symmetric edge
weights the MST oriented from a root **is** the minimum spanning arborescence from that root, so
this is exact rather than a heuristic standing in for one.

``method="nj"`` builds a bifurcating tree by neighbour joining with the germline as outgroup.
Its internal nodes are **unobserved**, which is the point: a plasma cell's antibody need not be
in the sampled repertoire, so an inferred intermediate is a legitimate candidate rather than an
artefact. :func:`ancestral` then reconstructs what those internal nodes were.

**Ancestral reconstruction here is maximum parsimony (Fitch), and that is a deliberate ceiling.**
Parsimony on a rooted tree is exact, cheap and deterministic, and it does not pretend to a
substitution model it has not fitted. Maximum-likelihood ancestors under a codon model are a
different claim and belong to a backend that fits one; nothing here should be read as that.
Where parsimony cannot decide a position it says so with an IUPAC ambiguity code rather than
picking a base, because a reconstructed ancestor that silently invents residues is a sequence
somebody will search a mass spectrum against.

**Checked against published trees, 2026-12-17.** 48 B-cell lineage trees from an openly
published tree-analysis package, built by its own method and shipped with labelled tips
(biopsy, timepoint, isotype). All 48 parse with :func:`from_newick`. Counting switches on
**their** topology with :func:`switch_count` is an independent check of the parsimony code,
since the topology is none of our doing; rebuilding the tree from the same sequences and
germline and counting again compares the topologies themselves:

- **31 of 48 trees give an identical switch count**, median difference 0, mean -0.125,
  range -3 to +2.
- The two trees where ours reports 0 and theirs more are the only ones where the difference
  changes the qualitative reading (compartment-restricted or not).

**Node counts are not comparable between the two and the table should not be read as if they
were**: identical sequences collapse onto one node here and are separate tips there, so one
family is 81 tips in their tree and 41 nodes in ours. The switch count is comparable because it
counts label changes, not nodes. And their trees come from a maximum-likelihood method with a
fitted substitution model -- agreement at this level says the topologies carry the same
compartment structure, not that the two methods are interchangeable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from .schema import GAP_CHARACTERS

#: The node id given to the germline root.
ROOT = "germline"

#: Reverse IUPAC: a frozenset of bases -> the code that denotes exactly that set. Used when
#: parsimony leaves a position undecided, so the ambiguity is visible in the sequence itself.
_IUPAC = {frozenset("A"): "A", frozenset("C"): "C", frozenset("G"): "G", frozenset("T"): "T",
          frozenset("AG"): "R", frozenset("CT"): "Y", frozenset("CG"): "S",
          frozenset("AT"): "W", frozenset("GT"): "K", frozenset("AC"): "M",
          frozenset("CGT"): "B", frozenset("AGT"): "D", frozenset("ACT"): "H",
          frozenset("ACG"): "V", frozenset("ACGT"): "N"}


@dataclass(frozen=True)
class LineageTree:
    """A rooted tree over one clonal family.

    ``nodes`` has one row per node (``node_id``, ``sequence``, ``observed``, ``depth``,
    ``distance_from_root``); ``edges`` has one row per edge (``parent``, ``child``,
    ``distance``). The root is :data:`ROOT` and is always present, even for a family of one --
    a single observed sequence is still a descendant of its germline, and dropping the root
    would make the one-member case a different shape from every other.
    """

    clone_id: str
    nodes: pl.DataFrame
    edges: pl.DataFrame
    method: str
    root: str = ROOT

    def __len__(self) -> int:
        return self.nodes.height

    def children(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {n: [] for n in self.nodes["node_id"].to_list()}
        for p, c in zip(self.edges["parent"], self.edges["child"]):
            out[p].append(c)
        return out

    def sequences(self) -> dict[str, str]:
        return dict(zip(self.nodes["node_id"].to_list(), self.nodes["sequence"].to_list()))


def _matrix(seqs: list[str]) -> np.ndarray:
    """``(n, width)`` uint8 view of equal-length sequences.

    The single owner of this encoding for everything that compares whole sequences
    position-by-position -- trees, clonal families and the spectrum all take it from here. The
    padding variant in `mutations._char_matrix` is deliberately separate: it answers a different
    question (a profile over a fixed window, where a short sequence simply stops) and silently
    padding here would turn a length mismatch into a wrong distance.
    """
    width = len(seqs[0])
    if any(len(s) != width for s in seqs):
        raise ValueError("comparing sequences position by position needs aligned sequences, "
                         f"all of one length; got lengths {sorted({len(s) for s in seqs})}")
    return np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), width)


def _distance_blocks(m: np.ndarray, chunk: int = 256):
    """Yield ``(start, stop, block)`` where ``block[i, j]`` is the Hamming distance from row
    ``start + i`` to row ``j``.

    One kernel for three questions -- the full matrix a tree needs, the thresholded pairs a
    family join needs, and each row's nearest neighbour -- which were three copies of this
    expression until they were not. Chunked over rows rather than materialising the whole
    ``n x n x L`` comparison, because that array is the thing that makes a large bucket fail and
    a chunk bounds it to ``chunk x n x L`` whatever the bucket's size.
    """
    for start in range(0, len(m), chunk):
        stop = min(start + chunk, len(m))
        yield start, stop, (m[start:stop, None, :] != m[None, :, :]).sum(axis=2)


def _all_gap(seqs: list[str]) -> np.ndarray:
    """Columns where every sequence has a gap.

    An alignment gap is **structure, not an unread base**, and the two are different answers:
    ``N`` says a base is there and was not called, a gap says there is no base. Every
    reconstruction here resolves toward ``N`` by default, because the Fitch encoding maps a gap
    to all four bases -- correct for a *deletion in one member*, which parsimony should be free
    to explain, and wrong for an IMGT numbering gap that every member and the germline share.
    Found on real IMGT-gapped families, where it made a reconstructed ancestor claim an unread
    base at a position the numbering says does not exist.
    """
    if not seqs:
        return np.zeros(0, dtype=bool)
    m = _matrix(seqs)
    return np.isin(m, [ord(c) for c in GAP_CHARACTERS]).all(axis=0)


def _restore_gaps(seq: str, template: str, mask: np.ndarray) -> str:
    """Put ``template``'s gap characters back into a reconstructed ``seq``."""
    if not mask.any():
        return seq
    out = list(seq)
    for j in np.flatnonzero(mask):
        out[j] = template[j]
    return "".join(out)


def hamming_matrix(seqs: list[str]) -> np.ndarray:
    """Full pairwise Hamming distance matrix over equal-length sequences."""
    m = _matrix(seqs)
    d = np.zeros((len(seqs), len(seqs)), dtype=np.int32)
    for start, stop, block in _distance_blocks(m):
        d[start:stop] = block
    return d


def _mst_edges(d: np.ndarray) -> list[tuple[int, int, int]]:
    """Minimum spanning tree edges as (i, j, weight), deterministic for a given matrix."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    # A zero distance is a real edge of weight 0, and a sparse matrix cannot hold it. Offset by
    # one before the search and take it back after: the MST of w+1 is the MST of w, because
    # every spanning tree has the same number of edges so the offset shifts all totals equally.
    tree = minimum_spanning_tree(csr_matrix(d.astype(np.float64) + 1.0)).tocoo()
    return sorted(((int(i), int(j), int(round(w)) - 1)
                   for i, j, w in zip(tree.row, tree.col, tree.data)),
                  key=lambda e: (e[2], e[0], e[1]))


def _orient(n: int, edges, root: int) -> list[tuple[int, int, int]]:
    """Orient undirected edges away from ``root`` by breadth-first search."""
    adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
    for i, j, w in edges:
        adj[i].append((j, w)); adj[j].append((i, w))
    seen, order, queue = {root}, [], [root]
    while queue:
        node = queue.pop(0)
        for nxt, w in sorted(adj[node]):
            if nxt not in seen:
                seen.add(nxt); order.append((node, nxt, w)); queue.append(nxt)
    return order


def lineage_tree(sequences, germline: str, *, ids=None, clone_id: str = "",
                 method: str = "mst") -> LineageTree:
    """Build a germline-rooted tree over one clonal family.

    ``sequences`` are the family's aligned V-region sequences, all of one length and of the same
    length as ``germline``. Duplicate sequences collapse onto one node whose id lists every
    observation, because two identical sequences are one point in the tree however many times
    they were read -- and keeping them apart would create zero-length edges that every downstream
    traversal then has to special-case.
    """
    seqs = list(sequences)
    if ids is None:
        ids = [f"s{i}" for i in range(len(seqs))]
    ids = list(ids)
    if len(ids) != len(seqs):
        raise ValueError(f"{len(ids)} ids for {len(seqs)} sequences")
    if method not in ("mst", "nj"):
        raise ValueError(f"method must be 'mst' or 'nj', got {method!r}")

    merged: dict[str, list[str]] = {}
    for seq, sid in zip(seqs, ids):
        merged.setdefault(seq, []).append(sid)
    if germline in merged:
        # An observed sequence identical to the germline IS the root, not a child of it.
        merged.pop(germline)
    labels = [ROOT] + ["|".join(v) for v in merged.values()]
    all_seqs = [germline] + list(merged.keys())
    if method == "nj":
        return _nj_tree(all_seqs, labels, clone_id)

    d = hamming_matrix(all_seqs)
    oriented = _orient(len(all_seqs), _mst_edges(d), 0)
    return _assemble(all_seqs, labels, oriented, clone_id, "mst",
                     observed=[False] + [True] * (len(all_seqs) - 1))


def _assemble(all_seqs, labels, oriented, clone_id, method, observed) -> LineageTree:
    # Walk the edges from the root rather than trusting the order they arrive in. Taking them
    # as given cost a KeyError on every neighbour-joining tree of ~16 or more sequences: NJ
    # numbers its internal nodes in join order, so once the tree is rooted at the germline a
    # parent's index is often HIGHER than its child's, and an edge list sorted by parent
    # reaches a child before the parent whose depth it needs.
    kids: dict[int, list[tuple[int, int]]] = {}
    for p, c, w in oriented:
        kids.setdefault(p, []).append((c, w))
    depth = {0: 0}
    dist = {0: 0}
    queue = [0]
    while queue:
        node = queue.pop(0)
        for c, w in kids.get(node, ()):
            depth[c] = depth[node] + 1
            dist[c] = dist[node] + w
            queue.append(c)
    if len(depth) != len(labels):
        unreachable = [labels[i] for i in range(len(labels)) if i not in depth]
        raise ValueError(
            f"{len(unreachable)} node(s) are not reachable from the root: {unreachable[:3]}; "
            "the edge list does not describe one rooted tree")
    nodes = pl.DataFrame({
        "node_id": labels,
        "sequence": all_seqs,
        "observed": observed,
        "depth": [depth.get(i) for i in range(len(labels))],
        "distance_from_root": [dist.get(i) for i in range(len(labels))],
    }, schema={"node_id": pl.String, "sequence": pl.String, "observed": pl.Boolean,
               "depth": pl.Int64, "distance_from_root": pl.Int64})
    edges = pl.DataFrame({"parent": [labels[p] for p, _, _ in oriented],
                          "child": [labels[c] for _, c, _ in oriented],
                          "distance": [w for _, _, w in oriented]},
                         schema={"parent": pl.String, "child": pl.String,
                                 "distance": pl.Int64})
    # The root is labels[0] by construction in every builder here. Letting it default to the
    # module constant instead silently mislabels the root of any IMPORTED tree, whose root is
    # whatever the file called it -- and every traversal then starts from a node that does not
    # exist.
    return LineageTree(clone_id=clone_id, nodes=nodes, edges=edges, method=method,
                       root=labels[0])


# --------------------------------------------------------------------- parsimony

#: Base -> bit, so a set of possible bases is one integer and Fitch's set operations are
#: bitwise AND/OR over a whole sequence at once.
_BIT = np.zeros(256, dtype=np.uint8)
for _b, _v in zip("ACGT", (1, 2, 4, 8)):
    _BIT[ord(_b)] = _v
_BIT[ord("N")] = 15
_BIT[ord("-")] = 15
_BIT[ord(".")] = 15

_FROM_BIT = {1: "A", 2: "C", 4: "G", 8: "T"}


def _bits_to_sequence(bits: np.ndarray) -> str:
    out = []
    for v in bits.tolist():
        if v in _FROM_BIT:
            out.append(_FROM_BIT[v])
        else:
            bases = frozenset(b for b, m in zip("ACGT", (1, 2, 4, 8)) if v & m)
            out.append(_IUPAC.get(bases, "N"))
    return "".join(out)


def _fitch(children: dict, leaf_bits: dict, root, root_bits=None) -> dict:
    """Fitch small parsimony over a rooted tree, vectorised across positions.

    Returns ``node -> bit array``. The up-pass intersects a node's children and falls back to
    their union when the intersection is empty, which is where a change is charged; the
    down-pass then resolves each node toward its parent wherever that is possible, so a
    position only disagrees with the parent when parsimony forces it to.

    ``root_bits`` pins the root -- for a B-cell lineage the root is the germline and is **known**,
    not estimated, and letting parsimony re-infer a sequence we already have would be throwing
    away the one fixed point the problem gives us.
    """
    order, stack = [], [root]
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(children.get(node, ()))

    up: dict = {}
    for node in reversed(order):                     # postorder
        kids = children.get(node, ())
        if not kids:
            up[node] = leaf_bits[node]
            continue
        inter = up[kids[0]].copy()
        union = up[kids[0]].copy()
        for k in kids[1:]:
            inter &= up[k]
            union |= up[k]
        if node in leaf_bits:                        # an observed internal node
            inter &= leaf_bits[node]
            union |= leaf_bits[node]
        up[node] = np.where(inter != 0, inter, union)

    final: dict = {root: root_bits if root_bits is not None else up[root]}
    for node in order:                               # preorder
        for kid in children.get(node, ()):
            resolved = up[kid] & final[node]
            final[kid] = np.where(resolved != 0, resolved, up[kid])
    return final


def _nj_tree(all_seqs: list[str], labels: list[str], clone_id: str) -> LineageTree:
    """Neighbour joining with the germline (index 0) as outgroup, then Fitch internal states."""
    n0 = len(all_seqs)
    if n0 <= 2:
        oriented = [(0, i, int(hamming_matrix(all_seqs)[0, i])) for i in range(1, n0)]
        return _assemble(all_seqs, labels, oriented, clone_id, "nj",
                         observed=[False] + [True] * (n0 - 1))

    d = hamming_matrix(all_seqs).astype(np.float64)
    active = list(range(n0))
    adj: dict[int, list[int]] = {i: [] for i in range(n0)}
    seq_of = {i: all_seqs[i] for i in range(n0)}
    label_of = {i: labels[i] for i in range(n0)}
    next_id = n0
    while len(active) > 2:
        k = len(active)
        sub = d[np.ix_(active, active)]
        total = sub.sum(axis=1)
        q = (k - 2) * sub - total[:, None] - total[None, :]
        np.fill_diagonal(q, np.inf)
        flat = int(np.argmin(q))
        a, b = divmod(flat, k)
        if a > b:
            a, b = b, a                              # deterministic: lower index first
        ia, ib = active[a], active[b]
        u = next_id; next_id += 1
        adj[u] = [ia, ib]; adj[ia].append(u); adj[ib].append(u)
        # Grow the distance matrix for the new node.
        grown = np.zeros((next_id, next_id))
        grown[:d.shape[0], :d.shape[1]] = d
        for other in active:
            if other in (ia, ib):
                continue
            val = 0.5 * (d[ia, other] + d[ib, other] - d[ia, ib])
            grown[u, other] = grown[other, u] = val
        d = grown
        active = [x for x in active if x not in (ia, ib)] + [u]

    last_a, last_b = active
    adj[last_a].append(last_b); adj[last_b].append(last_a)

    # Root at the germline leaf: orient every edge away from node 0.
    children: dict[int, list[int]] = {}
    seen, queue = {0}, [0]
    while queue:
        node = queue.pop(0)
        children[node] = []
        for nxt in sorted(adj[node]):
            if nxt not in seen:
                seen.add(nxt); children[node].append(nxt); queue.append(nxt)

    width = len(all_seqs[0])
    leaf_bits = {i: _BIT[np.frombuffer(seq_of[i].encode(), dtype=np.uint8)]
                 for i in seq_of}
    states = _fitch(children, leaf_bits, 0, root_bits=leaf_bits[0])
    gaps = _all_gap(all_seqs)
    for node in children:
        if node not in seq_of:
            seq_of[node] = _restore_gaps(_bits_to_sequence(states[node]), all_seqs[0], gaps)
            label_of[node] = f"inferred{node - n0 + 1}"

    present = sorted(children)
    index = {node: i for i, node in enumerate(present)}
    depth_of, queue = {0: 0}, [0]
    while queue:
        node = queue.pop(0)
        for kid in children.get(node, ()):
            depth_of[index[kid]] = depth_of.get(index[node], 0) + 1
            queue.append(kid)
    depth_of[index[0]] = 0
    oriented = []
    for parent, kids in children.items():
        for kid in kids:
            dist = sum(1 for x, y in zip(seq_of[parent], seq_of[kid])
                       if x != y and x in "ACGT" and y in "ACGT")
            oriented.append((index[parent], index[kid], dist))
    # Breadth-first from the root, so the edge list reads top-down. _assemble no longer
    # depends on that, but a parent-before-child edge table is what every consumer expects.
    oriented.sort(key=lambda e: (depth_of[e[0]], e[0], e[1]))
    assert width == len(seq_of[present[-1]]), "reconstructed sequence changed length"
    return _assemble([seq_of[n] for n in present], [label_of[n] for n in present],
                     oriented, clone_id, "nj",
                     observed=[n < n0 and n != 0 for n in present])


def ancestral(tree: LineageTree) -> pl.DataFrame:
    """Per-node sequence with its ancestral states resolved by Fitch parsimony.

    Returns ``node_id``, ``sequence``, ``observed``, ``reconstructed`` and ``n_ambiguous``.
    On an ``mst`` tree nothing is reconstructed -- every node is an observed sequence, which is
    the trade that topology makes -- and the frame says so rather than implying otherwise.
    ``n_ambiguous`` counts positions parsimony could not decide, written as IUPAC codes.
    """
    seqs = tree.sequences()
    observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
    return pl.DataFrame({
        "node_id": list(seqs),
        "sequence": [seqs[n] for n in seqs],
        "observed": [bool(observed[n]) for n in seqs],
        "reconstructed": [not observed[n] and n != tree.root for n in seqs],
        "n_ambiguous": [sum(1 for c in seqs[n] if c not in "ACGT") for n in seqs],
    }, schema={"node_id": pl.String, "sequence": pl.String, "observed": pl.Boolean,
               "reconstructed": pl.Boolean, "n_ambiguous": pl.Int64})


def node_observations(node_id: str) -> list[str]:
    """The observation ids that collapsed onto one node.

    :func:`lineage_tree` merges identical sequences onto a single node and names it by joining
    their ids with ``|``. Splitting that name back is the only way to reach the observations
    behind a node, so the convention lives here rather than being re-implemented by every
    caller that needs it.
    """
    return node_id.split("|")


def node_labels(tree: LineageTree, by_observation: dict[str, str]) -> dict[str, str]:
    """One discrete label per node, omitting the nodes whose observations disagree.

    For parsimony, a node needs at most one state, and a node whose merged observations came
    from two compartments has no single one. Leaving it out is what lets Fitch resolve it at
    least cost instead of forcing an arbitrary choice.

    **This is the wrong resolution for occupancy**, where the same node genuinely belongs to
    both -- see :func:`vdjtools.lineage.compartment.compartment_summary`, which reads the
    observations directly for that reason.
    """
    out: dict[str, str] = {}
    for node in tree.nodes["node_id"].to_list():
        seen = {by_observation.get(obs) for obs in node_observations(node)} - {None}
        if len(seen) == 1:
            out[node] = seen.pop()
    return out


def switch_count(tree: LineageTree, labels: dict[str, str]) -> pl.DataFrame:
    """Minimum number of label changes along the tree, by Fitch parsimony on the label.

    The label is any discrete per-node trait -- tissue, timepoint, isotype. The count is the
    fewest changes that explain the observed labels on this topology, so a family confined to
    one compartment scores 0 and one whose members alternate scores high.

    **This is a count, not a test.** It says what the tree requires, not whether that is more or
    fewer switches than chance would give, which needs a null this does not build and should not
    choose on your behalf. It is also not the published PS/SP switch statistics, which are a
    different quantity from a different method; do not report it as those.

    Nodes with no label -- inferred ancestors, or observations the caller could not type -- are
    free to take whatever label costs least, which is what makes the count a minimum.
    """
    children = tree.children()
    states = sorted({v for v in labels.values() if v is not None})
    if not states:
        return pl.DataFrame({"clone_id": [tree.clone_id], "n_switches": [None],
                             "n_labelled": [0], "n_nodes": [len(tree)],
                             "n_states": [0]},
                            schema={"clone_id": pl.String, "n_switches": pl.Int64,
                                    "n_labelled": pl.Int64, "n_nodes": pl.Int64,
                                    "n_states": pl.Int64})
    bit = {s: 1 << i for i, s in enumerate(states)}
    every = (1 << len(states)) - 1
    leaf = {n: np.array([bit.get(labels.get(n), every)], dtype=np.int64)
            for n in tree.nodes["node_id"].to_list()}

    # Count the changes the up-pass is forced into: that count IS the parsimony score.
    order, stack = [], [tree.root]
    while stack:
        node = stack.pop(); order.append(node); stack.extend(children.get(node, ()))
    up, changes = {}, 0
    for node in reversed(order):
        kids = children.get(node, ())
        if not kids:
            up[node] = leaf[node]; continue
        inter = up[kids[0]].copy(); union = up[kids[0]].copy()
        for k in kids[1:]:
            inter &= up[k]; union |= up[k]
        if labels.get(node) is not None:
            own = np.array([bit[labels[node]]], dtype=np.int64)
            inter &= own; union |= own
        if inter[0] == 0:
            changes += 1
            up[node] = union
        else:
            up[node] = inter
    return pl.DataFrame({"clone_id": [tree.clone_id], "n_switches": [int(changes)],
                         "n_labelled": [sum(1 for n in leaf if labels.get(n) is not None)],
                         "n_nodes": [len(tree)], "n_states": [len(states)]},
                        schema={"clone_id": pl.String, "n_switches": pl.Int64,
                                "n_labelled": pl.Int64, "n_nodes": pl.Int64,
                                "n_states": pl.Int64})


# --------------------------------------------------------------------- family queries

def consensus(sequences) -> str:
    """Per-position consensus, with ties written as an IUPAC code rather than broken arbitrarily.

    A tie is a real property of the family -- two members, two bases, nothing to choose between
    them -- and resolving it by sort order produces a sequence no member has and no evidence
    supports. The IUPAC code keeps the ambiguity where a reader will see it.
    """
    seqs = list(sequences)
    if not seqs:
        raise ValueError("consensus of no sequences is undefined")
    m = _matrix(seqs)
    gaps = _all_gap(seqs)
    out = []
    for j, col in enumerate(m.T):
        counts = {}
        for v in col.tolist():
            ch = chr(v)
            if ch in "ACGT":
                counts[ch] = counts.get(ch, 0) + 1
        if gaps[j]:
            # Nobody has a base here. The consensus of no base is no base, not an unread one.
            out.append(seqs[0][j]); continue
        if not counts:
            out.append("N"); continue
        best = max(counts.values())
        winners = frozenset(c for c, n in counts.items() if n == best)
        out.append(_IUPAC.get(winners, "N"))
    return "".join(out)


def discriminating_positions(sequences, ids=None, *, alphabet: str = "ACGT") -> pl.DataFrame:
    """Positions where a family's members differ, and what each member has there.

    Long frame: ``position`` (1-based), ``node_id``, ``base``, ``n_distinct``. This is the
    question "could evidence covering this stretch tell these members apart", which has to be
    answerable **before** a downstream fit rather than after it -- two members differing only
    outside the covered region are one identity class however good the search is, and crediting
    them separately double-counts the same evidence.

    ``alphabet`` is the set of characters that count as a **call**. Anything outside it is
    absence rather than a state, so a position where one member is ambiguous and the rest agree
    does not separate anybody. Pass the amino-acid alphabet to ask the same question of
    translated sequences, which is what :func:`vdjtools.lineage.aqp.discriminating_residues`
    does -- a synonymous nucleotide difference separates no two proteins.
    """
    seqs = list(sequences)
    if ids is None:
        ids = [f"s{i}" for i in range(len(seqs))]
    if len(ids) != len(seqs):
        raise ValueError(f"{len(ids)} ids for {len(seqs)} sequences")
    empty = {"position": pl.Int64, "node_id": pl.String, "base": pl.String,
             "n_distinct": pl.Int64}
    if len(seqs) < 2:
        return pl.DataFrame(schema=empty)
    m = _matrix(seqs)
    rows_pos, rows_id, rows_base, rows_n = [], [], [], []
    for j in range(m.shape[1]):
        col = m[:, j]
        bases = {chr(v) for v in col.tolist()} & set(alphabet)
        if len(bases) < 2:
            continue
        for i, sid in enumerate(ids):
            rows_pos.append(j + 1); rows_id.append(sid)
            rows_base.append(chr(int(col[i]))); rows_n.append(len(bases))
    return pl.DataFrame({"position": rows_pos, "node_id": rows_id, "base": rows_base,
                         "n_distinct": rows_n}, schema=empty)


# --------------------------------------------------------------------- export

def _newick_label(name: str) -> str:
    return f"'{name}'" if any(c in name for c in " ,:;()[]'") else name


def to_newick(tree: LineageTree) -> str:
    """Newick with branch lengths in substitutions. Labels are quoted where the format needs it."""
    children = tree.children()
    lengths = {c: d for c, d in zip(tree.edges["child"], tree.edges["distance"])}

    def render(node: str) -> str:
        kids = children.get(node, ())
        inner = f"({','.join(render(k) for k in kids)})" if kids else ""
        suffix = f":{lengths[node]}" if node in lengths else ""
        return f"{inner}{_newick_label(node)}{suffix}"

    return render(tree.root) + ";"


def to_dot(tree: LineageTree, *, labels: dict[str, str] | None = None) -> str:
    """Graphviz DOT. Layout is Graphviz's job; this only states the graph."""
    out = [f'digraph "{tree.clone_id or "lineage"}" {{', "  rankdir=TB;",
           '  node [shape=circle, fontsize=9];']
    for node, observed in zip(tree.nodes["node_id"], tree.nodes["observed"]):
        shape = "doublecircle" if node == tree.root else ("circle" if observed else "diamond")
        extra = f', label="{labels[node]}"' if labels and node in labels else ""
        out.append(f'  "{node}" [shape={shape}{extra}];')
    for p, c, d in zip(tree.edges["parent"], tree.edges["child"], tree.edges["distance"]):
        out.append(f'  "{p}" -> "{c}" [label="{d}"];')
    out.append("}")
    return "\n".join(out)


# --------------------------------------------------------------------- cohort entry point

def family_trees(df: pl.DataFrame, *, clone_column: str = "clone_id",
                 sequence_column: str = "sequence_alignment",
                 germline_column: str = "germline_alignment",
                 id_column: str = "sequence_id", method: str = "mst",
                 min_size: int = 2) -> dict[str, LineageTree]:
    """One tree per clonal family in an AIRR frame.

    Families below ``min_size`` are skipped rather than returned as a root-and-one-leaf tree:
    a two-node tree carries no topology, and silently including them makes every per-tree
    summary a mixture of real trees and trivial ones. ``min_size=1`` keeps them.

    A family whose rows disagree about the germline is **refused by name**, not silently
    resolved: different germlines mean the rows were assigned to different rearrangements, so
    whatever is wrong upstream will not be fixed by picking one of them here.
    """
    for col in (clone_column, sequence_column, germline_column, id_column):
        if col not in df.columns:
            raise ValueError(f"missing column {col!r}; have {df.columns}")
    out: dict[str, LineageTree] = {}
    for (key,), group in df.group_by(clone_column, maintain_order=True):
        if group.height < min_size:
            continue
        germlines = set(group[germline_column].drop_nulls().to_list())
        if len(germlines) != 1:
            raise ValueError(
                f"clone {key!r} has {len(germlines)} distinct germline sequences; rows assigned "
                "to one family must share a germline, so this is an upstream assignment problem "
                "rather than something to resolve here")
        out[str(key)] = lineage_tree(group[sequence_column].to_list(), germlines.pop(),
                                     ids=group[id_column].to_list(), clone_id=str(key),
                                     method=method)
    return out


# --------------------------------------------------------------------- import

def from_newick(text: str, *, clone_id: str = "", root: str | None = None,
                sequences: dict[str, str] | None = None) -> LineageTree:
    """Read one Newick string into a :class:`LineageTree`.

    Written to read trees produced elsewhere, so that a topology from another method can be
    carried through the same switch-counting and export code as one built here. Unnamed internal
    nodes are given ``node<n>`` ids in the order they close, which is stable for a given string.

    ``root`` names which node to treat as the root when the string is unrooted or rooted
    somewhere else -- a published B-cell tree often carries the germline as an ordinary tip, and
    re-rooting on it is what makes it a lineage rather than a phylogeny. ``sequences`` fills the
    ``sequence`` column where known; nodes without one get ``None`` rather than a placeholder.
    """
    text = text.strip().rstrip(";").strip()
    if not text:
        raise ValueError("empty Newick string")
    pos = 0
    counter = [0]
    adj: dict[str, list[tuple[str, int]]] = {}

    def add(a: str, b: str, w: int) -> None:
        adj.setdefault(a, []).append((b, w))
        adj.setdefault(b, []).append((a, w))

    def read_name() -> tuple[str, int]:
        nonlocal pos
        if pos < len(text) and text[pos] == "'":
            end = text.index("'", pos + 1)
            name, pos = text[pos + 1:end], end + 1
        else:
            start = pos
            while pos < len(text) and text[pos] not in "(),:;":
                pos += 1
            name = text[start:pos]
        length = 0
        if pos < len(text) and text[pos] == ":":
            pos += 1
            start = pos
            while pos < len(text) and (text[pos].isdigit() or text[pos] in ".eE+-"):
                pos += 1
            length = int(round(float(text[start:pos] or 0)))
        return name, length

    def parse() -> tuple[str, int]:
        nonlocal pos
        if pos < len(text) and text[pos] == "(":
            pos += 1
            kids = []
            while True:
                kids.append(parse())
                if pos >= len(text):
                    raise ValueError("unbalanced Newick: ran out of input inside a clade")
                if text[pos] == ",":
                    pos += 1
                    continue
                if text[pos] == ")":
                    pos += 1
                    break
                raise ValueError(f"unexpected {text[pos]!r} at position {pos} in Newick")
            name, length = read_name()
            if not name:
                counter[0] += 1
                name = f"node{counter[0]}"
            adj.setdefault(name, [])
            for kid, kid_len in kids:
                add(name, kid, kid_len)
            return name, length
        name, length = read_name()
        if not name:
            raise ValueError(f"unnamed tip at position {pos} in Newick")
        adj.setdefault(name, [])
        return name, length

    top, _ = parse()
    if pos != len(text):
        raise ValueError(f"trailing {text[pos:]!r} after the tree")
    start = root if root is not None else top
    if start not in adj:
        raise ValueError(f"root {start!r} is not a node of this tree; have {sorted(adj)[:8]}...")

    labels, index = [], {}
    for name in adj:
        index[name] = len(labels); labels.append(name)
    edges = []
    done = set()
    for a, pairs in adj.items():
        for b, w in pairs:
            key = frozenset((a, b))
            if key not in done:
                done.add(key); edges.append((index[a], index[b], w))
    oriented = _orient(len(labels), edges, index[start])
    seen = {index[start]} | {c for _, c, _ in oriented}
    if len(seen) != len(labels):
        raise ValueError("Newick string is not connected")
    ordered = [start] + [labels[c] for _, c, _ in oriented]
    remap = {name: i for i, name in enumerate(ordered)}
    oriented = sorted((remap[labels[p]], remap[labels[c]], w) for p, c, w in oriented)
    seqs = sequences or {}
    return _assemble([seqs.get(n) for n in ordered], ordered, oriented, clone_id, "newick",
                     observed=[n in seqs for n in ordered])
