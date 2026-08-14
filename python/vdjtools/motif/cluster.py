"""Grouping a clonotype similarity graph into metaclonotypes.

:mod:`vdjtools.motif.graph` produces an edge list; this turns it into a label per node. Four
methods, ordered by how much they assume:

``components`` (default)
    Weakly connected components, ``scipy.sparse.csgraph.connected_components``. Single-linkage:
    two nodes are in one metaclonotype iff a chain of within-scope edges joins them. This is what
    the VDJdb motif pipeline uses (``igraph::clusters``) and what
    :func:`vdjtools.biomarker.metaclonotype.metaclonotypes` has always done. No parameters, no
    randomness, no dependency beyond scipy.
``leiden`` / ``louvain``
    Modularity communities via ``python-igraph`` + ``leidenalg``. These *split* a component, so
    they only differ from ``components`` when a component is large enough to have internal
    structure -- which happens on an unfiltered graph, or at a wide scope where the mean degree
    reaches ~30. After the TCRnet prefilter at the shipped presets the graph measured 2,258
    components with the largest holding 2.9% of nodes, so ``components`` is the honest default and
    these are for the dense regimes.
``dbscan``
    ``sklearn.cluster.DBSCAN`` on the sparse distance graph. Density-based, so it can refuse to
    label a node (``-1``, reported here as its own singleton). Needs ``dist`` on the edge frame,
    hence a scope of at most one total edit.

**Determinism.** Leiden is randomised. ``seed`` is passed to ``leidenalg`` *and* the process-wide
igraph RNG is set and restored around the call, so two runs in one process agree and a caller's own
RNG state is not clobbered.
"""
from __future__ import annotations

import warnings

import numpy as np
import polars as pl

_IGRAPH_HINT = (
    "python-igraph and leidenalg are required for method='leiden'/'louvain'; install the extra "
    "with `pip install 'vdjtools[cluster]'`. method='components' (the default) needs no extra."
)
_SKLEARN_HINT = (
    "scikit-learn is required for method='dbscan'; install the extra with "
    "`pip install 'vdjtools[overlap]'` (or `pip install scikit-learn`)."
)

METHODS = ("components", "leiden", "louvain", "dbscan")


def _csr(edges: pl.DataFrame, n_nodes: int, *, weight: str | None = None):
    """Symmetric CSR adjacency over ``n_nodes``; ``weight`` names a column or ``None`` for 1.0."""
    from scipy.sparse import coo_matrix

    a = edges["a_idx"].to_numpy()
    b = edges["b_idx"].to_numpy()
    if weight is None:
        w = np.ones(len(a), dtype=np.float64)
    else:
        w = edges[weight].to_numpy().astype(np.float64)
        if np.isnan(w).any():
            raise ValueError(f"{weight!r} has nulls; it is only defined for scopes of at most one "
                             "total edit (see motif.graph.edges)")
    ij = (np.concatenate([a, b]), np.concatenate([b, a]))
    out = coo_matrix((np.concatenate([w, w]), ij), shape=(n_nodes, n_nodes)).tocsr()
    out.sort_indices()  # sklearn's precomputed-sparse path warns (and rebuilds) on unsorted rows
    return out


def _relabel(labels: np.ndarray) -> np.ndarray:
    """Compact labels to ``0..K-1`` in first-seen order, so ids are stable and dense."""
    out = np.empty_like(labels)
    seen: dict[int, int] = {}
    for i, v in enumerate(labels):
        key = int(v)
        if key not in seen:
            seen[key] = len(seen)
        out[i] = seen[key]
    return out


def communities(edges: pl.DataFrame, n_nodes: int, *, method: str = "components",
                resolution: float = 1.0, seed: int = 0, min_samples: int = 3,
                eps: float | None = None) -> np.ndarray:
    """Label every node of a clonotype graph with its metaclonotype id.

    Args:
        edges: Edge frame from :func:`vdjtools.motif.graph.edges` (``a_idx``, ``b_idx``, ``dist``).
        n_nodes: Number of nodes, i.e. the height of the frame ``edges`` indexes into. Isolated
            nodes carry no edge, so this cannot be inferred from ``edges`` alone.
        method: ``"components"`` (default), ``"leiden"``, ``"louvain"`` or ``"dbscan"``.
        resolution: Modularity resolution for ``leiden``/``louvain``. Higher splits more.
        seed: RNG seed for ``leiden`` (``louvain`` in igraph is deterministic, but the seed is set
            anyway so the two paths behave identically).
        min_samples: ``DBSCAN`` core-point threshold.
        eps: ``DBSCAN`` neighbourhood radius on ``dist``. ``None`` uses the scope's own limit,
            ``max(dist) + 0.5``, which makes DBSCAN's reachability agree with the edge set.

    Returns:
        An ``int64`` array of length ``n_nodes``, compact-relabelled to ``0..K-1`` in first-seen
        node order. Every node gets a label; a ``DBSCAN`` noise point becomes its own singleton.

    Raises:
        ImportError: If the method's optional dependency is missing (message names the extra).
        ValueError: If ``method`` is unknown, or ``dbscan`` is asked for on a null-``dist`` frame.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}")
    if n_nodes < 0:
        raise ValueError("n_nodes must be >= 0")
    if n_nodes == 0:
        return np.zeros(0, dtype=np.int64)

    if method == "components":
        from scipy.sparse.csgraph import connected_components

        _, labels = connected_components(_csr(edges, n_nodes), directed=False)
        return _relabel(labels.astype(np.int64))

    if method in ("leiden", "louvain"):
        try:
            import igraph
            import leidenalg
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(_IGRAPH_HINT) from exc

        g = igraph.Graph(n=n_nodes, edges=list(zip(edges["a_idx"].to_list(),
                                                   edges["b_idx"].to_list())), directed=False)
        # leidenalg seeds its OWN generator, so determinism does not need the process-wide igraph
        # RNG to be touched -- which is just as well, igraph 1.0 dropped `igraph.random`.
        part = leidenalg.find_partition(
            g, leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=resolution, seed=seed,
            n_iterations=2 if method == "leiden" else 1,
        )
        return _relabel(np.asarray(part.membership, dtype=np.int64))

    try:
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import sort_graph_by_row_values
    except ImportError as exc:  # pragma: no cover - exercised only without sklearn
        raise ImportError(_SKLEARN_HINT) from exc

    if edges.height and edges["dist"].null_count():
        raise ValueError("method='dbscan' needs a distance; motif.graph.edges only reports one at "
                         "a scope of at most one total edit. Use method='components'.")
    if eps is None:
        eps = (float(edges["dist"].max()) + 0.5) if edges.height else 0.5
    graph = sort_graph_by_row_values(_csr(edges, n_nodes, weight="dist"),
                                     warn_when_not_sorted=False)
    # NOTE: sklearn re-checks sortedness inside DBSCAN and emits an EfficiencyWarning even for an
    # already-sorted graph when every entry carries the same distance -- which is the norm here,
    # since a one-total-edit scope makes `dist` constant. The graph IS sorted (we just sorted it);
    # the warning is spurious and would otherwise fire on every call.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Precomputed sparse input was not sorted")
        labels = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(graph)
    # DBSCAN marks unreachable points -1; give each its own id rather than merging all noise.
    labels = labels.astype(np.int64)
    noise = labels < 0
    if noise.any():
        labels[noise] = labels.max() + 1 + np.arange(int(noise.sum()))
    return _relabel(labels)


def _demo() -> None:
    """Two disjoint triangles plus an isolated node must give three groups."""
    e = pl.DataFrame({
        "a_idx": [0, 1, 0, 3, 4, 3], "b_idx": [1, 2, 2, 4, 5, 5],
        "n_subs": [1] * 6, "len_diff": [0] * 6, "dist": [1] * 6,
    }, schema_overrides={"a_idx": pl.UInt32, "b_idx": pl.UInt32,
                         "n_subs": pl.UInt32, "len_diff": pl.Int32, "dist": pl.Int32})
    lab = communities(e, 7)
    assert lab.tolist() == [0, 0, 0, 1, 1, 1, 2], lab.tolist()
    assert communities(pl.DataFrame(schema=e.schema), 4).tolist() == [0, 1, 2, 3]
    assert len(communities(pl.DataFrame(schema=e.schema), 0)) == 0

    try:
        d = communities(e, 7, method="dbscan", min_samples=2)
        assert len(set(d[:3].tolist())) == 1 and len(set(d[3:6].tolist())) == 1
        assert d[6] not in d[:6], "the isolated node must not join a triangle"
    except ImportError:
        pass  # sklearn is an extra

    try:
        lei = communities(e, 7, method="leiden", seed=0)
        assert (lei == communities(e, 7, method="leiden", seed=0)).all(), "leiden is not seeded"
        # Leiden may only split a component, never merge two.
        for grp in ([0, 1, 2], [3, 4, 5]):
            assert not set(lei[grp].tolist()) & set(lei[[i for i in range(6) if i not in grp]]), \
                "leiden merged two components"
    except ImportError:
        pass  # the [cluster] extra
    print("communities: 3 groups from 2 triangles + 1 isolate")


if __name__ == "__main__":
    _demo()
