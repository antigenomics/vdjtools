"""Compartment occupancy, position in the tree, and persistence across ordered samples.

Three questions a tumour-and-blood or longitudinal lineage asks, and the line between them:

**Which compartments does this family occupy?** :func:`compartment_summary`, with the
availability of each compartment stated per row. *Not detected in a compartment that was
sampled* and *a compartment that was never sampled* are different facts about the world and
they are different values in the ``status`` column -- not a difference a reader is expected to
reconstruct from a figure legend or from which rows happen to be absent. The counts and the
occupancy fraction are **null** rather than 0 wherever availability is not established, because
a zero there is a measurement nobody made.

**Where in the tree does each compartment sit?** Reported as the depths its nodes occupy
(``min_depth`` is how close to the germline it reaches) and as tip-versus-internal counts.
These are quantities. Whether a compartment near the trunk is the *origin* of the lineage is an
interpretation, and a cross-sectional tree cannot carry it: ancestry is not geography, and an
unsampled compartment leaves no node at all. Nothing here returns a direction, an elapsed time
or a migration, and that is a refusal rather than an omission.

**Does it persist across samples?** :func:`persistence`, which requires the sample ordering as
an explicit argument. One timepoint cannot establish persistence, so with fewer than two the
rows carry ``not_identifiable_from_design`` rather than a plausible number; a label outside the
declared order is refused by name rather than dropped.

A node that several observations collapse onto belongs to **every** compartment those
observations came from. Resolving it to one label would delete the shared-sequence signal, which
in tumour-blood work is the quantity of interest; :func:`~vdjtools.lineage.trees.node_labels`
makes the opposite choice on purpose, because parsimony wants one state per node and this does
not.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import polars as pl

from .trees import LineageTree, node_observations

#: What a (clone, compartment) row can say about itself.
OCCUPANCY_STATUS = (
    "observed",              # at least one observation of this clone carries it
    "not_detected",          # the compartment was sampled for this clone and nothing came back
    "not_sampled",           # it was not sampled here: an absence of looking, not of signal
    "availability_unknown",  # no sampling design was declared, so neither of the two above
)

#: What a persistence row can say about itself. ``ok`` is the only one carrying a trajectory.
PERSISTENCE_STATUS = (
    "ok",
    "unlabelled",                     # no observation of this family carried a timepoint
    "not_identifiable_from_design",   # fewer than two ordered samples: nothing to span
)

_SUMMARY_SCHEMA = {
    "clone_id": pl.String, "compartment": pl.String, "status": pl.String,
    "n_observations": pl.Int64, "n_nodes": pl.Int64, "n_tip_nodes": pl.Int64,
    "n_internal_nodes": pl.Int64, "n_shared_nodes": pl.Int64, "occupancy": pl.Float64,
    "min_depth": pl.Int64, "max_depth": pl.Int64, "mean_depth": pl.Float64,
    "min_distance_from_root": pl.Int64,
    "n_labelled": pl.Int64, "n_nodes_total": pl.Int64,
}

_PERSISTENCE_SCHEMA = {
    "clone_id": pl.String, "status": pl.String, "n_labelled": pl.Int64,
    "n_timepoints_sampled": pl.Int64, "n_timepoints_occupied": pl.Int64,
    "first_timepoint": pl.String, "last_timepoint": pl.String,
    "first_ordinal": pl.Int64, "last_ordinal": pl.Int64,
    "span": pl.Int64, "contiguous": pl.Boolean,
}


def _as_trees(trees) -> list[LineageTree]:
    if isinstance(trees, LineageTree):
        return [trees]
    if isinstance(trees, Mapping):
        return list(trees.values())
    return list(trees)


def _tips(tree: LineageTree) -> set[str]:
    return set(tree.nodes["node_id"].to_list()) - set(tree.edges["parent"].to_list())


def compartment_summary(trees, labels: Mapping[str, str], *,
                        compartments: Sequence[str] | None = None,
                        sampled: Mapping[str, Iterable[str]] | None = None) -> pl.DataFrame:
    """Per-family occupancy of each compartment, with its availability and its depth in the tree.

    ``labels`` maps an **observation** id -- a ``sequence_id``, the ids that appear inside a
    node's pipe-joined name -- to its compartment. An observation with no entry is unlabelled
    and enters no denominator.

    ``compartments`` declares the compartments the design sampled. Declaring them is what turns
    an absence into ``not_detected``: left out, the universe is whatever was observed somewhere
    in ``trees`` and an absence is ``availability_unknown``, because nothing in the data says
    whether that compartment was looked for in this family's donor. ``sampled`` refines the
    declaration per clone, for a cohort where donors were not all sampled alike; a clone it does
    not mention is refused rather than assumed.

    ``n_nodes`` counts nodes carrying the compartment, and a node that several observations from
    different compartments collapsed onto is counted under each of them -- it is one sequence
    seen in two places, which is the observation, not a conflict to resolve. ``n_shared_nodes``
    is how many of those there are.

    The depth columns say where in the tree the compartment sits: ``min_depth`` is its closest
    approach to the germline in edges, ``min_distance_from_root`` the same in nucleotides. They
    describe the topology. They do not establish which compartment the lineage started in, and
    no column here does.
    """
    group = list(_as_trees(trees))
    labels = dict(labels)
    observed_everywhere = sorted({v for v in labels.values() if v is not None})
    universe = list(compartments) if compartments is not None else observed_everywhere
    if len(set(universe)) != len(universe):
        raise ValueError(f"compartments repeats a value: {universe}")

    rows: list[dict] = []
    for tree in group:
        tips = _tips(tree)
        depth = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["depth"].to_list()))
        dist = dict(zip(tree.nodes["node_id"].to_list(),
                        tree.nodes["distance_from_root"].to_list()))
        # node -> the set of compartments its observations came from.
        per_node: dict[str, set[str]] = {}
        n_labelled = 0
        counts: dict[str, int] = {}
        for node in tree.nodes["node_id"].to_list():
            seen = set()
            for obs in node_observations(node):
                value = labels.get(obs)
                if value is None:
                    continue
                seen.add(value)
                n_labelled += 1
                counts[value] = counts.get(value, 0) + 1
            if seen:
                per_node[node] = seen
        unknown = set(counts) - set(universe)
        if unknown:
            raise ValueError(
                f"clone {tree.clone_id!r} carries compartment(s) {sorted(unknown)} that the "
                f"declared set {sorted(universe)} does not list; a compartment that was "
                "observed cannot be outside the design")

        if sampled is not None:
            if tree.clone_id not in sampled:
                raise ValueError(
                    f"clone {tree.clone_id!r} is not in `sampled`; a clone with no declared "
                    "availability would silently become 'not sampled' in every compartment")
            here = set(sampled[tree.clone_id])
        elif compartments is not None:
            here = set(universe)
        else:
            here = set(counts)

        for comp in universe:
            nodes = [n for n, s in per_node.items() if comp in s]
            if nodes:
                status = "observed"
            elif comp in here:
                status = "not_detected"
            elif sampled is not None or compartments is not None:
                status = "not_sampled"
            else:
                status = "availability_unknown"
            measured = status in ("observed", "not_detected")
            depths = [depth[n] for n in nodes]
            rows.append({
                "clone_id": tree.clone_id, "compartment": comp, "status": status,
                "n_observations": counts.get(comp, 0) if measured else None,
                "n_nodes": len(nodes) if measured else None,
                "n_tip_nodes": sum(1 for n in nodes if n in tips) if measured else None,
                "n_internal_nodes": sum(1 for n in nodes if n not in tips) if measured else None,
                "n_shared_nodes": sum(1 for n in nodes if len(per_node[n]) > 1)
                                  if measured else None,
                "occupancy": (counts.get(comp, 0) / n_labelled
                              if measured and n_labelled else None),
                "min_depth": min(depths) if depths else None,
                "max_depth": max(depths) if depths else None,
                "mean_depth": sum(depths) / len(depths) if depths else None,
                "min_distance_from_root": min(dist[n] for n in nodes) if nodes else None,
                "n_labelled": n_labelled, "n_nodes_total": len(tree),
            })
    return pl.DataFrame(rows, schema=_SUMMARY_SCHEMA)


def persistence(trees, labels: Mapping[str, str], *, order: Sequence[str]) -> pl.DataFrame:
    """Which ordered samples each family spans, given the ordering explicitly.

    ``order`` is the sampled timepoints in sampling order and has no default, because the
    ordering is a property of the study design and cannot be read off the data: timepoint names
    sort alphabetically, not chronologically, and inferring an order from them is how a
    trajectory gets reported backwards. A label outside ``order`` raises rather than being
    dropped, since dropping it would shorten a span silently.

    With fewer than two timepoints every row carries ``not_identifiable_from_design`` and the
    trajectory columns are null. ``span`` is the number of ordered samples between the first and
    last occupied one inclusive, and ``contiguous`` says whether every sample in that span was
    occupied -- a family absent from the middle sample is a real pattern, and a span alone hides
    it.

    Nothing here is a rate, a direction or an elapsed time. Ordered samples establish that a
    family was present at two times; they do not say what happened in between, and read weight
    is not cell count on either date.
    """
    group = list(_as_trees(trees))
    order = list(order)
    if len(set(order)) != len(order):
        raise ValueError(f"order repeats a timepoint: {order}")
    labels = dict(labels)
    rank = {t: i for i, t in enumerate(order)}
    unknown = sorted({v for v in labels.values() if v is not None and v not in rank})
    if unknown:
        raise ValueError(
            f"timepoint(s) {unknown} are not in the declared order {order}; an observation at an "
            "undeclared time would shorten every span it falls outside")

    rows: list[dict] = []
    for tree in group:
        seen: set[str] = set()
        n_labelled = 0
        for node in tree.nodes["node_id"].to_list():
            for obs in node_observations(node):
                value = labels.get(obs)
                if value is None:
                    continue
                seen.add(value)
                n_labelled += 1
        ordinals = sorted(rank[t] for t in seen)
        if len(order) < 2:
            status = "not_identifiable_from_design"
        elif not ordinals:
            status = "unlabelled"
        else:
            status = "ok"
        ok = status == "ok"
        rows.append({
            "clone_id": tree.clone_id, "status": status, "n_labelled": n_labelled,
            "n_timepoints_sampled": len(order),
            "n_timepoints_occupied": len(ordinals) if ok else None,
            "first_timepoint": order[ordinals[0]] if ok else None,
            "last_timepoint": order[ordinals[-1]] if ok else None,
            "first_ordinal": ordinals[0] if ok else None,
            "last_ordinal": ordinals[-1] if ok else None,
            "span": ordinals[-1] - ordinals[0] + 1 if ok else None,
            "contiguous": len(ordinals) == ordinals[-1] - ordinals[0] + 1 if ok else None,
        })
    return pl.DataFrame(rows, schema=_PERSISTENCE_SCHEMA)
