"""B-cell lineage, somatic hypermutation and selection.

Eager within the subpackage, lazy outside it: ``import vdjtools`` still pulls nothing from here,
and importing ``vdjtools.lineage`` costs polars and numpy only. This mirrors
:mod:`vdjtools.model`; a module-level ``__getattr__`` was tried and removed, because a submodule
named ``profile`` beside a function named ``profile`` makes ``from . import profile`` recurse
through the package's own attribute hook. The module is :mod:`~vdjtools.lineage.mutations`,
named for what it emits, and the collision cannot recur.

The entry points land in dependency order -- mutation profiles first, because they need no
clonal family, no tree and no external backend, and two of the three analyses this subsystem
exists for never build a tree at all.
"""
from __future__ import annotations

from .aqp import (AA_ALPHABET, CANDIDATE_SOURCES, CONTRACT_COLUMNS, JUNCTION_START,
                  REGION_IDS, candidates, discriminating_residues)
from .codon import (CodonFit, codon_rate_matrix, codon_selection, fit_codon_model,
                    omega_interval, sense_codons)
from .compartment import (OCCUPANCY_STATUS, PERSISTENCE_STATUS,
                          compartment_summary, persistence)
from .export import (PALETTE, STATE_SOURCES, UNKNOWN_COLOUR, collapse_subtrees, edge_table,
                     membership, node_annotations, node_table, render, to_graphviz)
from .families import (clone_germline, AUTO_BOUNDS, AUTO_OFFSET, DEFAULT_THRESHOLD, auto_threshold,
                       clonal_families, distance_to_nearest, gene_of, mutation_frequency)
from .mutations import (IMGT_V_LENGTH, IMGT_V_REGIONS, branch_profile, profile,
                        profile_summary, region_map)
from .read import (GENOTYPE_STATUS, genotype_digest, load_genotype,
                   restrict_genotype,
                   GENOTYPE_FREQUENCY, GENOTYPE_MIN_OBSERVATIONS, REQUIRED_COLUMNS,
                   alignment_report, apply_genotype_mask, genotype_candidates,
                   read_lineage)
from .schema import MASK_REASONS, STATUSES, manifest
from .selection import expected_replacement, selection
from .spectrum import (OPPORTUNITY_CONVENTION, ROOTS, branch_events, clone_opportunities,
                       mrca_sequences, site_spectrum, spectrum_bins, spectrum_selection)
from .targeting import (MOTIFS, TargetingModel, fit_targeting, load_targeting, motif_contexts,
                        motif_enrichment, targeting_weights)
from .trees import (ROOT, LineageTree, ancestral, consensus, discriminating_positions,
                    family_trees, from_newick, lineage_tree, node_labels, node_observations,
                    switch_count, to_dot, to_newick)

from .imgt import imgt_positions, to_imgt
from .likelihood import (DEFAULT_ALPHA, clonal_log_lr, estimate_kappa, junction_log_lr,
                         lr_families, lr_pairs,
                         markov_threshold, screen_limits, sequence_distances, templated_log_lr,
                         templated_log_lr_pairs)

__all__ = ["branch_profile", "clonal_log_lr", "junction_log_lr", "lr_families", "lr_pairs",
           "markov_threshold", "DEFAULT_ALPHA", "templated_log_lr", "templated_log_lr_pairs",
           "sequence_distances", "estimate_kappa", "screen_limits", "imgt_positions", "to_imgt",
    "profile", "profile_summary", "region_map", "IMGT_V_REGIONS", "IMGT_V_LENGTH",
           "STATUSES", "MASK_REASONS", "manifest",
           "TargetingModel", "fit_targeting", "load_targeting", "targeting_weights",
           "motif_enrichment", "motif_contexts", "MOTIFS",
           "selection", "expected_replacement",
           "site_spectrum", "spectrum_bins", "mrca_sequences", "branch_events", "ROOTS",
           "clone_opportunities", "spectrum_selection", "OPPORTUNITY_CONVENTION",
           "clonal_families", "clone_germline", "distance_to_nearest", "gene_of", "DEFAULT_THRESHOLD",
           "auto_threshold", "mutation_frequency", "AUTO_OFFSET", "AUTO_BOUNDS",
           "LineageTree", "lineage_tree", "family_trees", "ancestral", "switch_count",
           "consensus", "discriminating_positions", "to_newick", "to_dot", "from_newick", "ROOT",
           "node_labels", "node_observations",
           "membership", "node_table", "edge_table", "node_annotations",
           "collapse_subtrees", "to_graphviz", "render", "STATE_SOURCES", "PALETTE",
           "UNKNOWN_COLOUR",
           "candidates", "discriminating_residues", "CANDIDATE_SOURCES", "REGION_IDS",
           "CONTRACT_COLUMNS", "JUNCTION_START", "AA_ALPHABET",
           "compartment_summary", "persistence", "OCCUPANCY_STATUS",
           "PERSISTENCE_STATUS",
           "read_lineage", "genotype_candidates", "apply_genotype_mask",
           "load_genotype", "restrict_genotype", "genotype_digest",
           "GENOTYPE_STATUS",
           "alignment_report", "REQUIRED_COLUMNS", "GENOTYPE_FREQUENCY",
           "GENOTYPE_MIN_OBSERVATIONS",
           "fit_codon_model", "codon_selection", "omega_interval", "CodonFit",
           "codon_rate_matrix", "sense_codons",
]
