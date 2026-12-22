"""vdjtools.model — native V(D)J recombination model: Pgen, generation, EM inference.

A model is a directory of tidy polars marginal tables + a ``manifest.json`` declaring the
recombination Bayes net (:mod:`~vdjtools.model.events`). Bootstrap models are imported from
OLGA's format with :func:`from_olga`; native models round-trip through :func:`save_model` /
:func:`load_model` with no OLGA dependency.
"""
from . import analyze, check, score
from .boundary import germline_boundary
from .bundled import list_bundled, load_bundled
from .check import check_model
from .collapse import collapse_alleles
from .events import Event, EventKind
from .junction import JUNCTION_COLUMNS, annotate_junctions
from .io import (
    from_arda,
    from_germline,
    from_olga,
    load_model,
    marginals_frame,
    save_model,
    set_marginals,
)
from .generate import generate, prepare_generation
from .model import Model
from .native import codon_origin_posterior_batch, n_region_posterior_batch, best_aa_scenarios, best_aa_scenarios_batch, gene_to_allele, pgen_aa, pgen_aa_batch
from .reference import (
    cut_segment,
    load_germline,
    read_germline_fasta,
    reconcile_olga,
    reverse_complement,
    translate,
    validate_germline,
)
from .rescale import rescale_usage
from .selection import (ALICE_TRB_SELECTION_Q, selection_mass, fit_selection_factor,
                        selection_factor, selection_reference, fit_selection_profile,
                        selection_profile_factors, load_selection_profile, selection_pgen_aa_batch)
from .schema import Manifest
from .stitch import stitch_contig, stitch_frame
from .viterbi import Scenario, best_scenario, infer_nt, infer_nt_batch
from .weighted import (
    BASES,
    pgen_weighted,
    pgen_weighted_batch,
    substitution_weights,
)

__all__ = [
    "BASES",
    "pgen_weighted",
    "pgen_weighted_batch",
    "substitution_weights",
    "ALICE_TRB_SELECTION_Q",
    "selection_mass",
    "selection_factor",
    "selection_reference",
    "fit_selection_profile",
    "selection_profile_factors",
    "load_selection_profile",
    "selection_pgen_aa_batch",
    "fit_selection_factor",
    "analyze",
    "check",
    "score",
    "check_model",
    "marginals_frame",
    "set_marginals",
    "Event",
    "EventKind",
    "Manifest",
    "Model",
    "germline_boundary",
    "from_olga",
    "from_arda",
    "from_germline",
    "read_germline_fasta",
    "validate_germline",
    "load_model",
    "save_model",
    "load_bundled",
    "list_bundled",
    "collapse_alleles",
    "annotate_junctions",
    "JUNCTION_COLUMNS",
    "rescale_usage",
    "load_germline",
    "cut_segment",
    "reconcile_olga",
    "reverse_complement",
    "translate",
    "stitch_contig",
    "stitch_frame",
    "Scenario",
    "best_scenario",
    "infer_nt",
    "infer_nt_batch",
    "best_aa_scenarios",
    "best_aa_scenarios_batch",
    "n_region_posterior_batch",
    "codon_origin_posterior_batch",
    "gene_to_allele",
    "pgen_aa",
    "generate",
    "prepare_generation",
    "pgen_aa_batch",
]
