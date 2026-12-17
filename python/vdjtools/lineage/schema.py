"""The lossless B-cell lineage schema: tables, statuses and the manifest.

Every other module in :mod:`vdjtools.lineage` reads and writes the tables defined here. The
schema exists to make three distinctions impossible to lose, because each of them has been
observed to vanish silently in repertoire pipelines:

**Missing is not zero.** A sequence whose aligner reported no germline has *no* mutation count;
it does not have a count of 0. Every table therefore carries a :data:`STATUSES` value rather than
relying on a null to mean something, and a reader can tell "not measured" from "measured as none"
without knowing how the table was produced.

**A weight is not a cell count.** Reads, UMIs and cells are three different denominators and a
B-cell family's read weight is emphatically not a count of cells. They are three columns
(:data:`WEIGHT_COLUMNS`) and nothing in this subpackage collapses them into one.

**An inferred state is not an observation.** Once trees exist, an ancestral node carries a
reconstructed sequence and no isotype, no count and no cell. ``state_source`` on the node table
says which it is, and :mod:`vdjtools.lineage.tree` never writes an observed field onto an
inferred node.

The tables are flat: one row per record, one fact per column, no nested cells. A combined cell
cannot be sorted, joined or summed, and these tables exist to be joined.
"""
from __future__ import annotations

#: Per-sequence identity and provenance. One row per input record, never collapsed.
SEQUENCE_COLUMNS = (
    "sequence_id", "donor_id", "sample_id", "compartment", "timepoint", "locus",
    "v_call", "d_call", "j_call", "c_call", "c_class",
    "productive", "stop_codon", "vj_in_frame", "status",
)

#: The three weights, kept apart on purpose. Reads are molecules at best; cells are cells.
WEIGHT_COLUMNS = ("duplicate_count", "umi_count", "cell_count")

#: Aligned sequence state. Held raw -- see :mod:`vdjtools.lineage.read` on why these are never
#: passed through the canonical ambiguity normalisation.
ALIGNMENT_COLUMNS = ("sequence_alignment", "germline_alignment")

#: One row per observed substitution.
MUTATION_COLUMNS = (
    "sequence_id", "position", "region", "germline_base", "observed_base",
    "codon_index", "codon_position", "codon_n_mutations", "rs_class", "context_5mer",
)

#: One row per *callable* position, which is the denominator every rate here divides by.
OPPORTUNITY_COLUMNS = (
    "sequence_id", "position", "region", "germline_base", "callable", "mask_reason",
)

#: One row per inferred clonal family.
FAMILY_COLUMNS = (
    "family_id", "donor_id", "locus", "v_gene", "j_gene", "junction_length",
    "n_sequences", "n_unique", "n_samples", "method", "status",
)

#: One row per (family, sequence). Membership is reversible: no observation is deleted by
#: collapsing, only pointed at a node.
MEMBER_COLUMNS = ("family_id", "sequence_id", "node_id", *WEIGHT_COLUMNS)

#: Every status a row can carry. Each is a distinct outcome, and the point of the enum is that
#: a consumer cannot conflate two of them by accident.
STATUSES = (
    "ok",                    # measured, nothing withheld
    "missing_germline",      # no germline to compare against: not a count of zero
    "missing_alignment",     # no aligned sequence
    "ambiguous_allele",      # the call is a tie list; the germline is not determined
    "no_genotype",           # no donor genotype was supplied (see lineage.read)
    "singleton",             # a family of one: real, and not a failure
    "below_size_floor",      # excluded by an explicitly requested floor
    "filtered_by_backend",   # an external tool dropped it, and said so
    "backend_failed",        # an external tool was asked and did not answer
    "unsupported_locus",
    "not_attempted",         # never reached this stage; distinct from every failure above
)

#: Why a position is not callable. ``None`` means it is.
MASK_REASONS = (
    "germline_gap",          # germline has a gap or placeholder here
    "germline_ambiguous",    # germline base is not an unambiguous ACGT
    "not_covered",           # the read does not reach this position
    "observed_ambiguous",    # the read called an IUPAC ambiguity: uncertainty, not a base
    "junction_internal",     # inside the junction, where neither germline templates cleanly
    "excluded_region",       # outside the region mask in force
)

#: Unambiguous nucleotides. Anything else in an aligned string is uncertainty or structure.
UNAMBIGUOUS = frozenset("ACGT")

#: Characters that mean "no base here" rather than "a base we could not read".
GAP_CHARACTERS = frozenset(".-")


def manifest(**fields) -> dict:
    """Build a provenance manifest, filling the keys this subpackage always records.

    A key that was not supplied is present with ``None`` rather than absent: a reader must be
    able to tell "this run recorded no genotype" from "this manifest predates the genotype
    field", and only an explicit key does that.

    The germline entry is a *fingerprint*, never a version string. A declared model version
    cannot see a germline repair -- the same lesson the signature corpora already record, where
    a patch release invalidated every corpus while a germline fix changed the pools without
    moving any version at all.
    """
    base = {
        "vdjtools_version": None, "arda_version": None, "germline_fingerprint": None,
        "genotype_source": None, "genotype_digest": None,
        "region_convention": None, "mask_policy": None, "mutation_source": None,
        "backend": None, "backend_version": None, "backend_parameters": None,
        "input_digest": None, "seed": None,
    }
    unknown = set(fields) - set(base)
    if unknown:
        raise ValueError(f"unknown manifest field(s): {sorted(unknown)}")
    base.update(fields)
    return base
