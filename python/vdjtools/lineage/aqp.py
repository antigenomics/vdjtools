"""Antibody candidates for proteomic identification, in the candidate-table contract.

`vdjaqp <https://github.com/antigenomics/vdjaqp>`_ links LC-MS/MS antibody peptides to
repertoire candidates, competing shared peptide observations across them. Its candidates are
independent sequences, and two facts about B cells make that the wrong unit in two different
directions.

**A clonal family is an identifiability class.** Tryptic peptides cover part of V, so two members
of one family that differ only outside the covered peptides cannot be told apart by the evidence,
however good the search is. Competing them divides one observation between hypotheses the data
cannot separate. :func:`discriminating_residues` answers which residues *could* separate them, in
the amino-acid coordinates a peptide actually spans -- and it answers it in amino acids on
purpose: **a synonymous nucleotide difference discriminates nothing at the peptide level**, so a
nucleotide-level answer (:func:`vdjtools.lineage.discriminating_positions`) overstates what the
evidence can resolve.

**The secreted antibody need not be in the repertoire.** A plasma cell may be absent from the
sampled compartment, so the sequence explaining a spectrum can be an unobserved member of an
observed lineage. :func:`candidates` emits those too -- reconstructed ancestors and the family
consensus -- and marks each one, because an inferred ancestor is a hypothesis and crediting
peptide evidence to it as though it were observed is a different claim entirely.

What this module refuses to do, and why each refusal is deliberate:

- **No abundance.** Reads, UMIs and cells are not protein abundance, and no count of any kind
  crosses into the candidate table -- not even the number of records that collapsed onto a node,
  which reads like a weight the moment it sits beside a scored candidate.
  :func:`vdjtools.lineage.membership` is where weights live, joinable on ``node_id``.
- **No germline fill.** An unobserved residue stays unobserved. A reconstructed state that
  parsimony could not decide translates to ``X``, which the scorer's alphabet skips rather than
  guesses, and never to the germline's residue.
- **No constant stub.** A candidate carries V through J and stops. Appending a CH1 prefix would
  invent sequence, so no residue is ever labelled ``constant`` and the isotype-evidence path
  downstream simply finds nothing to credit.
- **No isotype on an inferred node.** ``c_name`` is null for every candidate that is not an
  observation, following the rule in :mod:`vdjtools.lineage.schema`: an ancestral node carries a
  reconstructed sequence and no isotype, no count and no cell.

WARNING: ``clone_id`` means two different things on the two sides of this boundary. Here it is
the **candidate** identity, which the contract requires to be unique over the whole table; in
every other module of this subpackage it is the **family**. The family travels as
``lineage_family_id`` and nothing downstream has to parse an id to recover it.

The contract itself is an IMGT-gapped-alignment contract, and this module checks that rather
than assuming it: every observed row must satisfy
``sequence_alignment[309:309 + junction_length] == junction``, which is what makes the junction's
residue coordinates derivable at all. A family that fails it is refused **by name**, because an
ungapped aligner's coordinates are its own and silently mislabelling every region of every
candidate is the kind of fully populated, entirely plausible output nothing about the numbers
would flag.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from .mutations import IMGT_V_LENGTH, IMGT_V_REGIONS, _CODE, _aa_lookup
from .schema import GAP_CHARACTERS
from .trees import LineageTree, consensus, discriminating_positions, node_observations

__all__ = ["AA_ALPHABET", "CANDIDATE_SOURCES", "CONTRACT_COLUMNS", "JUNCTION_START",
           "REGION_IDS", "candidates", "discriminating_residues"]

#: Residue-label vocabulary of the candidate table, one value per residue of ``seq``.
#: ``cdr3`` is the germline-templated part of the junction and ``ndn`` the part no germline
#: reaches; which residues fall where is read off the family's own germline alignment, not
#: guessed from a recombination model. ``constant`` is listed for completeness and is never
#: emitted -- see the module docstring.
REGION_IDS = {"fwr1": 0, "cdr1": 1, "fwr2": 2, "cdr2": 3, "fwr3": 4,
              "cdr3": 5, "ndn": 6, "fwr4": 7, "constant": 8}

#: What a candidate is. ``observed`` is a sequence that was read; the other two are hypotheses.
CANDIDATE_SOURCES = ("observed", "family_consensus", "inferred_ancestor")

#: The columns the downstream contract requires, in its own names. Everything else this module
#: emits is an extension column and survives the interchange conversion untouched.
CONTRACT_COLUMNS = ("clone_id", "seq", "nt_seq", "cdr3_seq", "cdr3_start", "cdr3_end",
                    "region_ids", "v_name", "j_name", "c_name")

#: Zero-based start of the junction in an IMGT-gapped alignment: the conserved Cys104 codon,
#: which IMGT counts as the last codon of FR3 and the junction counts as its first.
JUNCTION_START = IMGT_V_LENGTH - 3

#: The twenty residues. Used for the discriminating-residue question, where ``X`` and ``*`` are
#: *absence of a call*, not a twenty-first state that two members could differ by.
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

_IUPAC_BASES = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG",
                "W": "AT", "K": "GT", "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT",
                "V": "ACG", "N": "ACGT"}

_SCHEMA = {
    "clone_id": pl.String, "seq": pl.String, "nt_seq": pl.String, "cdr3_seq": pl.String,
    "cdr3_start": pl.Int64, "cdr3_end": pl.Int64, "region_ids": pl.List(pl.Int64),
    "v_name": pl.String, "j_name": pl.String, "c_name": pl.String,
    "lineage_family_id": pl.String, "candidate_source": pl.String, "node_id": pl.String,
    "tree_method": pl.String, "locus": pl.String,
    "n_ambiguous_residues": pl.Int64, "n_stop_codons": pl.Int64,
}


def _translate(nt: str) -> str:
    """Translate in frame 0, resolving an ambiguity only when every codon it allows agrees.

    The genetic code comes from `mutations._aa_lookup`, which is the one place in this package
    that reads arda's table -- a second reader is a second thing that can drift.

    A reconstructed ancestor carries IUPAC codes wherever parsimony left a position undecided,
    and most of those are still determinate at the protein level -- a ``CTN`` is a leucine
    whichever base it is. Where they are not, the residue is ``X``: the scorer's alphabet skips
    it rather than guessing, which is the outcome an undecided ancestral state should have.
    """
    aa = _aa_lookup()
    out = []
    for i in range(0, len(nt) - len(nt) % 3, 3):
        codon = nt[i:i + 3]
        opts = [_IUPAC_BASES.get(c) for c in codon]
        if any(o is None for o in opts):
            out.append("X")
            continue
        seen = {aa[_CODE[ord(x)] * 16 + _CODE[ord(y)] * 4 + _CODE[ord(z)]]
                for x in opts[0] for y in opts[1] for z in opts[2]}
        out.append(seen.pop() if len(seen) == 1 else "X")
    return "".join(out)


def _region_labels(germline: str, junction_length: int) -> np.ndarray:
    """One region id per *nucleotide* of the family's alignment.

    The V region comes from the IMGT numbering, which is the same convention
    :mod:`vdjtools.lineage.mutations` profiles against. The junction is split by asking the
    germline alignment whether it reaches each position: a real base there is V- or J-templated
    (``cdr3``), and a placeholder is the non-templated core (``ndn``). Nothing after the junction
    is anything but FR4, because no constant residue is ever emitted.
    """
    width = len(germline)
    labels = np.full(width, REGION_IDS["fwr4"], dtype=np.int64)
    for name, lo, hi in IMGT_V_REGIONS:
        labels[lo - 1:hi] = REGION_IDS[name]
    jend = JUNCTION_START + junction_length
    g = np.frombuffer(germline[JUNCTION_START:jend].encode(), dtype=np.uint8)
    templated = np.isin(g, np.frombuffer(b"ACGT", dtype=np.uint8))
    labels[JUNCTION_START:jend] = np.where(templated, REGION_IDS["cdr3"], REGION_IDS["ndn"])
    labels[jend:] = REGION_IDS["fwr4"]
    return labels


def _join_calls(values) -> str | None:
    """Distinct gene calls in producer order, comma-joined -- the convention downstream reads.

    Members of one family can carry different allele calls for the same gene. Picking one would
    assert a resolution nothing here performed; the comma list is what the scorer's own
    gene-level collapse already expects to receive.
    """
    seen: list[str] = []
    for value in values:
        if value is None:
            continue
        for part in str(value).split(","):
            part = part.strip()
            if part and part not in seen:
                seen.append(part)
    return ",".join(seen) if seen else None


def _residue_labels(labels: np.ndarray, family: str) -> np.ndarray:
    """One region id per codon, from the three nucleotide ids it covers.

    Every IMGT boundary falls on a codon boundary, and so does each end of the junction. The
    **templated/non-templated** boundary inside the junction does not: an exonuclease does not
    stop on a codon boundary, so the last residue a germline reaches is routinely part germline
    and part N region, and an amino-acid coordinate can only round that to a whole residue.
    See :func:`vdjtools.model.germline_boundary` for the same rounding on the nucleotide side.

    **Such a codon is rounded to** ``ndn``, never to ``cdr3``. The label decides whether the
    scorer anchors the residue to a germline coordinate, and a residue only two-thirds
    templated has no single one -- calling it templated would price it at an exact position it
    does not occupy. Any other mixed codon is a structural problem and is refused by name.
    """
    codons = labels.reshape(-1, 3)
    uniform = (codons[:, 0] == codons[:, 1]) & (codons[:, 0] == codons[:, 2])
    junction = np.isin(codons, (REGION_IDS["cdr3"], REGION_IDS["ndn"])).all(axis=1)
    bad = ~uniform & ~junction
    if bad.any():
        where = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"family {family!r}: the codon at residue {where} spans regions "
            f"{sorted(set(codons[where].tolist()))}, so it has no one region id; outside the "
            "junction every region boundary is a codon boundary, so this alignment does not "
            "follow IMGT numbering")
    return np.where(uniform, codons[:, 0], REGION_IDS["ndn"])


def _family_frame(family: str, germline: str, junction_length: int,
                  node_sequences: list[tuple[str, str, str]], method: str,
                  calls: dict[str, dict[str, str | None]], locus: str | None) -> list[dict]:
    """Rows for one family, given its nodes as ``(clone_id, candidate_source, sequence)``."""
    width = len(germline)
    jend = JUNCTION_START + junction_length
    if junction_length % 3:
        raise ValueError(
            f"family {family!r}: junction_length {junction_length} is not a multiple of 3, so "
            "the junction has no residue coordinates; an out-of-frame junction cannot be "
            "emitted as a protein candidate")
    if width < jend:
        raise ValueError(
            f"family {family!r}: alignment is {width} nt but the junction ends at {jend}; this "
            "is not an IMGT-gapped alignment reaching past the junction")
    keep = np.array([c not in GAP_CHARACTERS for c in germline], dtype=bool)
    for clone_id, _, seq in node_sequences:
        if any(not k and c not in GAP_CHARACTERS for k, c in zip(keep, seq)):
            raise ValueError(
                f"family {family!r}: {clone_id} has a base where the germline has an IMGT gap, "
                "which is an insertion this emitter cannot place in IMGT coordinates; drop the "
                "family or re-align it without the insertion")
    before = int(keep[:JUNCTION_START].sum())
    if before % 3:
        raise ValueError(
            f"family {family!r}: {before} ungapped nucleotides precede the junction, which is "
            "not a whole number of codons; IMGT numbering gaps are codon-aligned, so this "
            "alignment does not follow it")
    labels = _region_labels(germline, junction_length)[keep]
    cdr3_start = before // 3
    cdr3_end = cdr3_start + junction_length // 3

    rows = []
    for clone_id, source, seq in node_sequences:
        ungapped = "".join(c for c, k in zip(seq, keep) if k)
        n = (len(ungapped) // 3) * 3
        per_codon = _residue_labels(labels[:n], family)
        aa = _translate(ungapped[:n])
        nt = ungapped[:n]
        rows.append({
            "clone_id": clone_id,
            "seq": aa,
            "nt_seq": nt if set(nt) <= set("ACGT") else None,
            "cdr3_seq": aa[cdr3_start:cdr3_end],
            "cdr3_start": cdr3_start,
            "cdr3_end": cdr3_end,
            "region_ids": per_codon.tolist(),
            "v_name": calls[clone_id]["v_name"],
            "j_name": calls[clone_id]["j_name"],
            "c_name": calls[clone_id]["c_name"],
            "lineage_family_id": family,
            "candidate_source": source,
            "node_id": calls[clone_id]["node_id"],
            "tree_method": method,
            "locus": locus,
            "n_ambiguous_residues": aa.count("X"),
            "n_stop_codons": aa.count("*"),
        })
    return rows


def candidates(trees, df: pl.DataFrame, *, include=CANDIDATE_SOURCES,
               id_column: str = "sequence_id", junction_column: str = "junction",
               v_column: str = "v_call", j_column: str = "j_call",
               c_column: str = "c_call") -> pl.DataFrame:
    """Emit one candidate protein per observed, consensus and reconstructed sequence.

    Args:
        trees: One :class:`~vdjtools.lineage.LineageTree`, a mapping of them, or an iterable --
            whatever :func:`vdjtools.lineage.family_trees` returned.
        df: The AIRR frame the trees were built from. Needed for the junction, which fixes the
            residue coordinates, and for the gene calls; the trees carry sequences only.
        include: Which of :data:`CANDIDATE_SOURCES` to emit. Emitting all three and filtering
            on ``candidate_source`` downstream gives the same table -- the argument is here so
            an observed-only run never has to construct the inferred sequences at all.
        id_column: Identity column of ``df``, as elsewhere in this subpackage.
        junction_column: Nucleotide junction, anchors included. The amino-acid junction is
            translated from the candidate's own sequence, never copied from the input, because
            an inferred candidate has no input row to copy from.
        v_column, j_column, c_column: Gene calls. A missing column leaves the field null.

    Returns:
        One row per candidate. The first ten columns are the contract, in its names; the rest
        are extensions that carry through the interchange conversion. ``clone_id`` is the
        candidate and ``lineage_family_id`` the family -- see the module docstring on that
        collision. Typed and empty when nothing is emitted.

    Raises:
        ValueError: Naming the family, when its alignment does not support residue coordinates
            -- an out-of-frame junction, an insertion relative to germline, a junction that is
            not at the IMGT position, or a numbering that is not codon-aligned. A family is
            never silently skipped: a candidate missing from a search database is a true
            antibody that cannot be identified, with nothing anywhere saying why.
    """
    group = ([trees] if isinstance(trees, LineageTree)
             else list(trees.values()) if isinstance(trees, dict) else list(trees))
    unknown = [s for s in include if s not in CANDIDATE_SOURCES]
    if unknown:
        raise ValueError(f"unknown candidate source(s) {unknown}; have {list(CANDIDATE_SOURCES)}")
    if id_column not in df.columns:
        raise ValueError(f"missing column {id_column!r}; have {df.columns}")
    if junction_column not in df.columns:
        raise ValueError(
            f"missing column {junction_column!r}: the junction is what fixes the residue "
            "coordinates of every candidate, and it cannot be recovered from the alignment "
            f"alone. The frame has {sorted(df.columns)[:12]}...")
    optional = {name: col for name, col in (("v_name", v_column), ("j_name", j_column),
                                            ("c_name", c_column)) if col in df.columns}
    by_id = {row[id_column]: row for row in df.select(
        [id_column, junction_column, *optional.values(),
         *(["locus"] if "locus" in df.columns else [])]).iter_rows(named=True)}

    rows: list[dict] = []
    for tree in group:
        family = tree.clone_id
        nodes = tree.nodes
        observed_nodes = [(n, s) for n, s, o in zip(nodes["node_id"], nodes["sequence"],
                                                    nodes["observed"]) if o]
        inferred_nodes = [(n, s) for n, s, o in zip(nodes["node_id"], nodes["sequence"],
                                                    nodes["observed"])
                          if not o and n != tree.root]
        members = [r for node, _ in observed_nodes for obs in node_observations(node)
                   if (r := by_id.get(obs)) is not None]
        if not members:
            raise ValueError(
                f"family {family!r}: none of its node ids appear in {id_column!r}; the frame "
                "passed here is not the one the trees were built from")
        # A clone shares its junction LENGTH, not its junction sequence: hypermutation reaches
        # the junction like anywhere else, and `clonal_families` joins members whose junctions
        # differ by up to the threshold. Requiring one sequence here made this function unable
        # to consume its own package's clonal assignment at any non-zero threshold -- it refused
        # the published example database at family 'C19'. Each candidate carries its own
        # junction, which is also the right answer for a mass spectrum: the peptide that will be
        # searched for is the candidate's, not the family's.
        lengths = {len(r[junction_column]) for r in members if r[junction_column]}
        if len(lengths) != 1:
            raise ValueError(
                f"family {family!r}: {len(lengths)} distinct junction lengths among its members "
                f"{sorted(lengths)}. Members of one family share a junction length by "
                "construction, so this is an upstream assignment problem rather than something "
                "to resolve here")
        jlen = lengths.pop()
        germline = tree.sequences()[tree.root]
        jend = JUNCTION_START + jlen
        # Still an alignment-register check, and still the reason it exists: each node must
        # carry ITS OWN junction at IMGT position 313, which is what says the alignment really
        # is IMGT-gapped and every coordinate derived from it is meaningful.
        junction_of = {r[id_column]: r[junction_column] for r in members if r[junction_column]}
        bad = [node for node, seq in observed_nodes
               if any(seq[JUNCTION_START:jend] != junction_of[o]
                      for o in node_observations(node) if o in junction_of)]
        if bad:
            raise ValueError(
                f"family {family!r}: {len(bad)} node(s) do not carry {junction_column!r} at "
                f"IMGT position {JUNCTION_START + 1} (first: {bad[0]!r}). The alignment is "
                "therefore not IMGT-gapped, and every region label and residue coordinate "
                "derived from it would be wrong without anything saying so")
        locus = _join_calls(r.get("locus") for r in members) if "locus" in df.columns else None

        spec: list[tuple[str, str, str]] = []
        calls: dict[str, dict[str, str | None]] = {}

        def record(clone_id: str, source: str, seq: str, node_id: str | None,
                   rows_for_calls, isotype: bool) -> None:
            spec.append((clone_id, source, seq))
            calls[clone_id] = {
                "node_id": node_id,
                "v_name": _join_calls(r.get("v_name") for r in rows_for_calls),
                "j_name": _join_calls(r.get("j_name") for r in rows_for_calls),
                # An inferred node has a reconstructed sequence and no isotype. Carrying the
                # family's c_call onto it would assert a class switch nobody observed.
                "c_name": _join_calls(r.get("c_name") for r in rows_for_calls) if isotype
                else None,
            }

        renamed = [{name: r.get(col) for name, col in optional.items()} for r in members]
        by_obs = {r[id_column]: {name: r.get(col) for name, col in optional.items()}
                  for r in members}
        if "observed" in include:
            for node, seq in observed_nodes:
                record(f"{family}|{node}", "observed", seq, node,
                       [by_obs[o] for o in node_observations(node) if o in by_obs], True)
        if "family_consensus" in include:
            record(f"{family}|consensus", "family_consensus",
                   consensus([seq for _, seq in observed_nodes]), None, renamed, False)
        if "inferred_ancestor" in include:
            for node, seq in inferred_nodes:
                record(f"{family}|{node}", "inferred_ancestor", seq, node, renamed, False)
        if spec:
            rows.extend(_family_frame(family, germline, jlen, spec, tree.method,
                                      calls, locus))

    if not rows:
        return pl.DataFrame(schema=_SCHEMA)
    out = pl.DataFrame(rows, schema=_SCHEMA)
    if out["clone_id"].n_unique() != out.height:
        dupes = out.group_by("clone_id").len().filter(pl.col("len") > 1)
        raise ValueError(
            f"{dupes.height} candidate id(s) are not unique (worst {dupes['clone_id'][0]!r}); "
            "the contract requires a unique candidate identity, and a repeat would make one "
            "candidate's peptide evidence land on another")
    return out


def discriminating_residues(frame: pl.DataFrame) -> pl.DataFrame:
    """Residues where a family's emitted candidates differ, and what each one has there.

    This is the identifiability question in the coordinates evidence is actually collected in.
    Two candidates differing only at residues no peptide spans are one identity class, and
    crediting them separately divides one observation between hypotheses nothing can separate.

    **Amino acids, not nucleotides.** Mapping the nucleotide answer
    (:func:`vdjtools.lineage.discriminating_positions`) onto residues would count every
    synonymous difference as separating two members that no mass spectrum can tell apart.

    ``X`` and ``*`` are absence of a call rather than a state, so a residue where one candidate
    is ``X`` and the rest agree is not discriminating -- what separates members has to be two
    *called* residues.

    Args:
        frame: The output of :func:`candidates`, or any subset of it. Computing this over the
            emitted set rather than over the trees is what keeps the two consistent: an
            observed-only emit gets the observed-only discriminating set, with no extra
            argument to forget.

    Returns:
        Long frame: ``lineage_family_id``, ``residue`` (0-based index into ``seq``),
        ``region_id``, ``clone_id``, ``aa``, ``n_distinct``. Typed and empty when no family has
        two candidates, which is a usable answer where an exception is not.
    """
    schema = {"lineage_family_id": pl.String, "residue": pl.Int64, "region_id": pl.Int64,
              "clone_id": pl.String, "aa": pl.String, "n_distinct": pl.Int64}
    out = []
    for (family,), part in frame.group_by("lineage_family_id", maintain_order=True):
        seqs = part["seq"].to_list()
        if len(seqs) < 2 or len({len(s) for s in seqs}) != 1:
            continue
        ids = part["clone_id"].to_list()
        regions = part["region_ids"].to_list()[0]
        hits = discriminating_positions(seqs, ids, alphabet=AA_ALPHABET)
        if hits.height == 0:
            continue
        out.append(hits.rename({"position": "residue", "node_id": "clone_id", "base": "aa"})
                   .with_columns(pl.lit(str(family)).alias("lineage_family_id"),
                                 (pl.col("residue") - 1).alias("residue"))
                   .with_columns(pl.col("residue")
                                 .map_elements(lambda i: int(regions[i]), return_dtype=pl.Int64)
                                 .alias("region_id"))
                   .select(list(schema)))
    return pl.concat(out) if out else pl.DataFrame(schema=schema)
