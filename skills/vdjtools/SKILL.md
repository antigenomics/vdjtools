---
name: vdjtools
description: Use when loading AIRR repertoires, computing diversity or overlap, extracting cohort features or signatures, scoring receptor generation probabilities, or handling paired single-cell receptors with vdjtools.
---

# vdjtools

Use the installed public APIs and batched operations. In a source checkout, read
its repository instructions before changing code. Documentation links below work
outside the checkout; corresponding sources are under `docs/` in this repository.
Check the installed version and CLI help before using version-dependent options.

## Choose the workflow

| Request | API entry point | Guide |
|---|---|---|
| Read, convert, filter or pool bulk repertoires | `vdjtools.io`, `vdjtools.preprocess` | [Preprocessing](https://docs.isalgo.dev/vdjtools/preprocessing.html) |
| Diversity, gene usage, overlap or TCRnet | `vdjtools.stats`, `vdjtools.overlap` | [Analysis](https://docs.isalgo.dev/vdjtools/usage.html) |
| Unrotated cohort measurements or sample PCA | `raw_features_cohort`, `TablePCA` | [Features](https://docs.isalgo.dev/vdjtools/features.html) |
| Project onto a fitted vsig corpus | `vsig`, `vsig_cohort`, `Corpus` | [Signatures](https://docs.isalgo.dev/vdjtools/signature.html) |
| Pgen, generation, model fitting or selection mass | `vdjtools.model` | [Models](https://docs.isalgo.dev/vdjtools/model.html) |
| Paired receptors, 10x, AIRR cells or interop | `vdjtools.sc` | [Single cells](https://docs.isalgo.dev/vdjtools/singlecell.html) |
| Clonal families, lineage trees, SHM targeting or selection | `vdjtools.lineage` | [B-cell lineages](https://docs.isalgo.dev/vdjtools/lineage.html) |
| Clonal relatedness of hypermutated sequences by likelihood ratio | `lr_families`, `clonal_log_lr` | [B-cell lineages](https://docs.isalgo.dev/vdjtools/lineage.html) |

Use the [API reference](https://docs.isalgo.dev/vdjtools/api.html) for import paths
and signatures, and [CLI reference](https://docs.isalgo.dev/vdjtools/cli.html) for flags.

Before interpreting results or choosing model/feature defaults, read the relevant
section of [workflow caveats](references/caveats.md): input and pairing, feature
identity/coverage/resources, or model references/inference/selection. Each section
links directly to the owning documentation section.

Numerical fitting/table projection defaults to `threads=0` for an automatic budget,
`1` for serial, or a positive user count. Automatic nested calls borrow the
owning numerical phase through `vdjtools.cores.numerical_threads`; sample
workers remain serial. Source/model assets are not refitted to change a budget.

## Start with the data unit

```python
from vdjtools import io, stats  # import before numerical runtimes

sample = io.read("clones.tsv")
diversity = stats.diversity_stats(sample)
v_usage = stats.segment_usage(sample, "v")
```

Bulk APIs consume AIRR-style Polars frames. Use single-cell readers when cell
identity, multiple chains or pairing matter; bulk collapse loses that information.
AIRR junctions include conserved anchors; CDR3s exclude them. Check which field a
scoring API expects rather than exchanging the two. Observed DNA IUPAC ambiguity
symbols normalize to A at ingress; unrelated invalid symbols raise. Preserve raw
inputs and do not enumerate ambiguous bases as alternative observations.

For large files, `io.iter_table_batches` yields ordered raw batches and optional
column projection. It does not collapse clonotypes or compute whole-sample
frequencies. Preserve whole-sample counting when combining batches.

## Features and signatures

- `vdjtools features` exports unrotated measurements and channels. Declared
  log/CLR/logit/arcsine transforms still apply; raw does not mean untransformed.
- `vdjtools signature` applies a fitted vsig corpus. mirpy rsig is a distinct
  representation; join by sample ID rather than treating coordinates as interchangeable.
- Reuse `vdjtools.signature.corpus.TablePCA` for feature-table PCA. Select measurement
  columns explicitly and preserve IDs, masks and coverage channels.
- Separate cohorts need the same feature definition, vocabulary and coverage target.
  Equal table width does not establish compatibility. Missing values are not zeros.
- Configurable `basic`/`joint` feature definitions are opt-in. A definition's
  availability does not imply that a fitted corpus exists for it. Read the feature
  and signature guides before fitting or applying a configured corpus.

## Models and Pgen

Working model APIs default to `isalgo`: seven human loci and mouse
TRA/TRB/IGH/IGK/IGL. `learned` and `arda` alias this family; `olga-legacy` selects
frozen OLGA models (`olga` is its compatibility alias). Do not substitute families
when a requested model is missing.

Use native batch APIs for many queries. For joint junction/V/J probabilities with
gene-level calls, `model.native.pgen_aa_gene_batch` sums the appropriate model
alleles in one batch. Unknown calls raise; do not catch errors and silently
marginalize over genes. Explicit multi-allele models retain allele-specific scoring.

`model.n_region_posterior_batch(model, cdr3_aas, positions=None, v=None, j=None,
threads=0)` returns flat `row, position, n_probability, supported` rows. Positions
are zero-based codons in anchor-inclusive junctions. It sums all compatible
histories for pure-N codons; P extensions and mixed codons are excluded. Zero
likelihood gives null probability/unsupported, not N origin. The complement does
not distinguish germline, P and mixed origins. No Pgen result is cached.

For motif/alternative/gap opportunities, reuse
``model.native.pgen_aa_degenerate_batch(..., n_regions=[(begin,end), ...])``.
Intervals are nonempty half-open AA-codon coordinates. The return is joint motif
and pure-N generation mass, not a posterior; use ``None`` for an unconstrained
motif. All interval bases must be N in the same history, so this does not multiply
single-site probabilities or enumerate AA sequences. Scalar form:
``model.native.pgen_aa_degenerate(..., n_region=(begin,end))``.

For mixed G/P/N codons, use `model.codon_origin_posterior_batch` with the same
query/position/V/J/thread arguments. Sparse `origin`, `template_nt`, `probability`
classes partition each supported codon; zero model mass is explicitly unknown.
`codon_amino_acids` lists genetic-code choices with immutable G/P letters fixed,
not model-positive alternatives or observations. TCN permits only S despite its
N base. Classes coarsen histories; they do not infer observed nucleotide sequences.
For matching alternative masses reuse `pgen_aa_degenerate_batch` with
`origin_codons=[(position,"GGN","AT-"), ...]` (scalar: `origin_codon`). N bases
require `-`, G/P bases A/C/G/T. Do not combine with an N interval on the same query.

Pgen is exact and error-free by default. The explicit AA option
`approximate_tandem=True` (CLI `--approximate-tandem`) uses rank-one tandem
coefficients for supported dense joint-history models, including human isalgo IGH.
Frame/file outputs add `pgen_method=rank1`. Unsupported structures, nucleotide
inputs and Hamming-1 requests raise. Read the model guide's accuracy and scope
before selecting it. Model parameters remain unchanged; never cache computed Pgen.

The `generate` CLI defaults to native sampling for bundled isalgo models and
reference sampling for legacy sources/custom paths. The Python
`vdjtools.model.generate` primitive defaults to reference sampling.
For large new draws select `engine="native", threads=0`. Native draws are
CPU-count invariant, but reference and native engines use different seeded streams.

For fitting, ARDA calls are preliminary proposals rather than fixed gene or
boundary assignments. Preserve gene ambiguity, alternative trimming/N/P histories,
retained-germline mismatches and genomic order. Missing preliminary D2 calls do
not exclude tandem histories. Training observation likelihood is distinct from
error-free Pgen. Native inference defaults to `prune_ratio=1e-5`; zero is exact.
The cutoff does not bound total omitted mass; inspect reported omitted mass and
actual positive-likelihood observation counts. Consult the model guide before fitting.

`model.selection_factor` validates model-file identity before returning a bundled
calibration. `selection_mass` applies Q once and is not a binding probability.
Empirical control frequencies already contain selection; do not multiply them
again. Unsupported or modified models require explicit calibration choices.

## Clonal inference by likelihood ratio

A hypermutated junction must never reach `model.native.pgen_nt`: it asks the model for the probability
of generating a sequence recombination never produced, and the answer comes back finite and wrong
or exactly zero with no error. `model.pgen_weighted(model, weights, v, j)` is the entry point that
is safe for one. `weights` is a junction-length-by-4 matrix of per-position emission weights in
`ACGT` column order; `model.substitution_weights(junction_nt, distance, kappa)` builds one under
Kimura two-parameter substitution. One-hot weights reproduce `native.pgen_nt` exactly.
`model.pgen_weighted_batch` parallelizes across queries and is bitwise-identical to the loop.

`lineage.lr_families(df, model)` assigns clone ids by the ratio of two marginal likelihoods over
the ancestral junction, neither of which guesses what it was. The threshold is
`lineage.markov_threshold(n, alpha)` and is **not fitted**: under the null the ratio has
expectation 1, so admitting a pair above `log(N(N-1)/2) + log(1/alpha)` bounds the expected number
of false links by `alpha`. `alpha` defaults to `lineage.DEFAULT_ALPHA` (1e-3). Contrast
`clonal_families(threshold="auto")`, whose offset is calibrated on a benchmark and says so.

Three quantities are measured, never defaulted. `lineage.sequence_distances(df)` gives each
sequence its own mutation frequency; a sequence with nothing callable gets a null, and the family
builder refuses it rather than standing a cohort constant in for it. `lineage.estimate_kappa`
measures the transition/transversion **rate** ratio (the count ratio is half of it) with a prior
centred on 1 rather than on infinity. `error_rate` is a floor on each distance, never evidence of
a shared mutation. `screen` decides which pairs are scored, not which are linked:
`lineage.screen_limits` derives each pair's admissible mismatch count from its own two distances.

`lineage.templated_log_lr` adds the V/J region's shared mutations, and it is where the recall is
-- the junction term alone is thin evidence. `lineage.clonal_log_lr` is both halves summed; they
are independent given the ancestor, so a log ratio of independent parts is their sum. Say which
you used, since the two are not on the same scale.

A pair the model gives no null for is `nan`, counted in `n_pairs_undefined`, and never linked --
real repertoires carry such junctions (an orphon V call) and simulations do not. `-inf` means
something else and is a real answer: both sequences are generable but no shared ancestor is.

## Resource use and verification

Import vdjtools before numerical runtimes. Zero threads selects the detected CPU
allocation; positive budgets must fit it. Use one native batch rather than a pool
of per-sequence calls. Sample-map workers and numerical fitting run in separate
phases; consult the owning API before interpreting `threads` or `n_jobs`.

File-backed summaries can use `io.map_samples(..., backend="process")` with
importable callbacks and a guarded script entry point. The default thread backend
supports shared models and closures. Do not silently fall back if workers fail.

For source changes, use the repository environment and focused tests. For docs,
install the docs extra in that environment and run `env -C docs make html` with
zero warnings. Check examples against real signatures and CLI help. Do not rerun
completed analyses or refit published corpora merely to update documentation.

## Matched-subset discovery

`stats.subset_rarefaction_batch(samples, population_sizes, sizes=..., threads=...)`
uses the existing native q=0 engine at whole-population integer depths. Inputs
are positive source-clonotype count vectors, possibly empty; population totals
include unmatched reads. It subtracts the temporary unmatched category through
SciPy hypergeometric presence, and returns sample/m/qD. No extrapolation, SE or
subset-coverage claim. For Shannon and Simpson rarefaction reuse
`stats.inext_batch(q=(0,1,2))`; q=1 is exp(Shannon entropy), q=2 is inverse
Simpson and Gini–Simpson equals 1-1/qD for q=2.

`model.data.annotate_reads` and `prepare` retain D/D-D mapping by default.
Use `map_d=False` to skip both, or `map_dd=False` for single-D annotation
(ARDA must support `--no-map-dd`). Missing D2 evidence never excludes tandem histories.
