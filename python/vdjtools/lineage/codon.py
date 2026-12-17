"""Selection as omega under a codon substitution model, fitted by maximum likelihood.

:func:`~vdjtools.lineage.selection.selection` counts mutations and asks whether replacements are
more common than a targeting model predicts. This module asks the same question of the same
trees through a **substitution process**: a continuous-time Markov chain over the 61 sense
codons, with branch lengths estimated by maximum likelihood and one ``omega`` -- the ratio of
non-synonymous to synonymous substitution rate -- per region.

Why both estimators exist. The counting one is cheap, needs no process assumptions and has an
interval that is easy to state; it also treats each branch as one step, so two substitutions at
one codon are two independent events to it, and it cannot share information between branches.
The likelihood one models the process, so it sees multiple hits at a codon, estimates branch
lengths from every site at once, and gives a profile-likelihood interval -- and it pays for that
with assumptions and a number that is only as good as the model. Neither supersedes the other;
:func:`codon_selection` reports which is which.

What is modelled, stated here rather than scattered through the code:

* **61 sense codons**, taken from arda's genetic code through
  :func:`~vdjtools.lineage.mutations._aa_lookup`. There is no second genetic code in this repo.
* **The germline is the root and its state is known.** No stationary distribution is imposed
  there. A clonal family is a few rounds of hypermutation away from a sequence we have, so
  running the chain to equilibrium at the root would be a stronger claim than the data makes.
* **The equilibrium frequencies are empirical** (F61, counted over the observed sequences in the
  input). They are the exchangeability normaliser, not a claim that hypermutation has an
  equilibrium.
* **A codon's rate is scaled by its targeting mutability** when a
  :class:`~vdjtools.lineage.targeting.TargetingModel` is given. That multiplier is one scalar per
  codon, so the three positions of a codon share it; the positional asymmetry a 5-mer model also
  carries is **not** modelled. Said here rather than left to be discovered -- synonymous changes
  concentrate at third positions, so this is the approximation most likely to move ``omega``.
* **An inferred node is integrated over, never conditioned on.** A neighbour-joining ancestor is
  a reconstruction; treating its sequence as data would put a parsimony answer inside a
  likelihood. Its sequence is not read at all here.
* **No GPL backend.** The likelihood, the branch-length optimisation and the interval are all in
  this file; nothing shells out and nothing is vendored.

What is **not** modelled, and is not a gap to be filled quietly: context dependence across codon
boundaries (the 5-mer reaches two codons, the chain does not), the targeting model's substitution
profile (only its mutability is used, the same choice and the same reason as
:func:`~vdjtools.lineage.selection.expected_replacement`), and any per-branch or per-lineage
variation in ``omega``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import polars as pl

from .mutations import (IMGT_V_LENGTH, IMGT_V_REGIONS, _CODE, _aa_lookup, _context_codes,
                        _kmer_table, region_map)
from .targeting import TargetingModel
from .trees import LineageTree

__all__ = ["CodonFit", "codon_rate_matrix", "codon_selection", "fit_codon_model",
           "omega_interval", "sense_codons"]

#: Partition schemes. ``region`` is one omega per IMGT region, ``fwr_cdr`` pools the three
#: frameworks against the two CDRs, ``single`` fits one omega for the whole V region.
PARTITIONS = ("region", "fwr_cdr", "single")

#: Expected substitutions per codon above which a branch is not optimised further. A B-cell
#: lineage branch is a handful of mutations over ~104 codons; 10 is three orders of magnitude
#: past that and exists only to keep the optimiser inside a region where ``exp`` is meaningful.
MAX_BRANCH = 10.0

#: The shortest branch the log-space optimiser can reach. A branch of exactly zero is not
#: representable there, and 1e-4 substitutions per codon is a hundredth of a single mutation over
#: a whole V region -- reported as a number, not as "indistinguishable from zero", because
#: deciding that two sequences are identical is the caller's call and not the optimiser's.
#:
#: **It is a numerical floor as well as a reporting one, and the lower value did real damage.**
#: The transfer matrix is built from an eigendecomposition, so for a codon pair two
#: substitutions apart its entry is a cancellation of terms that at 1e-6 is lost entirely: a
#: site's partial likelihood comes back exactly 0 and the family's likelihood is -inf. That by
#: itself would only be a bad reading, but L-BFGS-B's first step from a long starting branch is
#: a projection onto the bounds -- straight into that region -- and a line search handed an
#: infinite objective cannot back out of it. Measured on a 57-branch family from a uniform start
#: of 1.0: **one iteration, exit "convergence", projected gradient still 14.5, likelihood 417
#: log units short of the optimum every other start reaches.** At 1e-4 the same start converges.
MIN_BRANCH = 1e-4


@lru_cache(maxsize=1)
def _structure():
    """Sense-codon tables: codes, strings, amino acids, and the pairwise exchange structure.

    One shipped genetic code, one derivation from it, bounded at a single entry -- the tables
    cannot change within a process because :func:`~vdjtools.lineage.mutations._aa_lookup` reads a
    frozen resource.
    """
    aa64 = _aa_lookup()
    code = np.flatnonzero(aa64 != "*").astype(np.int64)
    bases = np.stack([(code // 16) % 4, (code // 4) % 4, code % 4], axis=1)
    letters = np.array(list("ACGT"))
    strings = tuple("".join(letters[b]) for b in bases)
    n = len(code)
    diff = bases[:, None, :] != bases[None, :, :]
    single = diff.sum(axis=2) == 1
    pos = np.where(single, diff.argmax(axis=2), 0)
    rows, cols = np.arange(n)[:, None], np.arange(n)[None, :]
    bi, bj = bases[rows, pos], bases[cols, pos]
    # A and G are 0 and 2, C and T are 1 and 3, so two different bases of the same parity are a
    # transition and two of different parity a transversion. No second purine/pyrimidine table.
    transition = single & ((bi % 2) == (bj % 2))
    aa = aa64[code]
    nonsyn = single & (aa[:, None] != aa[None, :])
    sense_of = np.full(64, -1, dtype=np.int64)
    sense_of[code] = np.arange(n)
    return strings, aa, single, pos, transition, nonsyn, sense_of


def sense_codons() -> tuple[str, ...]:
    """The 61 sense codons in ``ACGT``-lexicographic order; the index into every matrix here.

    A function rather than a module constant, because building it reads arda's genetic code and
    this subpackage must stay importable without arda -- ``import vdjtools.lineage`` costs
    polars and numpy only, and the documentation build mocks arda away entirely. The table is
    built once and cached for the process by :func:`_structure`.
    """
    return _structure()[0]


def _n_states() -> int:
    return len(_structure()[0])


def codon_rate_matrix(pi, kappa: float, omega: float) -> np.ndarray:
    """A GY94 generator over the 61 sense codons, scaled to one substitution per unit length.

    ``pi`` is the equilibrium codon distribution, ``kappa`` the transition/transversion rate
    ratio and ``omega`` the non-synonymous/synonymous rate ratio. Codons differing at more than
    one position have rate 0 -- the chain reaches them through intermediates, which is the whole
    reason a likelihood sees multiple hits that counting cannot.

    The matrix is reversible with respect to ``pi``, which is what lets the likelihood use a
    symmetric eigendecomposition rather than a general one.
    """
    pi = np.asarray(pi, dtype=float)
    if pi.shape != (_n_states(),):
        raise ValueError(f"pi must have one entry per sense codon ({_n_states()}); "
                         f"got shape {pi.shape}")
    q = _generator(pi, float(kappa), float(omega), np.ones(3))
    return q / _mean_rate(q, pi)


def _generator(pi, kappa: float, omega: float, mut) -> np.ndarray:
    """Unscaled generator. ``mut`` is a per-codon-position relative rate, length 3."""
    _, _, single, pos, transition, nonsyn, _ = _structure()
    q = np.where(single, pi[None, :], 0.0)
    q = q * np.where(transition, kappa, 1.0) * np.where(nonsyn, omega, 1.0)
    q = q * np.asarray(mut, dtype=float)[pos]
    np.fill_diagonal(q, 0.0)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def _mean_rate(q: np.ndarray, pi: np.ndarray) -> float:
    rate = float(-(pi * np.diag(q)).sum())
    if not (rate > 0):
        raise ValueError("degenerate codon generator: no substitution has positive rate")
    return rate


def _spectral(q: np.ndarray, pi: np.ndarray):
    """``lam, U, Uinv`` with ``q = U diag(lam) Uinv``, via the reversible symmetrisation.

    ``diag(sqrt(pi)) q diag(1/sqrt(pi))`` is symmetric when ``q`` is reversible with respect to
    ``pi``, so the decomposition is real and ``eigh``-stable. States with zero equilibrium
    frequency are removed by the caller before this point -- the symmetrisation divides by
    ``sqrt(pi)`` and a zero there is the one thing it cannot survive.
    """
    r = np.sqrt(pi)
    s = q * r[:, None] / r[None, :]
    lam, w = np.linalg.eigh((s + s.T) / 2)
    return lam, w / r[:, None], w.T * r[None, :]


# ---------------------------------------------------------------------------------------------
# One family, prepared for pruning.
# ---------------------------------------------------------------------------------------------

@dataclass
class _Family:
    clone_id: str
    order: list[str]                       # post-order: every node after its children
    children: dict[str, list[str]]
    edge_index: dict[tuple[str, str], int]
    # Per node: the sense-codon index at each site with -1 for "not read", or None for a node
    # whose state is integrated over. Kept as indices rather than as one-hot rows -- the rows
    # are 61 floats per site per node, which is 160x the memory and has to cross a process
    # boundary on every parallel fit.
    emission: dict[str, np.ndarray | None]
    part: np.ndarray                       # (L,) partition index per codon site
    blocks: list[np.ndarray]               # site indices per partition, so no loop runs over sites
    rate: np.ndarray                       # (L,) relative rate per codon site, mean 1
    init: np.ndarray                       # (n_edges,) starting branch lengths
    n_sites: int
    n_dropped: int
    n_unweighted: int


def _postorder(children: dict[str, list[str]], root: str) -> list[str]:
    out, stack = [], [(root, False)]
    while stack:
        node, done = stack.pop()
        if done:
            out.append(node)
            continue
        stack.append((node, True))
        for child in children[node]:
            stack.append((child, False))
    return out


def _site_rates(germline: str, n_codons: int, model: TargetingModel | None):
    """Relative rate per codon site from the targeting model, and how many were not weighted.

    The rate is the mean of the three positions' 5-mer mutabilities under ``model``, normalised
    to mean 1 over the family's sites. A position whose context runs off the alignment or spans
    a gap has no mutability and takes 1.0 -- a **declared** fallback, counted and reported, not
    a silent one. Without a model every site is 1.0 and nothing is a fallback.
    """
    width = n_codons * 3
    if model is None:
        return np.ones(n_codons), 0
    gc = np.frombuffer(germline[:width].encode("ascii", "replace"),
                       dtype=np.uint8).reshape(1, width)
    code, usable = _context_codes(_CODE[gc])
    weights, table = model.weights(), _kmer_table()
    per_nt = np.ones(width)
    unweighted = 0
    for i in range(width):
        value = weights.get(table[code[0, i]]) if usable[0, i] else None
        if value is None or not (value > 0):
            unweighted += 1
        else:
            per_nt[i] = value
    rate = per_nt.reshape(n_codons, 3).mean(axis=1)
    mean = rate.mean()
    if not (mean > 0):
        raise ValueError("targeting model gives every site rate 0; nothing is mutable")
    return rate / mean, unweighted


def _partition_labels(n_codons: int, scheme: str, regions) -> np.ndarray:
    """Region name per codon site, refusing a codon that spans two regions."""
    per_nt = region_map(n_codons * 3, regions).reshape(n_codons, 3)
    if not (per_nt[:, 0] == per_nt[:, 1]).all() or not (per_nt[:, 0] == per_nt[:, 2]).all():
        bad = int(np.flatnonzero((per_nt[:, 0] != per_nt[:, 1]) | (per_nt[:, 0] != per_nt[:, 2]))[0])
        raise ValueError(f"the codon at site {bad} spans two regions, so it has no one omega; "
                         "every IMGT region boundary is a codon boundary, so this region table "
                         "does not follow IMGT numbering")
    names = per_nt[:, 0].astype(str)
    if scheme == "single":
        return np.full(n_codons, "all")
    if scheme == "fwr_cdr":
        return np.where(np.char.startswith(names, "cdr"), "cdr",
                        np.where(np.char.startswith(names, "fwr"), "fwr", names))
    return names


def _prepare(tree: LineageTree, *, scheme: str, model: TargetingModel | None, regions,
             max_codons: int | None, labels: list[str]) -> _Family | None:
    """Encode one tree for pruning, or return ``None`` when no site survives.

    A site is dropped for the whole family when the germline codon cannot be read or when any
    **observed** node carries a stop codon: the 61-state chain has no state for a stop, and
    calling one "unread" would hide a real event behind a mask. An observed node whose codon
    merely contains an ambiguity or a gap is left **missing at that site** -- absence, not a
    guessed state -- while the rest of the family still contributes.
    """
    _, _, _, _, _, _, sense_of = _structure()
    seqs = tree.sequences()
    observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
    germline = seqs[tree.root]
    width = min(len(germline), IMGT_V_LENGTH if max_codons is None else max_codons * 3)
    n_codons = width // 3
    if n_codons < 1:
        return None

    # -1 means "could not be read" and -2 "is a stop codon"; they are different outcomes and the
    # second is not missingness, so they must not share a sentinel.
    def classify(seq: str) -> np.ndarray:
        buf = np.frombuffer(seq[:n_codons * 3].ljust(n_codons * 3).encode("ascii", "replace"),
                            dtype=np.uint8)
        nt = _CODE[buf].reshape(n_codons, 3).astype(np.int64)
        ok = (nt < 4).all(axis=1)
        code = np.where(ok, nt[:, 0] * 16 + nt[:, 1] * 4 + nt[:, 2], 0)
        sense = sense_of[code]
        return np.where(~ok, -1, np.where(sense < 0, -2, sense))

    germ = classify(germline)
    nodes = [n for n in seqs if observed.get(n, False) or n == tree.root]
    coded = {n: classify(seqs[n]) for n in nodes}
    keep = germ >= 0
    for arr in coded.values():
        keep &= arr != -2
    n_dropped = int((~keep).sum())
    if not keep.any():
        return None
    sites = np.flatnonzero(keep)
    n_sites = len(sites)

    part_names = _partition_labels(n_codons, scheme, regions)[sites]
    part = np.array([labels.index(name) for name in part_names], dtype=np.int64)
    rate, unweighted = _site_rates(germline, n_codons, model)
    rate = rate[sites]
    rate = rate / rate.mean()

    emission: dict[str, np.ndarray | None] = {}
    for node in seqs:
        emission[node] = (None if node != tree.root and not observed.get(node, False)
                          else coded[node][sites].astype(np.int16))

    children = tree.children()
    order = _postorder(children, tree.root)
    edge_index, init = {}, []
    for parent, child, distance in zip(tree.edges["parent"], tree.edges["child"],
                                       tree.edges["distance"]):
        edge_index[(parent, child)] = len(init)
        init.append(min(max(float(distance) / max(n_sites, 1), 1e-4), 1.0))
    blocks = [np.flatnonzero(part == k) for k in range(len(labels))]
    return _Family(tree.clone_id, order, children, edge_index, emission, part, blocks, rate,
                   np.array(init, dtype=float), n_sites, n_dropped, unweighted)


# ---------------------------------------------------------------------------------------------
# Felsenstein pruning.
# ---------------------------------------------------------------------------------------------

def _propagate(child: np.ndarray, t: float, spec, blocks, rate: np.ndarray,
               transpose: bool = False) -> np.ndarray:
    """``P(t) @ child`` per site, where site ``s`` runs at its own relative rate.

    The transition matrices are never formed. ``U diag(exp(lam r t)) Uinv v`` is two matrix
    products against the ``(states, sites)`` block, which is ``2 * states**2 * sites`` work
    instead of the ``states**3 * sites`` that building one matrix per site would cost. The loop
    is over partitions -- structure, a handful of them -- and never over sites.

    ``transpose`` applies ``P(t).T`` instead, which is what the root-ward pass needs. It is the
    same two products with ``U`` and ``Uinv`` swapped and transposed, never a second
    decomposition.
    """
    out = np.empty_like(child)
    for k, (lam, u, uinv) in enumerate(spec):
        block = blocks[k]
        if not len(block):
            continue
        left, right = (u.T, uinv.T) if transpose else (uinv, u)
        v = left @ child[block].T
        v *= np.exp(np.outer(lam, rate[block] * t))
        out[block] = (right @ v).T
    return np.maximum(out, 0.0)


def _emit(fam: _Family, node: str) -> np.ndarray:
    """A node's own contribution: one state where it was read, every state where it was not."""
    p = np.ones((fam.n_sites, _n_states()))
    codes = fam.emission[node]
    if codes is None:
        return p
    rows = np.flatnonzero(codes >= 0)
    p[rows] = 0.0
    p[rows, codes[rows]] = 1.0
    return p


def _rescale(p: np.ndarray) -> float:
    """Divide each site's vector by its largest entry; return the log of what was taken out.

    Without this a family of any depth underflows: a site's partial likelihood is a product of
    one factor per branch below it. The scale cancels exactly out of the gradient, which is why
    the derivative below never has to track it.
    """
    peak = p.max(axis=1)
    if not np.all(peak > 0):
        return -math.inf
    p /= peak[:, None]
    return float(np.log(peak).sum())


def _down(fam: _Family, spec, t: np.ndarray):
    """Partial likelihoods below every node, rescaled, plus the family log likelihood.

    Each child's propagated partial is kept as well. The root-ward pass needs exactly the same
    products to build its leave-one-out terms, and recomputing them there doubled the number of
    propagations -- the single hottest call in the fit.
    """
    down: dict[str, np.ndarray] = {}
    sent: dict[int, np.ndarray] = {}
    total = 0.0
    for node in fam.order:
        p = _emit(fam, node)
        # Rescale after EVERY child, not once at the end. A node's partial is a product with one
        # factor per child, and a family whose root carries fifty of them underflows inside the
        # loop -- where the final rescaling cannot reach it.
        for child in fam.children[node]:
            edge = fam.edge_index[(node, child)]
            sent[edge] = _propagate(down[child], t[edge], spec, fam.blocks, fam.rate)
            p *= sent[edge]
            taken = _rescale(p)
            if taken == -math.inf:
                return None, None, -math.inf
            total += taken
        taken = _rescale(p)
        if taken == -math.inf:
            return None, None, -math.inf
        total += taken
        down[node] = p
    return down, sent, total


def _branch_optimum(above: np.ndarray, below: np.ndarray, spec, blocks, rate: np.ndarray,
                    current: float) -> float:
    """The exact maximising length for ONE branch, holding every other branch fixed.

    Along a single branch the family's likelihood is a **sum of exponentials in that branch's
    length and nothing else**: with ``P = U exp(lam r t) Uinv``, a site's contribution is
    ``(above U) . (Uinv below) . exp(lam r t)``, and the two dot products do not involve ``t``.
    So the coefficients are formed once, after which evaluating the branch's whole likelihood
    costs O(61) per site instead of the 61x61 matrix product a re-propagation would cost -- a
    1-D search over twenty trial lengths is cheaper than one gradient evaluation.

    That is what makes coordinate ascent the right shape here, and it is also why this is how
    phylogenetic branch lengths are fitted in general rather than by handing every branch at
    once to a quasi-Newton method. See `_fit_branches` for what the latter did to us.
    """
    from scipy.optimize import minimize_scalar

    terms = []
    for k, (lam, u, uinv) in enumerate(spec):
        block = blocks[k]
        if not len(block):
            continue
        coef = (u.T @ above[block].T) * (uinv @ below[block].T)
        terms.append((coef, lam[:, None] * rate[block][None, :]))
    if not terms:
        return current

    def neg(log_t: float) -> float:
        length, total = math.exp(log_t), 0.0
        for coef, exponent in terms:
            site = (coef * np.exp(exponent * length)).sum(axis=0)
            if not np.all(site > 0):
                # The spectral coefficients are signed, so an extreme length can cancel a site
                # to zero or below. That is not a likelihood; score the point far outside the
                # attainable range and let the bounded search stay away from it. A large finite
                # number rather than `inf`, so Brent's parabolic step stays arithmetic.
                return _BAD
            total += float(np.log(site).sum())
        return -total

    res = minimize_scalar(neg, bounds=(math.log(MIN_BRANCH), math.log(MAX_BRANCH)),
                          method="bounded", options={"xatol": 1e-4})
    return float(math.exp(res.x)) if res.fun < _BAD else current


def _sweep(fam: _Family, spec, t: np.ndarray) -> float:
    """One coordinate sweep: replace every branch by its conditional optimum, in place.

    Two traversals, not one per branch. The down pass gives each child's partial likelihood and
    the up pass gives the leave-one-out partial above each parent, which between them are the
    two sides of every branch -- so one pair of passes prices every branch in the family.
    """
    down, sent, total = _down(fam, spec, t)
    if down is None:
        return -math.inf
    up = {fam.order[-1]: np.ones((fam.n_sites, _n_states()))}
    for node in reversed(fam.order):
        kids = fam.children[node]
        if not kids:
            continue
        contrib = [sent[fam.edge_index[(node, c)]] for c in kids]
        # Leave-one-out products by prefix and suffix, so a node with many children costs one
        # pass rather than one product per child.
        # Each running product is rescaled as it is built, for the same reason as `_down`. The
        # scale cancels out of both the gradient ratio and every later product, so dropping it
        # here costs nothing and is what keeps a wide family representable.
        prefix = [np.ones_like(contrib[0])]
        for c in contrib:
            step = prefix[-1] * c
            if _rescale(step) == -math.inf:
                return -math.inf
            prefix.append(step)
        suffix = [np.ones_like(contrib[0])]
        for c in reversed(contrib):
            step = suffix[-1] * c
            if _rescale(step) == -math.inf:
                return -math.inf
            suffix.append(step)
        base = up[node] * _emit(fam, node)
        for i, child in enumerate(kids):
            above = base * prefix[i] * suffix[len(kids) - 1 - i]
            if _rescale(above) == -math.inf:
                return -math.inf
            edge = fam.edge_index[(node, child)]
            # Gauss-Seidel: the new length is used immediately, by the propagation just below
            # and by every branch visited after this one. `down[child]` sits below the child
            # and so does not depend on this branch at all, which is what makes each update
            # exact rather than approximate.
            t[edge] = _branch_optimum(above, down[child], spec, fam.blocks, fam.rate, t[edge])
            up[child] = _propagate(above, t[edge], spec, fam.blocks, fam.rate, transpose=True)
            if _rescale(up[child]) == -math.inf:
                return -math.inf
    return total


def _ascend(objective, x0, span, tol: float):
    """Maximise the outer objective by coordinate ascent, one bounded Brent per parameter.

    **Nelder-Mead was the wrong tool here for the same reason it was wrong for the branches,
    and it failed in the way that is hardest to see: it converged near wherever it started.**
    Measured on 182 published families with omega pinned -- which leaves kappa as the only free
    parameter -- eight fits across omega 0.40 to 0.65 all reported kappa between 1.96 and 2.13
    against a starting value of 2.0, while the two-parameter free fit of the same data reached
    2.5266 and a likelihood 9.0 nats better than any of them. A simplex of one point either
    side of the start, contracting on a tolerance, is not a search.

    That mattered beyond tidiness: `omega_interval` measures its bounds from pinned refits, so
    every profile interval was being read off fits that had barely moved from their starting
    kappa, and a constrained fit losing to the free one no longer meant what the correctness
    check took it to mean.

    Each parameter is searched over its whole admissible range rather than a step around its
    current value, so a sweep cannot be trapped by where it began; sweeps repeat until a whole
    one buys less than `_FATOL`. Every parameter is a logarithm, so `tol` is relative.
    """
    from scipy.optimize import minimize_scalar

    x = np.array(x0, dtype=float)
    best = float(objective(x))
    converged = False
    for _ in range(_MAX_SWEEPS):
        opened = best
        for i in range(len(x)):
            def along(value: float, i=i) -> float:
                trial = x.copy()
                trial[i] = value
                return objective(trial)

            res = minimize_scalar(along, bounds=span[i], method="bounded",
                                  options={"xatol": tol})
            if float(res.fun) < best:
                best, x[i] = float(res.fun), float(res.x)
        if opened - best < _FATOL:
            converged = True
            break
    return x, -best, converged


def _fit_branches(fam: _Family, spec, x0: np.ndarray | None = None):
    """Maximum-likelihood branch lengths for one family, by **coordinate ascent**.

    One sweep is one down pass and one up pass -- the same two traversals a single gradient
    evaluation costs -- during which every branch is replaced by its exact conditional optimum
    (`_branch_optimum`). Sweeps repeat until a whole one buys less than `_FATOL`. Each update
    can only raise the likelihood, so the sequence is monotone and the stopping rule is a
    statement about the answer rather than about the optimiser's internal state.

    **This replaced handing all the branches at once to L-BFGS-B, which failed in three ways
    that each looked like success, and the last of which only a second machine could see.**

    - It stopped after one to three iterations on "relative reduction of f" at points whose
      gradient was still 25 to 45, and where it stopped depended on where it started. The
      visible symptom was a fit with omega pinned at 1.0 **beating** the free fit, which is
      impossible. Optimising ``log(t)`` fixed that much.
    - ``ftol=0.0`` does not switch that stop off, which is what the previous version of this
      docstring claimed. Scipy forwards it as ``factr = ftol / eps``, and at zero the test
      becomes "did this step reduce f at all" -- which a line search that merely fails to make
      progress also satisfies. Every value tried, 0.0 through 2.22e-9, stopped at the same
      point; ``method="TNC"`` from the same start did not, which is what ruled the tolerance
      out as the cause.
    - Raising `MIN_BRANCH` from 1e-6 to 1e-4 made the remaining stall disappear **on one
      machine**. On another BLAS the same 57-branch family stopped 1,429 log units short from a
      start of 1.0, and the start it was meant to converge *to* was itself 866 log units worse
      than that machine's. A quasi-Newton method in 57 dimensions was simply the wrong tool,
      and every bound tuned to hide that was a measurement of the laptop.

    None of it was visible on a family of three sequences, which is what the fixtures had.
    """
    start = fam.init if x0 is None else np.clip(x0, MIN_BRANCH, MAX_BRANCH)
    if not len(start):
        return _down(fam, spec, start)[2], start
    if _loglik(fam, spec, start) == -math.inf and x0 is not None:
        # The likelihood underflows here, so the first sweep would have no partials to form its
        # per-branch coefficients from and would hand the start straight back. Fall through to
        # the data-derived seed rather than reporting -inf, which would poison the panel total
        # silently.
        start = fam.init

    t = np.array(start, dtype=float)
    best = -math.inf
    for _ in range(_MAX_SWEEPS):
        _sweep(fam, spec, t)
        value = _loglik(fam, spec, t)
        if value == -math.inf:
            # Every sweep so far has only raised the likelihood, so this is the first point
            # that is not representable -- which means the previous one is the answer. With no
            # previous one there is nothing to report and the family scores -inf.
            #
            # **Not an exception.** The outer search tries kappa and omega across their whole
            # admissible ranges, and at the far ends of those a deep family genuinely does
            # underflow. Raising from here turned an ordinary bad trial point into a crash of
            # the whole fit. A likelihood that cannot be represented is refused where it is
            # *reported*, in `fit_codon_model`, not where it is merely tried.
            break
        gain, best = value - best, value
        if gain < _FATOL:
            break
    return float(best), t


def _loglik(fam: _Family, spec, t: np.ndarray) -> float:
    """Log likelihood of one family at branch lengths ``t``."""
    return _down(fam, spec, t)[2]


# ---------------------------------------------------------------------------------------------
# The fit.
# ---------------------------------------------------------------------------------------------

_WORKER: dict = {}


def _init_worker(families, pi, weights) -> None:
    """Hand a worker the whole problem ONCE, at startup, not one family per task."""
    from ..cores import configure_runtime

    configure_runtime(blas_threads=1)
    _WORKER.update(families=families, pi=pi, weights=weights)


def _chunk(args):
    """Fit the branch lengths of one contiguous slice of families at one parameter set.

    Every family starts from the same fixed seed, not from its own previous answer. Carrying the
    previous answer forward was measured and **rejected**: it bought 10 % of the wall time on a
    panel shaped like the published one and cost reproducibility, because `pool.map` hands a
    family to whichever worker is free, so which answer it warm-started from depended on the
    worker count. A fit whose result moves with ``n_jobs`` is not a fit, and 10 % does not buy
    that. (It is also the construct that let a constrained fit beat the free one once, when the
    relative-reduction stop was still on -- see `_fit_branches`.)
    """
    lo, hi, kappa, omegas = args
    support, small = _spectra(_WORKER["pi"], kappa, np.asarray(omegas), _WORKER["weights"])
    spec = _expand(small, support)
    total, out = 0.0, []
    for fam in _WORKER["families"][lo:hi]:
        value, t = _fit_branches(fam, spec)
        total += value
        out.append((fam.clone_id, t))
    return total, out


def _tasks(n: int, parts: int):
    """One task per family when pooled. The families already live in the workers, so a task is
    a pair of integers and per-family dispatch costs microseconds against a fit of tens of
    milliseconds.

    **The ceiling is the biggest family, and no dispatch shape can raise it.** Measured on 40
    published IGH families (810 nodes across the panel, the largest 58) at 16 workers: a
    contiguous slice per worker reached 3.01x and one task per family 3.20x. The difference is
    small because the limit is not idle workers waiting behind a slice -- it is that one family
    is an indivisible task worth a large share of the whole step. Per-family dispatch is kept
    because it is the better of the two and does not degrade as the size spread widens; expect
    better scaling on a panel of many similar families and worse on one dominated by a single
    lineage.
    """
    return [(i, i + 1) for i in range(n)] if parts > 1 else [(0, n)]


@dataclass(frozen=True)
class CodonFit:
    """A fitted codon model: one omega per partition, shared across every family.

    ``branch_lengths`` is one array per family, in expected substitutions per codon, indexed as
    that family's ``edges`` rows. ``pi`` has one entry per sense codon, and is 0 for a codon no
    observed sequence carries -- such a state is never entered and never needed, so no
    pseudocount is added to pretend otherwise.
    """

    omega: dict[str, float]
    kappa: float
    log_likelihood: float
    pi: np.ndarray
    partitions: tuple[str, ...]
    branch_lengths: dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    n_families: int = 0
    n_branches: int = 0
    n_codon_sites: int = 0
    n_sites_dropped: int = 0
    n_positions_unweighted: int = 0
    n_sites_per_partition: dict[str, int] = field(default_factory=dict)
    targeting: str = ""
    converged: bool = True

    @property
    def n_parameters(self) -> int:
        """Free parameters: one omega per partition, kappa, and every branch length."""
        return len(self.omega) + 1 + self.n_branches


def _empirical_pi(trees: list[LineageTree], n_codons_cap: int | None) -> np.ndarray:
    _, _, _, _, _, _, sense_of = _structure()
    counts = np.zeros(_n_states())
    for tree in trees:
        seqs = tree.sequences()
        observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
        for node, seq in seqs.items():
            if node != tree.root and not observed.get(node, False):
                continue
            width = min(len(seq), IMGT_V_LENGTH if n_codons_cap is None else n_codons_cap * 3)
            width -= width % 3
            if width < 3:
                continue
            nt = _CODE[np.frombuffer(seq[:width].encode("ascii", "replace"),
                                     dtype=np.uint8)].reshape(-1, 3).astype(np.int64)
            ok = (nt < 4).all(axis=1)
            idx = sense_of[np.where(ok, nt[:, 0] * 16 + nt[:, 1] * 4 + nt[:, 2], 0)]
            np.add.at(counts, idx[ok & (idx >= 0)], 1.0)
    total = counts.sum()
    if not (total > 0):
        raise ValueError("no readable codon in any family; nothing to fit")
    return counts / total


def _as_list(trees) -> list[LineageTree]:
    if isinstance(trees, LineageTree):
        return [trees]
    return list(trees.values()) if isinstance(trees, dict) else list(trees)


def _spectra(pi: np.ndarray, kappa: float, omegas: np.ndarray, weights: np.ndarray):
    """Per-partition spectral decompositions on the support of ``pi``, scaled as one process.

    One global scale, never one per partition: branch lengths are shared across partitions, so
    scaling each partition's generator separately would silently make a unit of branch length
    mean a different thing in the frameworks than in the CDRs.
    """
    support = pi > 0
    pis = pi[support] / pi[support].sum()
    gens = []
    rates = []
    for omega in omegas:
        q = _generator(pi, kappa, float(omega), np.ones(3))[np.ix_(support, support)]
        np.fill_diagonal(q, 0.0)
        np.fill_diagonal(q, -q.sum(axis=1))
        gens.append(q)
        rates.append(_mean_rate(q, pis))
    scale = float(np.average(rates, weights=weights))
    if not (scale > 0):
        raise ValueError("degenerate codon generator: no substitution has positive rate")
    return support, [_spectral(q / scale, pis) for q in gens]


def _expand(spec_support, support):
    """Lift a decomposition on the support back to all 61 states for the pruning arrays."""
    out = []
    idx = np.flatnonzero(support)
    for lam, u, uinv in spec_support:
        big_u = np.zeros((_n_states(), len(lam)))
        big_u[idx] = u
        big_uinv = np.zeros((len(lam), _n_states()))
        big_uinv[:, idx] = uinv
        out.append((lam, big_u, big_uinv))
    return out


def fit_codon_model(trees, *, partition: str = "region",
                    model: TargetingModel | None = None, regions=IMGT_V_REGIONS,
                    max_codons: int | None = None, kappa: float = 2.0,
                    omega: float = 0.4, estimate_kappa: bool = True,
                    fixed: dict[str, float] | None = None, pi=None,
                    tol: float = 1e-3, n_jobs: int = 1) -> CodonFit:
    """Maximum-likelihood codon model over one or many lineage trees.

    ``trees`` is a :class:`~vdjtools.lineage.trees.LineageTree`, a mapping of them, or an
    iterable. Every family contributes its own branch lengths; ``kappa`` and the per-partition
    ``omega`` are shared, which is what makes a repertoire-wide omega estimable from families
    that are individually far too small for one.

    ``fixed`` pins named omegas at given values -- used by :func:`omega_interval` to profile, and
    available directly for a likelihood-ratio test the caller constructs itself. This module
    builds no null and reports no p-value; choosing a null is the caller's call.

    ``n_jobs`` is **worker processes**, not kernel threads: each family's branch-length fit is
    independent given the shared parameters, so the pool hands every worker one contiguous slice
    of the families and the workers keep their own BLAS to one thread. ``0`` takes the allocated
    cores. There is no serial fallback -- a pool that cannot start raises, because a pool that
    quietly runs serially is indistinguishable from a slow one. The answer is identical at every
    ``n_jobs``; only the wall time changes.

    Raises rather than returning a degenerate fit when nothing is readable. A family with no
    usable site is skipped and counted, never silently dropped.
    """
    import multiprocessing as mp

    from ..cores import available_cores, single_threaded_children

    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}; got {partition!r}")
    group = _as_list(trees)
    if not group:
        raise ValueError("no lineage tree to fit")
    pi = _empirical_pi(group, max_codons) if pi is None else np.asarray(pi, dtype=float)
    if pi.shape != (_n_states(),) or not np.all(pi >= 0) or not pi.sum() > 0:
        raise ValueError("pi must be a non-negative distribution over the 61 sense codons")
    pi = pi / pi.sum()

    cap = max_codons if max_codons is not None else IMGT_V_LENGTH // 3
    names = sorted({str(n) for n in _partition_labels(cap, partition, regions)})
    families = []
    for tree in group:
        fam = _prepare(tree, scheme=partition, model=model, regions=regions,
                       max_codons=max_codons, labels=names)
        if fam is not None:
            families.append(fam)
    if not families:
        raise ValueError("no family has a readable codon site; nothing to fit")

    present = sorted({names[k] for fam in families for k in np.unique(fam.part)})
    weights = np.array([sum(int((fam.part == names.index(name)).sum()) for fam in families)
                        for name in names], dtype=float)
    fixed = dict(fixed or {})
    unknown = set(fixed) - set(names)
    if unknown:
        raise ValueError(f"fixed names {sorted(unknown)} are not partitions of {names}")
    free = [n for n in names if n not in fixed and n in present]

    def unpack(x):
        k = math.exp(x[0]) if estimate_kappa else kappa
        values = {name: fixed.get(name, omega) for name in names}
        for i, name in enumerate(free):
            values[name] = math.exp(x[(1 if estimate_kappa else 0) + i])
        return k, np.array([values[name] for name in names])

    # Seed every family's branch lengths once, at the starting parameters, and start every
    # later fit from there. Measured on a panel shaped like the published one (40 families,
    # median 3 nodes, one of 58, 104 codons): 23 inner evaluations per family per outer step
    # from the Hamming-distance guess against 5 from the seed. The seed is a FIXED vector, not
    # the previous outer iterate -- a warm start that moves with the search makes the objective
    # a function of the optimiser's path, which is how a constrained fit once beat the free one.
    _WORKER.clear()
    _WORKER.update(families=families, pi=pi, weights=weights)
    seed_k, seed_omegas = (kappa, np.array([fixed.get(n, omega) for n in names]))
    _, seeded = _chunk((0, len(families), seed_k, tuple(seed_omegas)))
    by_id = dict(seeded)
    for fam in families:
        fam.init = by_id[fam.clone_id]

    state: dict[str, np.ndarray] = {}
    jobs = max(1, min(available_cores() if n_jobs == 0 else int(n_jobs), len(families)))
    pool = None
    if jobs > 1:
        single_threaded_children()
        pool = mp.get_context("spawn").Pool(
            jobs, initializer=_init_worker, initargs=(families, pi, weights))
    chunks = _tasks(len(families), jobs)

    def objective(x) -> float:
        k, omegas = unpack(x)
        if not np.all(np.isfinite(omegas)) or k <= 0:
            return math.inf
        if pool is not None:
            parts = pool.map(_chunk, [(lo, hi, k, tuple(omegas)) for lo, hi in chunks],
                             chunksize=1)
        else:
            _WORKER.update(families=families, pi=pi, weights=weights)
            parts = [_chunk((lo, hi, k, tuple(omegas))) for lo, hi in chunks]
        total = 0.0
        for value, rows in parts:
            total += value
            state.update(rows)
        # A large finite number rather than `inf`: the bounded Brent searches above interpolate
        # a parabola through three trial points, and an infinite one makes that arithmetic nan
        # and the search blind. `_BAD` is far outside any attainable log likelihood.
        return -total if math.isfinite(total) else _BAD

    try:
        x0 = ([math.log(kappa)] if estimate_kappa else []) + [math.log(omega)] * len(free)
        span = ([(math.log(MIN_KAPPA), math.log(MAX_KAPPA))] if estimate_kappa else []) + \
               [(math.log(MIN_OMEGA), math.log(MAX_OMEGA))] * len(free)
        if x0:
            best_x, best, converged = _ascend(objective, x0, span, tol)
        else:
            best_x, best, converged = np.array([]), -objective(np.array([])), True
        if not math.isfinite(best) or best <= -_BAD:
            raise ValueError("no representable likelihood at any parameters tried; at least "
                             "one family is too deep or too divergent to fit")
        k, omegas = unpack(best_x)
        objective(best_x)   # leave `state` holding the branch lengths of the reported optimum
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()

    return CodonFit(
        omega={name: float(v) for name, v in zip(names, omegas) if name in present},
        kappa=float(k), log_likelihood=best, pi=pi, partitions=tuple(present),
        branch_lengths={fam.clone_id: state[fam.clone_id] for fam in families},
        n_families=len(families),
        n_branches=sum(len(fam.edge_index) for fam in families),
        n_codon_sites=sum(fam.n_sites for fam in families),
        n_sites_dropped=sum(fam.n_dropped for fam in families),
        n_positions_unweighted=sum(fam.n_unweighted for fam in families),
        n_sites_per_partition={name: int(weights[names.index(name)]) for name in present},
        targeting=model.name if model is not None else "",
        converged=converged)


#: A cost far outside any attainable negative log likelihood, used where a trial point has no
#: representable one. Finite on purpose: a bounded Brent search interpolates a parabola through
#: three trial points, and an infinite one makes that arithmetic nan and the search blind.
_BAD = 1e30

#: The range kappa is searched over. A transition/transversion ratio below 0.1 or above 20 is
#: not a rate ratio anybody has measured in a vertebrate genome; the bounds exist so each
#: coordinate search has a finite interval, not to express a prior.
MIN_KAPPA, MAX_KAPPA = 0.1, 20.0

#: The range omega is searched over, for the same reason.
MAX_OMEGA = 20.0

#: The smallest omega a profile search will try. Below this the chain is effectively synonymous
#: only, and the likelihood stops distinguishing values.
MIN_OMEGA = 1e-6

#: How many coordinate sweeps a branch-length fit may take. Each one can only raise the
#: likelihood and the published panel's deepest family converges in well under ten; this is a
#: guard against looping, not a budget to spend.
_MAX_SWEEPS = 40

#: Log-likelihood difference, in nats, below which two fits are the same fit. Two hundredths of
#: a nat against the 1.92 that bounds a 95% likelihood interval.
_FATOL = 0.01

#: Log-likelihood drop defining a 95% profile interval for one parameter: half the 0.95 quantile
#: of chi-square with one degree of freedom.
_CHI2 = {0.90: 1.352771, 0.95: 1.920729, 0.99: 3.317448}


def omega_interval(trees, fit: CodonFit, name: str, *, confidence: float = 0.95,
                   max_omega: float = MAX_OMEGA, **kwargs) -> tuple[float | None, float | None]:
    """Profile-likelihood interval for one partition's omega.

    The bound is where twice the log-likelihood drop from the maximum reaches the chi-square
    quantile with one degree of freedom, every other parameter -- kappa, the other omegas and
    every branch length -- re-optimised at each trial value. That is the expensive part: each
    evaluation is a full refit, so an interval costs roughly ten fits per side.

    Bounds are resolved to ``0.01`` in omega, which is finer than the estimate is worth and
    keeps the search to about ten refits a side. A side that never drops far enough before
    ``max_omega`` (or before omega reaches zero) returns ``None`` for that bound. **A bound that was not found is not a bound at the search
    limit**: reporting the limit would turn "the data does not exclude it" into a measurement.
    """
    from scipy.optimize import brentq

    if name not in fit.omega:
        raise ValueError(f"{name!r} is not a fitted partition; have {sorted(fit.omega)}")
    if confidence not in _CHI2:
        raise ValueError(f"confidence must be one of {sorted(_CHI2)}; got {confidence}")
    drop = _CHI2[confidence]
    centre = fit.omega[name]
    opts = dict(kwargs)
    opts.pop("fixed", None)
    opts["kappa"] = fit.kappa

    def refit(value: float) -> float:
        return fit_codon_model(trees, fixed={name: value}, **opts).log_likelihood

    # **The profile is anchored on a refit at the centre, and the caller's recorded likelihood is
    # deliberately not used.** It comes from a free fit; every point of the profile comes from a
    # constrained one, and pinning omega removes a dimension from the outer search, so the two
    # are the results of different optimisations and need not agree. Mixing them made
    # `excess(centre)` positive on the published panel and handed `brentq` a bracket with no sign
    # change -- a crash, which at least is loud, where the same assumption one step further on
    # would have returned a bound measured from the wrong peak. Anchoring here makes
    # `excess(centre)` exactly `-drop`, so the inner end of every bracket has a known sign.
    peak = refit(centre)

    def excess(value: float) -> float:
        return peak - refit(value) - drop

    out: list[float | None] = []
    for direction in (-1, 1):
        edge, inner, step = None, centre, centre
        for _ in range(12):
            step = step / 2 if direction < 0 else step * 2
            value = max(step, MIN_OMEGA) if direction < 0 else min(step, max_omega)
            if excess(value) > 0:
                edge = value
                break
            inner = value
            if direction > 0 and value >= max_omega:
                break
            if direction < 0 and value <= MIN_OMEGA:
                break
        out.append(None if edge is None else
                   float(brentq(excess, min(edge, inner), max(edge, inner), xtol=1e-2)))
    return out[0], out[1]


def codon_selection(trees, *, partition: str = "region", interval: bool = False,
                    confidence: float = 0.95, **kwargs) -> pl.DataFrame:
    """One row per partition: omega, what it rests on, and optionally a profile interval.

    ``omega`` above 1 is positive selection and below 1 purifying, so the no-selection point is
    **1**, not 0 -- unlike :func:`~vdjtools.lineage.selection.selection`'s ``sigma``, whose null
    is 0. The two are not the same number and are not converted into one another here.

    ``interval=False`` by default because the interval costs roughly twenty refits per partition.
    Without it the bound columns are null, which is a hole rather than a zero.
    """
    fit = fit_codon_model(trees, partition=partition, **kwargs)
    rows = []
    for name in fit.partitions:
        lo, hi = (omega_interval(trees, fit, name, confidence=confidence,
                                 partition=partition, **kwargs) if interval else (None, None))
        rows.append({"partition": name, "omega": fit.omega[name],
                     "omega_lower": lo, "omega_upper": hi,
                     "n_codon_sites": fit.n_sites_per_partition.get(name),
                     "kappa": fit.kappa, "log_likelihood": fit.log_likelihood,
                     "n_families": fit.n_families, "n_branches": fit.n_branches,
                     "n_sites_dropped": fit.n_sites_dropped,
                     "n_positions_unweighted": fit.n_positions_unweighted,
                     "targeting": fit.targeting, "converged": fit.converged,
                     "estimator": "codon_ml"})
    return pl.DataFrame(rows, schema={
        "partition": pl.String, "omega": pl.Float64, "omega_lower": pl.Float64,
        "omega_upper": pl.Float64, "n_codon_sites": pl.Int64, "kappa": pl.Float64,
        "log_likelihood": pl.Float64, "n_families": pl.Int64, "n_branches": pl.Int64,
        "n_sites_dropped": pl.Int64, "n_positions_unweighted": pl.Int64,
        "targeting": pl.String, "converged": pl.Boolean, "estimator": pl.String}).sort("partition")
