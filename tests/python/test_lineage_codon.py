"""The codon substitution likelihood: structure, pruning, gradients, and what it recovers."""
import math
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from scipy.linalg import expm

from vdjtools.lineage import codon as C
from vdjtools.lineage.codon import (codon_rate_matrix, codon_selection, fit_codon_model,
                                    omega_interval, sense_codons)
from vdjtools.lineage.trees import LineageTree, lineage_tree

SENSE_CODONS = sense_codons()
CODONS = np.array(SENSE_CODONS)


def star(germline: str, children: list[str], clone_id: str = "S") -> LineageTree:
    """A tree with a known topology: the germline and one branch per child.

    Built directly rather than inferred, so a test of the estimator is not also a test of tree
    reconstruction -- the two fail in different places and must be separable.
    """
    nodes = [{"node_id": "germline", "sequence": germline, "observed": False, "depth": 0,
              "distance_from_root": 0}]
    edges = []
    for i, seq in enumerate(children):
        nodes.append({"node_id": f"s{i}", "sequence": seq, "observed": True, "depth": 1,
                      "distance_from_root": 1})
        edges.append({"parent": "germline", "child": f"s{i}", "distance": 1})
    return LineageTree(
        clone_id,
        pl.DataFrame(nodes, schema={"node_id": pl.String, "sequence": pl.String,
                                    "observed": pl.Boolean, "depth": pl.Int64,
                                    "distance_from_root": pl.Int64}),
        pl.DataFrame(edges, schema={"parent": pl.String, "child": pl.String,
                                    "distance": pl.Int64}),
        "simulated")


def simulate(rng, pi, kappa, omega, n_codons, n_children, t):
    """Draw a star family under a known codon model. Returns the germline and the children."""
    p = expm(codon_rate_matrix(pi, kappa, omega) * t)
    germ = rng.choice(len(SENSE_CODONS), size=n_codons, p=pi)
    kids = ["".join(CODONS[[rng.choice(len(SENSE_CODONS), p=p[g]) for g in germ]])
            for _ in range(n_children)]
    return "".join(CODONS[germ]), kids


@pytest.fixture(scope="module")
def pi():
    return np.random.default_rng(7).dirichlet(np.ones(len(SENSE_CODONS)) * 4)


# -- the rate matrix ---------------------------------------------------------------------------

def test_the_genetic_code_is_ardas_and_there_are_sixty_one_sense_codons():
    assert len(sense_codons()) == 61
    assert "TAA" not in SENSE_CODONS and "TAG" not in SENSE_CODONS and "TGA" not in SENSE_CODONS
    assert SENSE_CODONS == tuple(sorted(SENSE_CODONS))


@pytest.mark.parametrize("kappa,omega", [(1.0, 1.0), (2.5, 0.3), (4.0, 2.0)])
def test_the_generator_is_a_generator_and_is_reversible(pi, kappa, omega):
    q = codon_rate_matrix(pi, kappa, omega)
    off = q - np.diag(np.diag(q))
    assert (off >= -1e-15).all(), "off-diagonal rates are non-negative"
    assert np.allclose(q.sum(axis=1), 0, atol=1e-12), "rows sum to zero"
    assert np.allclose(pi @ q, 0, atol=1e-13), "pi is stationary"
    assert np.allclose(pi[:, None] * q, (pi[:, None] * q).T, atol=1e-14), "detailed balance"
    assert abs(float(-(pi * np.diag(q)).sum()) - 1) < 1e-12, "one substitution per unit length"


def test_codons_two_steps_apart_have_rate_zero(pi):
    q = codon_rate_matrix(pi, 2.0, 0.5)
    i, j = SENSE_CODONS.index("GCT"), SENSE_CODONS.index("TTA")
    assert q[i, j] == 0.0
    assert q[i, SENSE_CODONS.index("GTT")] > 0.0


def test_omega_scales_only_the_replacement_rates(pi):
    low, high = codon_rate_matrix(pi, 2.0, 0.2), codon_rate_matrix(pi, 2.0, 2.0)
    syn = (SENSE_CODONS.index("GCT"), SENSE_CODONS.index("GCC"))     # Ala -> Ala
    rep = (SENSE_CODONS.index("GCT"), SENSE_CODONS.index("CCT"))     # Ala -> Pro
    assert high[rep] / low[rep] > high[syn] / low[syn]


def test_the_spectral_form_reproduces_the_matrix_exponential(pi):
    q = codon_rate_matrix(pi, 2.5, 0.4)
    lam, u, uinv = C._spectral(q, pi)
    for t in (0.0, 0.05, 0.5, 3.0):
        p = u @ np.diag(np.exp(lam * t)) @ uinv
        assert np.allclose(p, expm(q * t), atol=1e-9)
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-9)


def test_a_rate_matrix_of_the_wrong_width_is_refused():
    with pytest.raises(ValueError, match="one entry per sense codon"):
        codon_rate_matrix(np.ones(20) / 20, 2.0, 1.0)


# -- pruning -----------------------------------------------------------------------------------

def _spec_for(trees, pi, kappa, omega, n_codons):
    support, small = C._spectra(pi, kappa, np.array([omega]), np.array([float(n_codons)]))
    return C._expand(small, support)


def test_pruning_reproduces_a_direct_product_over_edges_when_every_node_is_observed():
    germ = "GCTACCGGT"
    tree = lineage_tree(["GCTACCGGT", "GCTCCCGGT", "GATACCGAT"], germ,
                        ids=["a", "b", "c"], clone_id="F", method="mst")
    fam = C._prepare(tree, scheme="single", model=None, regions=None, max_codons=3,
                     labels=["all"])
    pi = C._empirical_pi([tree], 3)
    spec = _spec_for([tree], pi, 2.0, 0.4, 3)
    t = np.array([0.1, 0.2])[:len(fam.edge_index)]
    got = C._loglik(fam, spec, t)

    support = pi > 0
    q = C._generator(pi, 2.0, 0.4, np.ones(3))[np.ix_(support, support)]
    np.fill_diagonal(q, 0.0)
    np.fill_diagonal(q, -q.sum(axis=1))
    pis = pi[support] / pi[support].sum()
    q /= C._mean_rate(q, pis)
    back = {g: k for k, g in enumerate(np.flatnonzero(support))}
    index = {c: i for i, c in enumerate(SENSE_CODONS)}
    seqs = tree.sequences()
    want = 0.0
    for (parent, child), e in fam.edge_index.items():
        p = expm(q * t[e])
        for s in range(3):
            i = back[index[seqs[parent][3 * s:3 * s + 3]]]
            j = back[index[seqs[child][3 * s:3 * s + 3]]]
            want += math.log(p[i, j])
    assert got == pytest.approx(want, abs=1e-9)


def test_an_inferred_node_is_integrated_over_rather_than_conditioned_on():
    """Brute force over every state of every inferred node, site by site."""
    germ = "GCTACCGGTTTAAGC"
    members = ["GCTACCGGTTTAAGC", "GCTCCCGGTTTAAGC", "GATACCGATTTAAGC",
               "GATACCGGTTTAAGC", "GCTCCCGGTTTAAGT", "GATCCCGATTTAAGC"]
    tree = lineage_tree(members, germ, ids=list("abcdef"), clone_id="F", method="nj")
    observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
    inferred = [n for n, o in observed.items() if not o and n != tree.root]
    assert inferred, "the fixture must contain inferred nodes or it tests nothing"

    fam = C._prepare(tree, scheme="single", model=None, regions=None, max_codons=5,
                     labels=["all"])
    pi = C._empirical_pi([tree], 5)
    spec = _spec_for([tree], pi, 2.0, 0.4, 5)
    t = np.random.default_rng(1).uniform(0.02, 0.4, len(fam.edge_index))
    got = C._loglik(fam, spec, t)

    support = pi > 0
    q = C._generator(pi, 2.0, 0.4, np.ones(3))[np.ix_(support, support)]
    np.fill_diagonal(q, 0.0)
    np.fill_diagonal(q, -q.sum(axis=1))
    pis = pi[support] / pi[support].sum()
    q /= C._mean_rate(q, pis)
    n_states = q.shape[0]
    back = {g: k for k, g in enumerate(np.flatnonzero(support))}
    index = {c: i for i, c in enumerate(SENSE_CODONS)}
    seqs, p_of = tree.sequences(), {e: expm(q * t[e]) for e in range(len(t))}
    known = {n for n, o in observed.items() if o} | {tree.root}
    want = 0.0
    for s in range(5):
        acc = 0.0
        for assignment in np.ndindex(*([n_states] * len(inferred))):
            state = {n: back[index[seqs[n][3 * s:3 * s + 3]]] for n in known}
            state.update(dict(zip(inferred, assignment)))
            p = 1.0
            for (parent, child), e in fam.edge_index.items():
                p *= p_of[e][state[parent], state[child]]
                if p == 0.0:
                    break
            acc += p
        want += math.log(acc)
    assert got == pytest.approx(want, abs=1e-8)


def test_an_inferred_nodes_own_sequence_is_never_read():
    """Rewriting a reconstruction must not move the likelihood: it is not data."""
    germ = "GCTACCGGTTTAAGC"
    members = ["GCTCCCGGTTTAAGC", "GATACCGATTTAAGC", "GATACCGGTTTAAGC", "GCTCCCGGTTTAAGT"]
    tree = lineage_tree(members, germ, ids=list("abcd"), clone_id="F", method="nj")
    observed = dict(zip(tree.nodes["node_id"].to_list(), tree.nodes["observed"].to_list()))
    inferred = [n for n, o in observed.items() if not o and n != tree.root]
    assert inferred

    pi = C._empirical_pi([tree], 5)
    spec = _spec_for([tree], pi, 2.0, 0.4, 5)
    fam = C._prepare(tree, scheme="single", model=None, regions=None, max_codons=5,
                     labels=["all"])
    t = np.full(len(fam.edge_index), 0.1)
    before = C._loglik(fam, spec, t)

    scrambled = tree.nodes.with_columns(
        pl.when(pl.col("node_id") == inferred[0]).then(pl.lit("TTTTTTTTTTTTTTT"))
        .otherwise(pl.col("sequence")).alias("sequence"))
    other = LineageTree(tree.clone_id, scrambled, tree.edges, tree.method)
    fam2 = C._prepare(other, scheme="single", model=None, regions=None, max_codons=5,
                      labels=["all"])
    assert C._loglik(fam2, spec, t) == pytest.approx(before, abs=1e-12)


def test_each_branch_optimum_is_the_real_optimum_of_the_whole_family():
    """`_branch_optimum` against a brute-force scan of the family's own likelihood.

    This replaces a finite-difference check on an analytic gradient that nothing calls any
    more, and it is the stronger test: it validates the up-pass partial above the branch, the
    down-pass partial below it, and the sum-of-exponentials algebra, by the one claim the fit
    actually relies on -- that the length it picks maximises the whole family's likelihood with
    every other branch held where it is.
    """
    germ = "GCTACCGGTTTAAGCCAGGTG"
    members = ["GCTCCCGGTTTAAGCCAGGTG", "GATACCGATTTAAGCCAGGTG", "GATACCGGTTTAAGCCAGGTC",
               "GCTCCCGGTTTAAGTCAGGTG"]
    tree = lineage_tree(members, germ, ids=list("abcd"), clone_id="F", method="nj")
    fam = C._prepare(tree, scheme="single", model=None, regions=None, max_codons=7,
                     labels=["all"])
    spec = _spec_for([tree], C._empirical_pi([tree], 7), 2.3, 0.6, 7)
    t = np.random.default_rng(3).uniform(0.05, 0.3, len(fam.edge_index))

    # Sweep to a fixed point first. One Gauss-Seidel pass optimises each branch against the
    # values its successors still had, so the configuration is only coordinate-wise optimal
    # once the sweeps stop moving it.
    chosen = np.array(t)
    for _ in range(60):
        C._sweep(fam, spec, chosen)
    grid = np.exp(np.linspace(math.log(C.MIN_BRANCH), math.log(C.MAX_BRANCH), 400))
    for e in range(len(t)):
        held = np.array(chosen)
        scanned = max(grid, key=lambda v: C._loglik(fam, spec, np.where(
            np.arange(len(t)) == e, v, held)))
        best = C._loglik(fam, spec, np.where(np.arange(len(t)) == e, scanned, held))
        assert C._loglik(fam, spec, held) >= best - 1e-4, f"branch {e} is not at its optimum"


def test_a_wide_family_stays_representable(pi):
    """A node's partial is a product with one factor per child, and real families are wide.

    The published panel's largest family has 58 nodes. Rescaling once per node is not enough --
    the product underflows *inside* the child loop, where the final rescaling cannot reach it,
    and a sweep then has no partials to price its branches from.
    """
    rng = np.random.default_rng(2026)
    germ, kids = simulate(rng, pi, 2.0, 0.4, 30, 60, 0.2)
    fam = C._prepare(star(germ, kids), scheme="single", model=None, regions=None,
                     max_codons=30, labels=["all"])
    support, small = C._spectra(pi, 2.0, np.array([0.4]), np.array([30.0]))
    spec = C._expand(small, support)
    for t0 in (0.01, 0.2, 5.0):
        t = np.full(len(fam.edge_index), t0)
        assert math.isfinite(C._sweep(fam, spec, t)), f"likelihood underflowed at t={t0}"
        assert math.isfinite(C._loglik(fam, spec, t))
        assert np.all(t > C.MIN_BRANCH), f"every branch collapsed at t={t0}"


@pytest.fixture(scope="module")
def recovered(pi):
    rng = np.random.default_rng(20261217)
    germ, kids = simulate(rng, pi, kappa=2.5, omega=0.35, n_codons=90, n_children=25, t=0.3)
    tree = star(germ, kids)
    return fit_codon_model(tree, partition="single", max_codons=90, regions=None, pi=pi)


def test_the_fit_recovers_a_simulated_omega(recovered):
    assert recovered.omega["all"] == pytest.approx(0.35, rel=0.30)


def test_the_fit_recovers_a_simulated_kappa(recovered):
    assert recovered.kappa == pytest.approx(2.5, rel=0.40)


def test_the_fit_recovers_the_simulated_branch_length(recovered):
    assert recovered.branch_lengths["S"].mean() == pytest.approx(0.3, rel=0.30)


def test_the_fit_reports_what_it_rests_on(recovered):
    assert recovered.n_families == 1
    assert recovered.n_branches == 25
    assert recovered.n_codon_sites == 90
    assert recovered.n_sites_dropped == 0
    assert recovered.n_positions_unweighted == 0, "no targeting model, so nothing fell back"
    assert recovered.n_parameters == 1 + 1 + 25


def test_two_regions_with_different_pressure_come_apart(pi):
    """Half the sites simulated under purifying selection, half under positive."""
    rng = np.random.default_rng(99)
    germ_a, kids_a = simulate(rng, pi, 2.0, 0.15, 60, 20, 0.3)
    germ_b, kids_b = simulate(rng, pi, 2.0, 1.60, 60, 20, 0.3)
    tree = star(germ_a + germ_b, [a + b for a, b in zip(kids_a, kids_b)])
    regions = (("fwr1", 1, 180), ("cdr1", 181, 360))
    fit = fit_codon_model(tree, partition="region", regions=regions, max_codons=120, pi=pi)
    assert fit.omega["fwr1"] < 0.5 < fit.omega["cdr1"]


def test_a_targeting_model_changes_the_site_rates_and_is_named(pi):
    from vdjtools.lineage.targeting import TargetingModel

    contexts = pl.DataFrame({"context_5mer": ["".join(c) for c in
                                              np.array(list("ACGT"))[
                                                  np.indices((4,) * 5).reshape(5, -1).T]],
                             "mutability": None})
    rng = np.random.default_rng(5)
    contexts = contexts.with_columns(
        pl.Series("mutability", rng.uniform(0.2, 3.0, contexts.height)))
    model = TargetingModel("panel", contexts,
                           pl.DataFrame({"context_5mer": ["AAAAA"], "to_base": ["C"]}))
    germ, kids = simulate(np.random.default_rng(11), pi, 2.0, 0.4, 40, 6, 0.2)
    tree = star(germ, kids)
    flat = C._prepare(tree, scheme="single", model=None, regions=None, max_codons=40,
                      labels=["all"])
    weighted = C._prepare(tree, scheme="single", model=model, regions=None, max_codons=40,
                          labels=["all"])
    assert np.allclose(flat.rate, 1.0)
    assert not np.allclose(weighted.rate, 1.0)
    assert weighted.rate.mean() == pytest.approx(1.0), "site rates are relative, mean one"
    # Four positions at each end have no full 5-mer context and take the declared fallback.
    assert weighted.n_unweighted == 4
    fit = fit_codon_model(tree, partition="single", model=model, regions=None, max_codons=40,
                          pi=pi)
    assert fit.targeting == "panel"
    assert fit.n_positions_unweighted == 4


def test_the_pool_changes_the_wall_time_and_nothing_else(pi):
    """Workers are an implementation detail; a fit whose answer depends on them is a bug.

    Each family's branch-length fit is independent given the shared parameters, so the pool
    splits the families and nothing else. If this ever drifts, the pool has started influencing
    the number rather than only how long it takes to get it.
    """
    rng = np.random.default_rng(606)
    trees = []
    for i in range(6):
        germ, kids = simulate(rng, pi, 2.0, 0.4, 30, 4, 0.2)
        trees.append(star(germ, kids, clone_id=f"F{i}"))
    opts = dict(partition="single", regions=None, max_codons=30, pi=pi)
    serial = fit_codon_model(trees, n_jobs=1, **opts)
    parallel = fit_codon_model(trees, n_jobs=3, **opts)
    assert parallel.omega["all"] == serial.omega["all"]
    assert parallel.kappa == serial.kappa
    assert parallel.log_likelihood == serial.log_likelihood
    for name, value in serial.branch_lengths.items():
        assert np.array_equal(parallel.branch_lengths[name], value)


# -- what it refuses, drops and masks -----------------------------------------------------------

def test_a_stop_codon_in_an_observed_node_drops_the_site_and_is_counted():
    germ = "GCTACCGGTTTA"
    tree = star(germ, ["GCTACCGGTTTA", "GCTTAAGGTTTA"])
    fam = C._prepare(tree, scheme="single", model=None, regions=None, max_codons=4,
                     labels=["all"])
    assert fam.n_sites == 3 and fam.n_dropped == 1


def test_an_ambiguous_codon_is_missing_at_that_node_rather_than_dropping_the_site():
    germ = "GCTACCGGTTTA"
    tree = star(germ, ["GCTACCGGTTTA", "GCTNNNGGTTTA"])
    fam = C._prepare(tree, scheme="single", model=None, regions=None, max_codons=4,
                     labels=["all"])
    assert fam.n_sites == 4 and fam.n_dropped == 0
    assert fam.emission["s1"][1] == -1, "the unread codon is recorded as unread"
    assert np.allclose(C._emit(fam, "s1")[1], 1.0), "unread is every state, not one of them"
    assert C._emit(fam, "s0")[1].sum() == 1.0


def test_a_germline_gap_drops_the_site():
    tree = star("GCT...GGTTTA", ["GCTACCGGTTTA", "GCTACCGGTTTA"])
    fam = C._prepare(tree, scheme="single", model=None, regions=None, max_codons=4,
                     labels=["all"])
    assert fam.n_sites == 3 and fam.n_dropped == 1


def test_a_codon_spanning_two_regions_is_refused():
    with pytest.raises(ValueError, match="spans two regions"):
        C._partition_labels(4, "region", (("fwr1", 1, 4), ("cdr1", 5, 12)))


def test_an_unknown_partition_scheme_is_refused():
    tree = star("GCTACC", ["GCTACC"])
    with pytest.raises(ValueError, match="partition must be one of"):
        fit_codon_model(tree, partition="per-codon")


def test_a_fixed_name_that_is_not_a_partition_is_refused():
    tree = star("GCTACC", ["GCTGCC"])
    with pytest.raises(ValueError, match="are not partitions"):
        fit_codon_model(tree, partition="single", regions=None, max_codons=2,
                        fixed={"cdr3": 1.0})


def test_fitting_nothing_is_refused():
    with pytest.raises(ValueError, match="no lineage tree"):
        fit_codon_model([])


def test_a_family_with_no_readable_site_is_refused_rather_than_fitted():
    tree = star("NNNNNN", ["NNNNNN"])
    with pytest.raises(ValueError, match="no readable codon|nothing to fit"):
        fit_codon_model(tree, partition="single", regions=None, max_codons=2)


def test_a_fixed_omega_is_held_and_lowers_the_likelihood(pi):
    rng = np.random.default_rng(31)
    germ, kids = simulate(rng, pi, 2.0, 0.3, 50, 10, 0.25)
    tree = star(germ, kids)
    free = fit_codon_model(tree, partition="single", regions=None, max_codons=50, pi=pi)
    held = fit_codon_model(tree, partition="single", regions=None, max_codons=50, pi=pi,
                           fixed={"all": 1.0})
    assert held.omega["all"] == 1.0
    assert held.log_likelihood < free.log_likelihood


def test_the_branch_length_fit_does_not_depend_on_where_it_starts(pi):
    """The guard for the bug this module was written around twice.

    On the branch length itself L-BFGS-B stopped after one to three iterations at points whose
    gradient was still 25 to 45, so the answer was whatever the optimiser happened to be handed
    -- which made a *constrained* fit beat the free one and a profile over omega non-monotone.
    In log space every start reaches the same optimum, and that is what this pins.
    """
    rng = np.random.default_rng(31)
    germ, kids = simulate(rng, pi, 2.0, 0.3, 50, 10, 0.25)
    fam = C._prepare(star(germ, kids), scheme="single", model=None, regions=None,
                     max_codons=50, labels=["all"])
    support, small = C._spectra(pi, 2.0, np.array([0.3]), np.array([50.0]))
    spec = C._expand(small, support)
    values = [C._fit_branches(fam, spec, np.full(len(fam.edge_index), s))[0]
              for s in (0.02, 0.1, 0.25, 0.5)]
    assert max(values) - min(values) < 1e-3, f"start-dependent optimum: {values}"
    assert values[0] == pytest.approx(C._fit_branches(fam, spec)[0], abs=1e-3)


def test_the_free_fit_is_never_beaten_by_a_constrained_one(pi):
    """A fit whose omega is pinned cannot exceed one that is free to choose the same value."""
    rng = np.random.default_rng(44)
    germ, kids = simulate(rng, pi, 2.0, 0.5, 40, 8, 0.25)
    tree = star(germ, kids)
    free = fit_codon_model(tree, partition="single", regions=None, max_codons=40, pi=pi)
    for held in (0.1, 0.5, 1.0, 2.0):
        other = fit_codon_model(tree, partition="single", regions=None, max_codons=40, pi=pi,
                                fixed={"all": held})
        assert other.log_likelihood <= free.log_likelihood + 1e-6, held


# -- the interval ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def interval_case(pi):
    rng = np.random.default_rng(1234)
    germ, kids = simulate(rng, pi, 2.0, 0.3, 40, 8, 0.3)
    tree = star(germ, kids)
    fit = fit_codon_model(tree, partition="single", regions=None, max_codons=40, pi=pi)
    return tree, fit


def test_the_profile_interval_brackets_the_estimate(interval_case, pi):
    tree, fit = interval_case
    lo, hi = omega_interval(tree, fit, "all", partition="single", regions=None,
                            max_codons=40, pi=pi)
    assert lo is not None and hi is not None
    assert lo < fit.omega["all"] < hi


def test_a_wider_confidence_gives_a_wider_interval(interval_case, pi):
    tree, fit = interval_case
    opts = dict(partition="single", regions=None, max_codons=40, pi=pi)
    narrow = omega_interval(tree, fit, "all", confidence=0.90, **opts)
    wide = omega_interval(tree, fit, "all", confidence=0.99, **opts)
    assert wide[0] < narrow[0] and narrow[1] < wide[1]


def test_an_unfitted_partition_has_no_interval(interval_case):
    tree, fit = interval_case
    with pytest.raises(ValueError, match="not a fitted partition"):
        omega_interval(tree, fit, "cdr2")


def test_an_unsupported_confidence_is_refused(interval_case):
    tree, fit = interval_case
    with pytest.raises(ValueError, match="confidence must be one of"):
        omega_interval(tree, fit, "all", confidence=0.5)


# -- the table ---------------------------------------------------------------------------------

def test_codon_selection_returns_one_row_per_partition_with_the_estimator_named(pi):
    rng = np.random.default_rng(77)
    germ, kids = simulate(rng, pi, 2.0, 0.4, 60, 8, 0.25)
    regions = (("fwr1", 1, 90), ("cdr1", 91, 180))
    out = codon_selection(star(germ, kids), partition="region", regions=regions,
                          max_codons=60, pi=pi)
    assert out["partition"].to_list() == ["cdr1", "fwr1"]
    assert out["estimator"].unique().to_list() == ["codon_ml"]
    assert out["n_codon_sites"].to_list() == [30, 30]
    assert out["n_branches"].to_list() == [8, 8]
    assert out["omega"].null_count() == 0


def test_without_an_interval_the_bounds_are_holes_rather_than_zeros(pi):
    rng = np.random.default_rng(78)
    germ, kids = simulate(rng, pi, 2.0, 0.4, 40, 6, 0.25)
    out = codon_selection(star(germ, kids), partition="single", regions=None,
                          max_codons=40, pi=pi)
    assert out["omega_lower"].null_count() == out.height
    assert out["omega_upper"].null_count() == out.height


def test_a_deep_family_reaches_one_optimum_from_every_start(pi):
    """Start independence on a family big enough to break it.

    The small-tree version of this test passes against two faults it cannot see. L-BFGS-B's
    relative-reduction stop is not switched off by ``ftol=0``, and its first step from a long
    starting branch is a projection onto the bounds -- which, while the lower bound was 1e-6,
    landed in a region where the transfer matrix's two-substitution entries cancel to zero and
    the likelihood is -inf. A line search handed an infinite objective cannot back out, so the
    fit returned its own starting point and called it convergence: 417 log units short, with a
    projected gradient of 14.5. Neither shows on a family of three sequences.
    """
    rng = np.random.default_rng(3)
    germline = "".join(rng.choice(["GCT", "ACT", "GGT", "AAG", "CTG", "TTC"], 104))
    kids = []
    for _ in range(57):
        seq = list(germline)
        for _ in range(40):
            seq[int(rng.integers(0, 312))] = str(rng.choice(list("ACGT")))
        kids.append("".join(seq))
    fam = C._prepare(star(germline, kids), scheme="single", model=None,
                     regions=C.IMGT_V_REGIONS, max_codons=None, labels=["all"])
    support, small = C._spectra(pi, 2.0, np.array([0.4]), np.array([float(fam.n_sites)]))
    spec = C._expand(small, support)

    seeded = C._fit_branches(fam, spec)[0]
    for start in (C.MIN_BRANCH, 1e-3, 0.05, 0.25, 1.0, C.MAX_BRANCH / 2):
        value, t = C._fit_branches(fam, spec, np.full(len(fam.edge_index), start))
        assert value == pytest.approx(seeded, abs=1e-4), f"start {start} reached {value}"
        assert np.all(t > C.MIN_BRANCH)


def test_a_start_whose_likelihood_underflows_falls_back_to_the_seed(pi):
    """-inf at the start is not an answer, and must not be reported as one.

    A zero gradient beside an infinite value tells the optimiser it is at a stationary point,
    so it hands the start straight back -- and that -inf then sums into the panel's total and
    takes the whole fit with it, silently.
    """
    fam = C._prepare(star("GCTACTGGTAAGCTGTTC", ["GCTACTGGTAAGCTGTTC"] * 2), scheme="single",
                     model=None, regions=C.IMGT_V_REGIONS, max_codons=None, labels=["all"])
    support, small = C._spectra(pi, 2.0, np.array([0.4]), np.array([float(fam.n_sites)]))
    spec = C._expand(small, support)
    value, _ = C._fit_branches(fam, spec, np.full(len(fam.edge_index), 1e-300))
    assert math.isfinite(value)


def test_a_profile_interval_survives_a_fit_that_is_not_quite_the_peak(pi):
    """The profile is measured against the best likelihood observed, not the one handed in.

    Pinning omega removes a dimension from the outer search, so a constrained refit at the free
    fit's own omega can land either side of it. Taking the caller's number on faith put the
    centre above the threshold and handed `brentq` a bracket with no sign change -- which is how
    this surfaced, on the published panel rather than on a fixture.
    """
    rng = np.random.default_rng(11)
    trees = []
    for i in range(4):
        germ, kids = simulate(rng, pi, 2.0, 0.4, 24, 6, 0.25)
        trees.append(star(germ, kids, clone_id=f"F{i}"))
    fit = fit_codon_model(trees, partition="single")
    inflated = replace(fit, log_likelihood=fit.log_likelihood + 50.0)
    lo, hi = omega_interval(trees, inflated, "all", partition="single")
    assert lo is None or lo < fit.omega["all"]
    assert hi is None or hi > fit.omega["all"]


def test_a_fit_pinned_at_the_free_optimum_reproduces_the_free_fit(pi):
    """Pinning omega at the value the free fit chose must reproduce the free fit.

    The two differ only in whether omega is searched, so at the free fit's own omega they are
    the same problem and must land in the same place. **Nelder-Mead did not**: on 182 published
    families, every omega-pinned fit reported kappa between 1.96 and 2.13 against its 2.0
    start, while the free fit of the same data reached 2.5266 and beat all of them by 9.0 nats.
    That is invisible in the free fit alone, and it silently corrupted every profile interval,
    which is measured entirely from pinned refits.
    """
    rng = np.random.default_rng(404)
    trees = []
    for i in range(3):
        germ, kids = simulate(rng, pi, 3.0, 0.5, 30, 7, 0.3)
        trees.append(star(germ, kids, clone_id=f"F{i}"))
    free = fit_codon_model(trees, partition="single", regions=None, max_codons=30, pi=pi)
    pinned = fit_codon_model(trees, partition="single", regions=None, max_codons=30, pi=pi,
                             fixed={"all": free.omega["all"]})
    assert pinned.log_likelihood == pytest.approx(free.log_likelihood, abs=0.05)
    assert pinned.kappa == pytest.approx(free.kappa, rel=0.05)
