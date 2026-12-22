"""The clonal likelihood ratio: what it is made of, and what it refuses.

The ratio is three :func:`~vdjtools.model.weighted.pgen_weighted` calls and no new mathematics,
so the tests that matter here are the identities that say so -- the joint really is the
elementwise product, the batch really is the loop -- plus the refusals that keep a measurement
from being replaced by a default.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from vdjtools.lineage import junction_log_lr, lr_pairs, markov_threshold, sequence_distances
from vdjtools.model import load_bundled, pgen_weighted, substitution_weights
from vdjtools.model.generate import generate

BASES = "ACGT"


def _pool(locus: str = "IGH", n: int = 2000, seed: int = 2):
    model = load_bundled(locus)
    by_length: dict[int, list] = {}
    for row in generate(model, n, productive_only=True, seed=seed).iter_rows(named=True):
        junction = row["junction_nt"]
        if len(junction) % 3 or set(junction) - set(BASES):
            continue
        by_length.setdefault(len(junction), []).append(
            (junction, row["v_call"], row["j_call"])
        )
    length = max(by_length, key=lambda k: len(by_length[k]))
    return model, length, by_length[length]


def _mutate(rng, junction: str, k: int) -> str:
    out = list(junction)
    for position in rng.choice(len(junction), size=k, replace=False):
        out[position] = rng.choice([b for b in BASES if b != out[position]])
    return "".join(out)


def test_the_threshold_depends_on_the_search_and_nothing_else():
    """Markov's inequality on a ratio whose null expectation is 1 -- no prevalence is fitted."""
    assert markov_threshold(1000, 0.05) == pytest.approx(
        math.log(1000 * 999 / 2) - math.log(0.05)
    )
    assert markov_threshold(10_000) > markov_threshold(1000)   # a wider search demands more
    assert markov_threshold(1000, 0.01) > markov_threshold(1000, 0.05)
    with pytest.raises(ValueError):
        markov_threshold(1)
    with pytest.raises(ValueError):
        markov_threshold(100, alpha=0.0)


def test_the_joint_term_is_the_elementwise_product_of_the_two_emission_matrices():
    """One shared ancestor earns the product of the weights each sequence gives it."""
    model, length, pool = _pool()
    rng = np.random.default_rng(0)
    ancestor, v_call, j_call = pool[0]
    a, b = _mutate(rng, ancestor, 3), _mutate(rng, ancestor, 4)
    wa = substitution_weights(a, 3 / length)
    wb = substitution_weights(b, 4 / length)
    expected = (
        math.log(pgen_weighted(model, wa * wb, v_call, j_call))
        - math.log(pgen_weighted(model, wa, v_call, j_call))
        - math.log(pgen_weighted(model, wb, v_call, j_call))
    )
    got = junction_log_lr(
        model, a, b, distance_a=3 / length, distance_b=4 / length, v=v_call, j=j_call
    )
    assert got == pytest.approx(expected, rel=1e-12)


def test_clonal_pairs_clear_the_threshold_and_unrelated_ones_do_not():
    model, length, pool = _pool()
    rng = np.random.default_rng(1)
    threshold = markov_threshold(1000)
    clonal, unrelated = [], []
    for k in range(8):
        ancestor, v_call, j_call = pool[k]
        clonal.append(junction_log_lr(
            model, _mutate(rng, ancestor, 3), _mutate(rng, ancestor, 4),
            distance_a=3 / length, distance_b=4 / length, v=v_call, j=j_call,
        ))
        a, b = pool[2 * k][0], pool[2 * k + 1][0]
        unrelated.append(junction_log_lr(
            model, _mutate(rng, a, 3), _mutate(rng, b, 4),
            distance_a=3 / length, distance_b=4 / length,
        ))
    assert min(clonal) > threshold > max(unrelated)


def test_the_batch_is_the_per_pair_loop():
    model, length, pool = _pool()
    rng = np.random.default_rng(5)
    ancestor, v_call, j_call = pool[0]
    junctions = [_mutate(rng, ancestor, k) for k in (2, 3, 4)] + [pool[1][0]]
    distances = [2 / length, 3 / length, 4 / length, 3 / length]
    pairs = [(0, 1), (0, 2), (1, 2), (0, 3)]
    batched = lr_pairs(model, junctions, distances, pairs, v=v_call, j=j_call)
    loop = [
        junction_log_lr(model, junctions[a], junctions[b], distance_a=distances[a],
                        distance_b=distances[b], v=v_call, j=j_call)
        for a, b in pairs
    ]
    assert batched == pytest.approx(loop, rel=1e-12)
    assert batched[3] < min(batched[:3])  # the unrelated member scores lowest


def test_unequal_junction_lengths_are_refused_rather_than_padded():
    """One shared ancestor has one length; silently aligning two is an indel model nobody asked
    for. ``_pair_rows``-style bucketing is the caller's job."""
    model, _, pool = _pool()
    with pytest.raises(ValueError, match="one junction length"):
        junction_log_lr(model, pool[0][0], pool[0][0][:-3], distance_a=0.01, distance_b=0.01)


def test_a_missing_distance_is_refused_rather_than_defaulted():
    model, length, pool = _pool()
    with pytest.raises(ValueError, match="measured distance"):
        junction_log_lr(model, pool[0][0], pool[0][0], distance_a=0.01, distance_b=None)


def test_sequence_distances_are_measured_per_sequence_and_null_when_nothing_is_callable():
    frame = pl.DataFrame({
        "sequence_id": ["clean", "mutated", "blank"],
        "sequence_alignment": ["ACGTACGTAC", "ACCTACGTTC", "NNNNNNNNNN"],
        "germline_alignment": ["ACGTACGTAC", "ACGTACGTAC", "ACGTACGTAC"],
    })
    out = sequence_distances(frame).sort("sequence_id")
    by_id = dict(zip(out["sequence_id"], out["distance"]))
    assert by_id["clean"] == 0.0
    assert by_id["mutated"] == pytest.approx(0.2)
    assert by_id["blank"] is None


def test_the_templated_term_is_exactly_zero_when_nothing_is_shared_to_share():
    """At ``t0 = 0`` the clonal and independent models coincide, so a pair with no departure
    from germline earns nothing -- not a small positive number."""
    from vdjtools.lineage.likelihood import templated_log_lr

    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    assert templated_log_lr(germline, germline, germline,
                            distance_a=0.0, distance_b=0.0) == 0.0


def test_shared_mutations_are_evidence_and_private_ones_are_not():
    from vdjtools.lineage.likelihood import templated_log_lr

    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT" * 3
    shared = list(germline)
    for position in (5, 20, 41, 70):
        shared[position] = "T" if shared[position] != "T" else "A"
    a, b = list(shared), list(shared)
    for position in (11, 33):
        a[position] = "G" if a[position] != "G" else "C"
    for position in (55, 77):
        b[position] = "G" if b[position] != "G" else "C"
    distance = 6 / len(germline)
    together = templated_log_lr(germline, "".join(a), "".join(b),
                                distance_a=distance, distance_b=distance)

    apart_a, apart_b = list(germline), list(germline)
    for position in (3, 17, 29, 44, 61, 88):
        apart_a[position] = "T" if apart_a[position] != "T" else "A"
    for position in (8, 24, 37, 52, 66, 91):
        apart_b[position] = "T" if apart_b[position] != "T" else "A"
    separately = templated_log_lr(germline, "".join(apart_a), "".join(apart_b),
                                  distance_a=distance, distance_b=distance)
    assert together > 0.0 > separately
    assert together - separately > 10.0  # same mutation count, opposite verdicts


def test_a_rate_multiplier_cannot_manufacture_evidence_where_there_is_none():
    """Targeting scales every branch at a position, so it cannot break the ``t0 = 0`` identity."""
    from vdjtools.lineage.likelihood import templated_log_lr

    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    rng = np.random.default_rng(7)
    rates = rng.uniform(0.2, 5.0, len(germline))
    assert templated_log_lr(germline, germline, germline, distance_a=0.0, distance_b=0.0,
                            rates=rates) == 0.0


def test_unreadable_positions_contribute_nothing_rather_than_a_guess():
    from vdjtools.lineage.likelihood import templated_log_lr

    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    a = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    masked = "NNNNACGTACGTACGTACGTACGTACGTACGT"
    trimmed = germline[4:]
    assert templated_log_lr(germline, masked, masked, distance_a=0.01, distance_b=0.01) == \
        templated_log_lr(trimmed, a[4:], a[4:], distance_a=0.01, distance_b=0.01)


def test_an_alignment_whose_rows_disagree_about_length_is_refused():
    from vdjtools.lineage.likelihood import templated_log_lr

    with pytest.raises(ValueError, match="one alignment"):
        templated_log_lr("ACGT", "ACG", "ACGT", distance_a=0.01, distance_b=0.01)


def test_the_two_halves_add_and_either_can_stand_alone():
    """No position enters both halves, so the whole log ratio is their sum."""
    from vdjtools.lineage import clonal_log_lr
    from vdjtools.lineage.likelihood import templated_log_lr

    model, length, pool = _pool()
    rng = np.random.default_rng(11)
    ancestor, v_call, j_call = pool[0]
    a, b = _mutate(rng, ancestor, 3), _mutate(rng, ancestor, 4)
    germline = "ACGTACGTACGTACGTACGTACGTACGTACGT" * 3
    ta, tb = list(germline), list(germline)
    for position in (5, 20, 41):
        ta[position] = tb[position] = "T" if germline[position] != "T" else "A"
    distances = dict(distance_a=3 / length, distance_b=4 / length)

    junction_only = clonal_log_lr(model, a, b, v=v_call, j=j_call, **distances)
    both = clonal_log_lr(model, a, b, v=v_call, j=j_call, germline=germline,
                         templated_a="".join(ta), templated_b="".join(tb), **distances)
    templated = templated_log_lr(germline, "".join(ta), "".join(tb), **distances)
    assert both == pytest.approx(junction_only + templated, rel=1e-12)
    assert templated > 0.0


def test_a_half_supplied_templated_alignment_is_refused():
    from vdjtools.lineage import clonal_log_lr

    model, length, pool = _pool()
    with pytest.raises(ValueError, match="all three"):
        clonal_log_lr(model, pool[0][0], pool[0][0], distance_a=0.01, distance_b=0.01,
                      germline="ACGT")
