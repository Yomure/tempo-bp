"""Paired BB summaries and independent-pilot fixed-N planning.

Confidence regions assume iid paired shots. Power is conditional on the stated
planning alternative, not a guarantee for the unknown confirmation distribution.
No function chooses arms, parameters, or a roster from observed outcomes.
"""

from dataclasses import dataclass
from itertools import product
import math
import re

import numpy as np
from scipy.stats import beta, binom, binomtest, norm

from .ablation_grid import ROLES


@dataclass(frozen=True)
class PairedSample:
    arm_id: str
    sample_role: str
    sample_sha256: str
    cell_id: str
    frozen_comparison_sha256: str
    shot_ids: object
    invalid: object
    observable_mismatch: object


def _validated(sample):
    if not isinstance(sample, PairedSample):
        raise ValueError("expected PairedSample")
    if sample.sample_role not in ROLES or not sample.arm_id or not sample.cell_id:
        raise ValueError("invalid sample role/arm/cell identity")
    for value in (sample.sample_sha256, sample.frozen_comparison_sha256):
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("identity must be a lowercase SHA256")
    ids = np.asarray(sample.shot_ids)
    if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "ui":
        raise ValueError("shot IDs must be a nonempty uint64-compatible integer vector")
    if np.any(ids < 0) or len(set(map(int, ids))) != len(ids):
        raise ValueError("duplicate or negative shot IDs")
    values = []
    for raw in (sample.invalid, sample.observable_mismatch):
        array = np.asarray(raw)
        if array.shape != ids.shape or not np.all((array == 0) | (array == 1)):
            raise ValueError("outcomes must be paired binary vectors")
        values.append(array.astype(bool))
    return ids, values[0], values[1]


def _pair(reference, candidate):
    r = _validated(reference)
    c = _validated(candidate)
    for field in (
        "sample_role",
        "sample_sha256",
        "cell_id",
        "frozen_comparison_sha256",
    ):
        if getattr(reference, field) != getattr(candidate, field):
            raise ValueError(f"unpaired {field}")
    if reference.arm_id == candidate.arm_id or not np.array_equal(r[0], c[0]):
        raise ValueError("unpaired shot IDs/order or identical arm IDs")
    return r, c


def _prob(value, name):
    if isinstance(value, bool) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError(f"{name} must lie strictly between zero and one")
    return float(value)


def wilson_interval(events, shots, confidence=0.95):
    _prob(confidence, "confidence")
    if (
        not isinstance(events, (int, np.integer))
        or not isinstance(shots, (int, np.integer))
        or not 0 <= events <= shots
        or shots == 0
    ):
        raise ValueError("invalid binomial counts")
    p = events / shots
    z = norm.ppf((1 + confidence) / 2)
    d = 1 + z * z / shots
    center = (p + z * z / (2 * shots)) / d
    half = z * math.sqrt(p * (1 - p) / shots + z * z / (4 * shots * shots)) / d
    return [max(0.0, center - half), min(1.0, center + half)]


def _cp(events, shots, tail):
    return (
        0.0 if events == 0 else float(beta.ppf(tail, events, shots - events + 1)),
        1.0 if events == shots else float(beta.isf(tail, events + 1, shots - events)),
    )


def _paired_region(counts, confidence):
    # Four two-sided CP intervals, each with error alpha/4. Intersect their
    # rectangle with the probability simplex; linear/fractional extrema occur
    # at vertices. Cell order: both success, reference-only failure,
    # candidate-only failure, both failure.
    n = sum(counts)
    bounds = [_cp(x, n, (1 - confidence) / 8) for x in counts]
    vertices = []
    for free in range(4):
        fixed = [j for j in range(4) if j != free]
        for choices in product((0, 1), repeat=3):
            point = np.zeros(4)
            for j, choice in zip(fixed, choices):
                point[j] = bounds[j][choice]
            point[free] = 1 - math.fsum(point)
            if bounds[free][0] <= point[free] <= bounds[free][1]:
                vertices.append(point)
    if not vertices:
        raise ArithmeticError("empty paired confidence region")
    rd = [v[2] - v[1] for v in vertices]
    rr = [(v[2] + v[3]) / (v[1] + v[3]) for v in vertices if v[1] + v[3] > 0]
    unbounded = any(v[1] + v[3] == 0 and v[2] + v[3] > 0 for v in vertices)
    return [min(rd), max(rd)], [min(rr), None if unbounded else max(rr)]


def summarize_pair(reference, candidate, *, confidence=0.95):
    _prob(confidence, "confidence")
    r, c = _pair(reference, candidate)
    rs, cs = r[1] | r[2], c[1] | c[2]
    n = len(rs)
    counts = [
        int(np.sum(~rs & ~cs)),
        int(np.sum(rs & ~cs)),
        int(np.sum(~rs & cs)),
        int(np.sum(rs & cs)),
    ]
    rd, rr = _paired_region(counts, confidence)

    def arm(sample, arrays):
        invalid, mismatch = arrays[1:]
        outcomes = {
            "invalid": invalid,
            "valid_logical": ~invalid & mismatch,
            "observable_mismatch": mismatch,
            "strict": invalid | mismatch,
        }
        return {
            "arm_id": sample.arm_id,
            **{
                key: {
                    "events": int(sum(bits)),
                    "rate": float(np.mean(bits)),
                    "wilson_interval": wilson_interval(int(sum(bits)), n, confidence),
                }
                for key, bits in outcomes.items()
            },
        }

    nr, nc = int(sum(rs)), int(sum(cs))
    return dict(
        shots=n,
        sample_role=reference.sample_role,
        sample_sha256=reference.sample_sha256,
        cell_id=reference.cell_id,
        frozen_comparison_sha256=reference.frozen_comparison_sha256,
        reference=arm(reference, r),
        candidate=arm(candidate, c),
        paired_counts=counts,
        paired_count_order=[
            "both_success",
            "reference_only_failure",
            "candidate_only_failure",
            "both_failure",
        ],
        risk_difference=nc / n - nr / n,
        risk_difference_interval=rd,
        risk_ratio=None if nr == 0 else nc / nr,
        risk_ratio_interval=rr,
        risk_ratio_status="undefined_zero_reference" if nr == 0 else "defined",
        interval_method="Bonferroni four-cell Clopper-Pearson region intersected with simplex; paired projection",
        confidence=confidence,
        risk_ratio_upper_none_means="unbounded",
        mcnemar_p=(
            1.0
            if counts[1] + counts[2] == 0
            else float(binomtest(counts[1], counts[1] + counts[2], 0.5).pvalue)
        ),
    )


def holm_adjust(pvalues, *, family_size):
    if (
        not isinstance(family_size, int)
        or family_size < len(pvalues)
        or family_size < 1
    ):
        raise ValueError("family_size must cover every predeclared comparison")
    if not pvalues or any(not isinstance(k, str) or not k for k in pvalues):
        raise ValueError("named comparison pvalues required")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in pvalues.values()):
        raise ValueError("invalid pvalue")
    adjusted, previous = {}, 0.0
    for rank, (name, p) in enumerate(
        sorted(pvalues.items(), key=lambda row: (row[1], row[0]))
    ):
        previous = min(1.0, max(previous, (family_size - rank) * p))
        adjusted[name] = previous
    return adjusted


def exact_mcnemar_power(
    shots, *, discordance, improvement, alpha, tail_tolerance=1e-10
):
    """Conditional exact-binomial rejection mixed over Bin(N,q).

    The omitted M tails contribute zero/one to reported power bounds. SciPy
    floating-point probabilities are used; bounds include a 1e-12 numerical
    cushion, not a formal interval-arithmetic certificate.
    """
    if not isinstance(shots, int) or shots < 1:
        raise ValueError("shots must be a positive integer")
    _prob(alpha, "alpha")
    _prob(tail_tolerance, "tail_tolerance")
    q, delta = float(discordance), float(improvement)
    if not 0 < delta <= q <= 1:
        raise ValueError("require 0 < improvement <= discordance <= 1")
    low = max(0, int(binom.ppf(tail_tolerance / 2, shots, q)))
    high = min(shots, int(binom.isf(tail_tolerance / 2, shots, q)))
    if high - low > 2_000_000:
        raise ValueError("exact mixture support exceeds explicit computation limit")
    m = np.arange(low, high + 1, dtype=np.int64)
    critical = binom.ppf(alpha / 2, m, 0.5).astype(np.int64)
    critical -= binom.cdf(critical, m, 0.5) > alpha / 2
    conditional = binom.cdf(critical, m, (q + delta) / (2 * q)) + binom.sf(
        m - critical - 1, m, (q + delta) / (2 * q)
    )
    weighted = math.fsum(binom.pmf(m, shots, q) * conditional)
    omitted = float(binom.cdf(low - 1, shots, q) + binom.sf(high, shots, q))
    return dict(
        lower=max(0.0, weighted - 1e-12),
        upper=min(1.0, weighted + omitted + 1e-12),
        omitted_mass=omitted,
        discordant_count_range=[low, high],
        method="exact conditional two-sided McNemar mixture; floating-point tail-bounded sum",
    )


def plan_paired_confirmation(
    reference,
    candidate,
    *,
    family_size=8,
    relative_effect=0.1,
    power=0.8,
    alpha=0.05,
    pilot_confidence=0.95,
    maximum_shots=10**12,
):
    r, c = _pair(reference, candidate)
    if reference.sample_role != "sample_size_pilot":
        raise ValueError("planning requires independent sample_size_pilot role")
    for value, name in (
        (relative_effect, "relative_effect"),
        (power, "power"),
        (alpha, "alpha"),
        (pilot_confidence, "pilot_confidence"),
    ):
        _prob(value, name)
    if (
        not isinstance(family_size, int)
        or family_size < 1
        or not isinstance(maximum_shots, int)
        or maximum_shots < 1
    ):
        raise ValueError("positive family_size and maximum_shots required")
    rs, cs = r[1] | r[2], c[1] | c[2]
    n, events, discordant = len(rs), int(sum(rs)), int(sum(rs != cs))
    # Two one-sided CP bounds with total error <=1-pilot_confidence.
    p_lower = _cp(events, n, (1 - pilot_confidence) / 2)[0]
    q_upper = _cp(discordant, n, (1 - pilot_confidence) / 2)[1]
    delta = relative_effect * p_lower
    result = dict(
        status="needs_more_pilot",
        shots=None,
        pilot_shots=n,
        pilot_sample_sha256=reference.sample_sha256,
        frozen_comparison_sha256=reference.frozen_comparison_sha256,
        reference_arm_id=reference.arm_id,
        candidate_arm_id=candidate.arm_id,
        reference_rate_lower=p_lower,
        discordance_upper=q_upper,
        improvement=delta,
        relative_effect=relative_effect,
        implied_reference_rate_feasible_range=[
            (q_upper + delta) / 2,
            1 - (q_upper - delta) / 2,
        ],
        reference_lower_is_effect_scale_only=True,
        scenario_baseline_note=(
            "pilot reference lower bound sets absolute effect scale; "
            "it is not asserted to be the scenario baseline"
        ),
        family_size=family_size,
        per_comparison_alpha=alpha / family_size,
        target_power=power,
        pilot_confidence=pilot_confidence,
        assumptions=[
            "iid paired shots",
            "roster and comparisons frozen before pilot",
            "confirmation independent of pilot",
            "power evaluated at q=pilot CP upper and delta=relative_effect*reference CP lower; no unconditional power guarantee",
            "no power monotonicity claim over the full unknown parameter region",
        ],
        bound_method="two one-sided Clopper-Pearson bounds with Bonferroni coverage",
    )
    if events == 0:
        result["reason"] = (
            "zero reference failures: cannot plan relative effect from a zero lower rate"
        )
        return result
    if delta > q_upper:
        result.update(
            status="infeasible_alternative", reason="improvement exceeds discordance"
        )
        return result
    estimate = math.ceil(
        (norm.isf(alpha / (2 * family_size)) + norm.ppf(power)) ** 2
        * q_upper
        / delta**2
    )

    def evaluate(size):
        return exact_mcnemar_power(
            size, discordance=q_upper, improvement=delta, alpha=alpha / family_size
        )

    hi = min(maximum_shots, max(1, estimate))
    bound = evaluate(hi)
    lo = 0
    while bound["lower"] < power and hi < maximum_shots:
        lo, hi = hi, min(maximum_shots, 2 * hi)
        bound = evaluate(hi)
    if bound["lower"] < power:
        result.update(
            status="budget_insufficient",
            reason="maximum_shots does not certify requested conditional power",
            power_bounds=bound,
        )
        return result
    # Discreteness can produce nonmonotonic local power. This search only
    # returns a verified passing N, not the global smallest passing N.
    while hi - lo > 1:
        mid = (hi + lo) // 2
        check = evaluate(mid)
        if check["lower"] >= power:
            hi, bound = mid, check
        else:
            lo = mid
    result.update(
        status="planned",
        shots=hi,
        power_bounds=bound,
        normal_start_shots=estimate,
        minimality="not claimed; returned N verified",
    )
    return result
