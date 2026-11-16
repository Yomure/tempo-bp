"""Pure configuration generation of explicitly frozen BB144 native pools.

No decoder is constructed or run. Source hashes are validated as declarations;
this API does not reopen or independently audit the anchor source artifacts.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict

import numpy as np

from .ablation_grid import content_hash
from .ablation_native import member_seed

THETA_FIELDS = (
    "initial_gamma_min",
    "initial_gamma_max",
    "gamma_min",
    "gamma_max",
    "kappa0",
    "confidence_temperature",
    "target_temperature",
    "beta",
    "zeta",
    "alpha",
    "denominator_delta",
)
SAMPLING_FIELDS = THETA_FIELDS[:9]
COMMON_STRUCTURE = {
    "n",
    "basis",
    "p",
    "total_cap",
    "pre_iter",
    "K",
    "alpha",
    "denominator_delta",
    "source_sha256",
}
MULTI_STRUCTURE = {
    "num_sets",
    "set_max_iter",
    "prepass_type",
    "posterior_source",
    "stopping_criterion",
    "stop_nconv",
}
ANCHOR_FIELDS = {
    "parameters",
    "source_sha256",
    "n",
    "basis",
    "p",
    "total_cap",
    "pre_iter",
    "K",
}


def _uint(value, name, *, positive=False):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not (int(positive) <= int(value) < 2**64)
    ):
        raise ValueError(
            f"{name} must be an explicit uint64"
            + (" greater than zero" if positive else "")
        )
    return int(value)


def _sha(value, name):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"{name} must be a frozen lowercase SHA256, not a label")


def _finite(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be finite numeric data")
    return float(value)


def _theta(parameters, structure):
    if set(parameters) != set(THETA_FIELDS):
        raise ValueError(
            "anchor theta must contain the complete semantic controller fields only"
        )
    theta = {key: _finite(parameters[key], key) for key in THETA_FIELDS}
    if (
        not theta["gamma_min"]
        <= theta["initial_gamma_min"]
        < theta["initial_gamma_max"]
        <= theta["gamma_max"]
    ):
        raise ValueError("illegal gamma boundaries; no clipping or resampling")
    if (
        not 0 <= theta["kappa0"] <= 1
        or not 0 <= theta["beta"] <= 1
        or theta["zeta"] < 0
    ):
        raise ValueError("theta violates actual PyO3 controller parameter ranges")
    if (
        min(
            theta["confidence_temperature"],
            theta["target_temperature"],
            theta["denominator_delta"],
        )
        <= 0
    ):
        raise ValueError("temperatures and denominator_delta must be positive")
    if (
        theta["alpha"] != structure["alpha"]
        or theta["denominator_delta"] != structure["denominator_delta"]
    ):
        raise ValueError("anchor alpha/epsilon conflicts with frozen structure")
    return theta


def _policy(plan):
    search = plan["hyperparameter_search"]
    policy = search["ensemble_candidate_sampling"]
    if (
        plan["native"]["pool_size"] != 120
        or policy["pool_size"] != 120
        or policy["scope"] != "BB144_X_p004_only"
        or policy["method"]
        != "constrained_random_dictionary_with_grid_finalist_anchors"
    ):
        raise ValueError("unsupported native sampling policy")
    space = policy["search_space"]
    required = {
        "initial_gamma_lower",
        "initial_gamma_upper",
        "gamma_min",
        "gamma_max",
        "kappa0",
        "confidence_temperature",
        "target_temperature",
        "beta",
        "zeta",
        "denominator_delta_fixed",
    }
    if set(space) != required:
        raise ValueError(
            "sampling space fields changed; require an explicit mapping update"
        )
    for name in (
        "initial_gamma_lower",
        "initial_gamma_upper",
        "kappa0",
        "confidence_temperature",
        "target_temperature",
    ):
        item = space[name]
        expected = "log_uniform" if "temperature" in name else "uniform"
        if (
            set(item) != {"distribution", "range"}
            or item["distribution"] != expected
            or len(item["range"]) != 2
        ):
            raise ValueError("unsupported sampling distribution")
        low, high = map(float, item["range"])
        if (
            not math.isfinite(low)
            or not math.isfinite(high)
            or low >= high
            or (expected == "log_uniform" and low <= 0)
        ):
            raise ValueError("invalid sampling interval")
    if space["gamma_min"] != {
        "distribution": "uniform",
        "lower": -0.75,
        "upper": "initial_gamma_lower",
    } or space["gamma_max"] != {
        "distribution": "uniform",
        "lower": "max(0.75, initial_gamma_upper)",
        "upper": 1.5,
    }:
        raise ValueError("unsupported conditional gamma sampling bounds")
    if space["beta"] != [0.5, 0.75, 1] or space["zeta"] != [0, 0.02, 0.05, 0.1]:
        raise ValueError("unsupported discrete beta/zeta sampling support")
    if (
        search["alpha_fixed"] != 1
        or search["denominator_delta_fixed"] != 1e-4
        or space["denominator_delta_fixed"] != 1e-4
    ):
        raise ValueError("fixed alpha/epsilon differs from this protocol")
    return copy.deepcopy(policy)


def _draw(rng, low, high, *, logarithmic=False):
    if not low < high:
        raise ValueError("illegal conditional sampling interval")
    u = float(rng.random())
    value = (
        math.exp(math.log(low) + (math.log(high) - math.log(low)) * u)
        if logarithmic
        else low + (high - low) * u
    )
    # Floating-point rounding can theoretically reach high; do not quietly
    # clamp or resample that event and claim an unchanged half-open policy.
    if not low <= value < high:
        raise ValueError("sample rounded outside declared half-open interval")
    return value


def _sample(rng, space, structure):
    theta = {}
    theta["initial_gamma_min"] = _draw(rng, *space["initial_gamma_lower"]["range"])
    theta["initial_gamma_max"] = _draw(rng, *space["initial_gamma_upper"]["range"])
    theta["gamma_min"] = _draw(
        rng, space["gamma_min"]["lower"], theta["initial_gamma_min"]
    )
    theta["gamma_max"] = _draw(
        rng, max(0.75, theta["initial_gamma_max"]), space["gamma_max"]["upper"]
    )
    theta["kappa0"] = _draw(rng, *space["kappa0"]["range"])
    theta["confidence_temperature"] = _draw(
        rng, *space["confidence_temperature"]["range"], logarithmic=True
    )
    theta["target_temperature"] = _draw(
        rng, *space["target_temperature"]["range"], logarithmic=True
    )
    theta["beta"] = space["beta"][int(rng.integers(len(space["beta"])))]
    theta["zeta"] = space["zeta"][int(rng.integers(len(space["zeta"])))]
    theta.update(
        alpha=structure["alpha"], denominator_delta=structure["denominator_delta"]
    )
    return _theta(theta, structure)


def _constructor(group, structure, theta):
    params = {
        "alpha": theta["alpha"],
        "pre_iter": structure["pre_iter"],
        # gamma0 is inactive for SGAM with ordinary BP prepass. Store the
        # actual constructor default explicitly rather than hiding it.
        "gamma0": 0.15,
        **{
            "adaptive_gamma_" + key: value
            for key, value in theta.items()
            if key != "alpha"
        },
        "adaptive_gamma_update_interval": structure["K"],
    }
    if group == "single_trajectory":
        params.update(family="sgam", total_iter=structure["total_cap"])
    else:
        params.update(
            num_sets=structure["num_sets"],
            set_max_iter=structure["set_max_iter"],
            prepass_type=structure["prepass_type"],
            controller="sgam",
            posterior_source=structure["posterior_source"],
            stopping_criterion=structure["stopping_criterion"],
            stop_nconv=structure["stop_nconv"],
            leg_theta_pool=None,
            prepass_theta=None,
        )
    return params


def build_native_roster(
    plan,
    *,
    group,
    structure,
    anchors,
    anchor_slots,
    sampling_seed,
    decoder_seed_domain,
    decoder_base_seed,
):
    """Return exactly 120 native-ready members under explicit frozen choices.

    ``structure`` carries BB144-X-p004 identity, source_sha256, total_cap,
    pre_iter, K, alpha and denominator_delta. Multi-leg structures additionally
    supply num_sets, set_max_iter, prepass_type, posterior_source, stopping_criterion
    and stop_nconv. ``anchors`` maps IDs to complete semantic theta dictionaries
    plus source/cell/B/P/K identity. ``anchor_slots`` is a nonempty explicit list
    of {slot, anchor_id}; each named anchor must be used exactly once.
    """
    if group not in ("single_trajectory", "multi_leg60", "multi_leg120"):
        raise ValueError("unknown native member group")
    sampling_seed = _uint(sampling_seed, "sampling_seed")
    decoder_base_seed = _uint(decoder_base_seed, "decoder_base_seed")
    if not isinstance(decoder_seed_domain, str) or not decoder_seed_domain:
        raise ValueError("decoder_seed_domain must be explicit and nonempty")
    policy = _policy(plan)
    structure = copy.deepcopy(dict(structure))
    expected_fields = COMMON_STRUCTURE | (
        set() if group == "single_trajectory" else MULTI_STRUCTURE
    )
    if set(structure) != expected_fields:
        raise ValueError("selected structure must be complete without unknown fields")
    _sha(structure["source_sha256"], "structure source")
    for key in ("n", "total_cap", "pre_iter", "K"):
        structure[key] = _uint(structure[key], key, positive=True)
    for key in ("p", "alpha", "denominator_delta"):
        structure[key] = _finite(structure[key], key)
    if (structure["n"], structure["basis"], structure["p"]) != (144, "X", 0.004):
        raise ValueError(
            "native pool must use the frozen BB144-X-p004 development cell"
        )
    native = plan["native"]
    if (
        structure["total_cap"] != native["member_total_cap_anchor"]
        or structure["total_cap"] != 3080
        or structure["pre_iter"] != 80
        or structure["alpha"] != 1
        or structure["denominator_delta"] != 1e-4
    ):
        raise ValueError("selected B/P/alpha/epsilon differs from the native protocol")
    if group == "single_trajectory":
        if native["single_member"] != {"pre_iter": 80, "post_iter": 3000}:
            raise ValueError("single trajectory schedule differs from declared plan")
    else:
        for key in ("num_sets", "set_max_iter", "stop_nconv"):
            structure[key] = _uint(structure[key], key, positive=True)
        selected = {k: structure[k] for k in ("pre_iter", "num_sets", "set_max_iter")}
        length = 60 if group == "multi_leg60" else 120
        if (
            selected not in native["multi_member_anchors"]
            or structure["set_max_iter"] != length
            or structure["pre_iter"] + structure["num_sets"] * length
            != structure["total_cap"]
            or structure["stop_nconv"] != native["multi_member_nconv"]
            or structure["stop_nconv"] != 5
            or structure["prepass_type"] != "bp"
            or structure["posterior_source"] not in ("root", "previous")
            or structure["stopping_criterion"] != "nconv"
        ):
            raise ValueError(
                "multi-leg structure conflicts with explicitly selected native schedule"
            )
    anchors = copy.deepcopy(dict(anchors))
    if not anchors or any(not isinstance(key, str) or not key for key in anchors):
        raise ValueError("explicit named frozen anchors required")
    normalized = {}
    for key, anchor in anchors.items():
        if set(anchor) != ANCHOR_FIELDS:
            raise ValueError("anchor identity/parameters are incomplete or unexpected")
        _sha(anchor["source_sha256"], "anchor source")
        for field in ("n", "total_cap", "pre_iter", "K"):
            _uint(anchor[field], "anchor " + field, positive=True)
        _finite(anchor["p"], "anchor p")
        if any(
            anchor[field] != structure[field]
            for field in ("n", "basis", "p", "total_cap", "pre_iter", "K")
        ):
            raise ValueError("anchor cell/B/P/K conflicts with selected structure")
        normalized[key] = _theta(anchor["parameters"], structure)
    slots = {}
    used = []
    for row in anchor_slots:
        if set(row) != {"slot", "anchor_id"}:
            raise ValueError("anchor_slots entries require slot and anchor_id")
        slot = _uint(row["slot"], "anchor slot")
        name = row["anchor_id"]
        if (
            not isinstance(name, str)
            or slot >= 120
            or slot in slots
            or name not in anchors
            or name in used
        ):
            raise ValueError(
                "duplicate/out-of-range slot or conflicting anchor identity"
            )
        slots[slot] = name
        used.append(name)
    if not slots or set(used) != set(anchors):
        raise ValueError(
            "anchor_slots must explicitly include every supplied anchor once"
        )
    canonical_slots = [dict(slot=slot, anchor_id=slots[slot]) for slot in sorted(slots)]
    generation = dict(
        plan_sha256=content_hash(plan),
        group=group,
        structure=structure,
        anchors=anchors,
        anchor_slots=canonical_slots,
        sampling_seed=sampling_seed,
        rng="numpy.random.Generator(PCG64)",
        numpy_version=np.__version__,
        sampling_fields=list(SAMPLING_FIELDS),
        policy=policy,
        continuous_interval="[low,high); rounded upper endpoint is an error",
        discrete_draw="rng.integers(len(values)) indexes declaration order",
        stream_order="ascending slot; anchor slots consume no sampling draws",
    )
    generation_sha = content_hash(generation)
    rng = np.random.Generator(np.random.PCG64(sampling_seed))
    members, metadata = [], []
    duplicates = defaultdict(list)
    for slot in range(120):
        if slot in slots:
            name = slots[slot]
            theta = normalized[name]
            origin = dict(
                kind="frozen_anchor",
                anchor_id=name,
                source_sha256=anchors[name]["source_sha256"],
            )
        else:
            theta = _sample(rng, policy["search_space"], structure)
            origin = dict(kind="sampled", sampling_seed=sampling_seed)
        theta_sha = content_hash(theta)
        member_id = content_hash(
            dict(
                generation_sha256=generation_sha,
                slot=slot,
                theta_sha256=theta_sha,
                origin=origin,
            )
        )
        kind = "single_trajectory" if group == "single_trajectory" else "multi_leg"
        params = _constructor(group, structure, theta)
        params["seed"] = member_seed(
            member_id, domain=decoder_seed_domain, base_seed=decoder_base_seed
        )
        if kind == "multi_leg":
            params["theta_seed"] = member_seed(
                member_id,
                domain=decoder_seed_domain + ":theta-v1",
                base_seed=decoder_base_seed,
            )
        members.append(dict(id=member_id, kind=kind, parameters=params))
        metadata.append(
            dict(
                slot=slot,
                member_id=member_id,
                origin=origin,
                semantic_theta=copy.deepcopy(theta),
                theta_sha256=theta_sha,
                constructor_parameters_sha256=content_hash(params),
            )
        )
        duplicates[theta_sha].append(member_id)
    if len({m["id"] for m in members}) != 120:
        raise ValueError("duplicate member ID; refusing identity conflict")
    result = dict(
        schema="bb_native_roster_v1",
        status="configuration_only_not_executed",
        generation=generation,
        generation_sha256=generation_sha,
        member_count=120,
        decoder_seed_domain=decoder_seed_domain,
        decoder_base_seed=decoder_base_seed,
        decoder_seed_rule="ablation_native.member_seed; theta uses separate domain suffix :theta-v1",
        native_members=members,
        member_metadata=metadata,
        duplicate_theta_groups=[
            dict(theta_sha256=key, member_ids=ids)
            for key, ids in sorted(duplicates.items())
            if len(ids) > 1
        ],
        duplicate_policy="retain identical theta as independent seeded members; never silently deduplicate",
        constructor_contract="explicit SGAM/BP parameters; gamma0=0.15 is inactive; no theta pool/prepass theta override",
        source_validation="declared source SHA256/cell/structure consistency only; source artifacts not independently reopened or audited",
    )
    result["manifest_sha256"] = content_hash(result)
    return result
