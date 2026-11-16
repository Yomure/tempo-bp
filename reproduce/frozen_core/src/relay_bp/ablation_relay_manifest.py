"""History-only controlled Relay-like configurations; no decoder or sampling.

This is a configuration matrix, not a formal execution manifest: it deliberately
does not choose a sample role, shot count, selected theta, or additional anchors.
Input is a plan file bound by an external byte hash and reopened before return.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
from pathlib import Path

from .ablation_grid import content_hash, load_plan

HISTORY_THETA = {
    "adaptive_gamma_gamma_min": -0.296368677642675,
    "adaptive_gamma_gamma_max": 1.0723607199103,
    "adaptive_gamma_initial_gamma_min": -0.22628432386414646,
    "adaptive_gamma_initial_gamma_max": 0.6216020925981884,
    "adaptive_gamma_seed": 0,
    "adaptive_gamma_kappa0": 0.3889158850651435,
    "adaptive_gamma_confidence_temperature": 4.336413650468335,
    "adaptive_gamma_beta": 1.0,
    "adaptive_gamma_zeta": 0.02,
    "adaptive_gamma_target_temperature": 2.7000129617108777,
    "adaptive_gamma_denominator_delta": 0.0001,
}
STATE = dict(
    total_iteration_cap=18080,
    pre_iter=80,
    main_anchor=dict(leg_cap=120, num_sets=150, K=4),
    controllers=["fixed_gamma", "sgam"],
    posterior_sources=["shared_prepass_root", "previous_stage"],
    prepass_types=["BP", "Mem", "SGAM"],
    generator_conditions_per_anchor=12,
    stage_stop="first_valid_or_leg_cap",
    outer_stop="all_configured_legs",
    prepass_candidate="include_once_and_continue_search",
    paired_invariants=[
        "same_root_for_each_state_pair",
        "same_stage_gamma_field",
        "same_message_reset",
        "same_controller_theta",
        "same_leg_caps",
    ],
)
CADENCE = dict(
    prepass="BP80",
    posterior_source="previous_stage",
    total_iteration_cap=18080,
    grid=[
        dict(
            leg_cap=length,
            num_sets=18000 // length,
            update_intervals=intervals,
            fixed_gamma_interval=length,
        )
        for length, intervals in (
            (60, [1, 2, 4, 8, 16, 30, 60]),
            (120, [1, 2, 4, 8, 16, 30, 60, 120]),
            (240, [1, 2, 4, 8, 16, 30, 60, 240]),
        )
    ],
    unique_arms=23,
)
SELECTOR_SEMANTICS = dict(
    candidate_pool_view="full",
    vote_unit="relay_stage",
    posterior_member_unit="one_complete_generator_call",
    posterior_deduplication="first_terminal_per_unique_physical_correction",
    posterior_temperature=1.0,
    fallback="prepass_terminal",
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _same(actual, expected, label):
    # Canonical content comparison also rejects bool/int substitutions.
    _require(content_hash(actual) == content_hash(expected), f"unsupported {label}")


def build_history_relay_manifest(plan_path, *, expected_plan_file_sha256):
    """Build 12 state and 23 cadence conditions per X/p=.004 development cell.

    Exact constructor identities are preserved: cadence K=L is an SGAM
    constructor with no main-stage updates, not replaced by controller=fixed.
    Prepass theta is explicitly history K4 in every record. No shared execution
    is inferred between equal or behaviorally equivalent matrix entries.
    """
    path = Path(plan_path).resolve()
    _require(
        isinstance(expected_plan_file_sha256, str)
        and len(expected_plan_file_sha256) == 64
        and all(c in "0123456789abcdef" for c in expected_plan_file_sha256),
        "invalid expected plan file hash",
    )
    _require(_sha(path) == expected_plan_file_sha256, "plan file hash mismatch")
    plan = load_plan(path)
    _same(plan["schema_version"], 1, "schema version")
    _same(plan["protocol_name"], "sgam_bb_ablation_remote_v1", "protocol")
    _same(plan["theta_history"], HISTORY_THETA, "history theta")
    _same(plan["state_ablation"], STATE, "state matrix")
    _same(plan["cadence_leg_grid"], CADENCE, "cadence matrix")
    points = [
        dict(n=n, basis="X", p=0.004, rounds=r)
        for n, r in ((72, 6), (144, 12), (288, 18))
    ]
    _same(
        plan["problem"]["single_decoder_development_points"],
        points,
        "development cells",
    )
    _same(
        plan["problem"]["codes"],
        [
            dict(n=p["n"], k=12, distance=p["rounds"], rounds=p["rounds"])
            for p in points
        ],
        "BB codes",
    )
    _same(plan["problem"]["noise_model"], "archived_uniform_circuit", "noise model")
    _same(plan["problem"]["xyz"], False, "noise convention")
    _same(plan["problem"]["filter_detectors_by_basis"], True, "basis filtering")
    _same(plan["single_trajectory"]["alpha"], 1.0, "alpha")
    _same(plan["baseline_relay"]["gamma0"], 0.15, "Mem prepass gamma")
    _same(plan["rng"]["main_decoder_seed"], 0, "gamma seed")
    selectors = plan["selectors"]
    _same(
        selectors,
        {
            "names": [
                "minimum",
                "class_vote",
                "prior_class_mass",
                "posterior_class_mass",
            ],
            "vote_unit_state_ablation": "one_per_successful_stage_including_prepass",
            "posterior_member_unit_state_ablation": "one_complete_generator_call; deduplicate_corrections_across_its_successful_stages",
            "posterior_member_unit_inferred_from_vote_unit": False,
            "posterior_within_member": "first_terminal_posterior_per_unique_physical_correction_then_equal_mean",
            "posterior_temperature": 1.0,
            "empty_pool": "shared_frozen_generator_fallback_for_all_selectors",
            "mass_pool": "same_globally_unique_valid_physical_corrections",
            "logical_class": "complete_observable_vector_under_the_frozen_basis_problem",
            "vote_unit_native": "one_prior_minimum_class_per_outer_member",
            "posterior_between_members": "equal_mean_of_valid_member_means",
            "posterior_score": "logsumexp(-dot(Rbar_free,e_free))_per_class",
            "prior_score": "logsumexp(-prior_cost)_per_class",
            "exact_logical_posterior_claim": False,
            "winning_class_representative": "minimum_original_prior_cost_then_discovery_order",
            "free_variable_nonfinite_policy": "execution_error_not_invalid_decode",
            "posterior_member_unit_native": "one_outer_decoder",
        },
        "selector semantics",
    )
    theta = {
        k: v for k, v in plan["theta_history"].items() if k != "adaptive_gamma_seed"
    }
    prepass_theta = dict(theta, adaptive_gamma_update_interval=4)
    plan_hash = content_hash(plan)
    records = []

    def append(point, matrix, *, prepass, controller, posterior, length, legs, k):
        kwargs = dict(
            pre_iter=80,
            num_sets=legs,
            set_max_iter=length,
            prepass_type=prepass,
            controller=controller,
            posterior_source=posterior,
            stopping_criterion="all",
            stop_nconv=5,
            alpha=1.0,
            gamma0=0.15,
            seed=0,
            theta_seed=0,
            leg_theta_pool=None,
            prepass_theta=copy.deepcopy(prepass_theta),
            **theta,
            adaptive_gamma_update_interval=k,
        )
        record = dict(
            schema_version=1,
            plan_sha256=plan_hash,
            parameter_layer="theta_history",
            matrix=matrix,
            cell=copy.deepcopy(point),
            constructor="relay_bp.bp.SgamMultilegExperimentDecoderF64",
            kwargs=kwargs,
            total_iteration_cap=18080,
            main_gamma_updates_disabled=(controller == "fixed" or k >= length),
            selector_semantics=copy.deepcopy(SELECTOR_SEMANTICS),
            inactive_parameters=["stop_nconv", "theta_seed"],
        )
        record["id"] = content_hash(record)
        records.append(record)

    for point in points:
        for controller, posterior, prepass in itertools.product(
            ("fixed", "sgam"), ("root", "previous"), ("bp", "mem", "sgam")
        ):
            append(
                point,
                "state_main_anchor",
                prepass=prepass,
                controller=controller,
                posterior=posterior,
                length=120,
                legs=150,
                k=4,
            )
        for group in plan["cadence_leg_grid"]["grid"]:
            for k in group["update_intervals"]:
                append(
                    point,
                    "cadence",
                    prepass="bp",
                    controller="sgam",
                    posterior="previous",
                    length=group["leg_cap"],
                    legs=group["num_sets"],
                    k=k,
                )
    manifest = dict(
        schema_version=1,
        kind="bb_history_relay_mechanism_configuration_matrix",
        status="configuration_only_not_executed",
        protocol_name=plan["protocol_name"],
        plan_sha256=plan_hash,
        plan_file_sha256=expected_plan_file_sha256,
        records=records,
        record_count=len(records),
        matrices={
            name: [r["id"] for r in records if r["matrix"] == name]
            for name in ("state_main_anchor", "cadence")
        },
        prepass_theta_policy="explicit_history_theta_with_main_anchor_K4_for_all_rows",
        execution_reuse="none; matrix and exact constructor identities retained",
        limitations=[
            "No sample role or shot count selected",
            "No decoder constructed or executed",
            "No prose-only support anchors or retuned theta included",
            "Not original Relay-BP or maintained SGAM-in-Relay defaults",
        ],
    )
    _require(
        _sha(path) == expected_plan_file_sha256, "plan file changed during generation"
    )
    manifest["manifest_sha256"] = content_hash(manifest)
    return manifest
