"""Pure configuration manifests for the BB ablation plan (no decoder imports).

Records describe algorithms, not constructor kwargs: an execution adapter must
implement their declared prepass/return semantics. IDs include the complete plan
digest and record, so changed protocols cannot silently reuse prior results.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


ROLES = (
    "controller_training",
    "structure_member_selection",
    "selector_calibration",
    "sample_size_pilot",
    "final_confirmation",
)


def canonical_json(value: Any) -> str:
    """UTF-8, sorted keys, exact JSON floats; reject NaN/Infinity."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def load_plan(path: str | Path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    _validate_plan(plan)
    return plan


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < (0 if allow_zero else 1):
        raise ValueError(f"invalid {name}: {value}")
    return value


def _unique(values: list, name: str) -> None:
    if not values or len({canonical_json(x) for x in values}) != len(values):
        raise ValueError(f"{name} must be nonempty and unique")


def _validate_plan(plan: Mapping) -> None:
    canonical_json(plan)
    if plan["problem"]["bases"] != ["X"]:
        raise ValueError("this manifest implements the X-only plan")
    points = plan["problem"]["single_decoder_development_points"]
    if sorted(p["n"] for p in points) != [72, 144, 288]:
        raise ValueError("expected one development point for BB72/144/288")
    if any(p["basis"] != "X" or p["p"] != 0.004 for p in points):
        raise ValueError("single-decoder development must be X, p=.004")
    search = plan["hyperparameter_search"]
    for key, values in search["controller_grid"].items():
        _unique(values, key)
        if any(isinstance(x, bool) or not isinstance(x, (float, int)) for x in values):
            raise ValueError(f"nonnumeric controller grid: {key}")
    for stage in search["training_stages"]:
        _positive_int(stage["candidate_count"], "candidate_count")
        _positive_int(stage["shots"], "shots")
    stages = search["training_stages"]
    if any(
        a["shots"] >= b["shots"] or a["candidate_count"] < b["candidate_count"]
        for a, b in zip(stages, stages[1:])
    ):
        raise ValueError("training stages must extend shots and not grow candidates")


def role_seed(protocol: str, n: int, role: str) -> int:
    """A stable 64-bit sampler seed, distinct from decoder gamma seed.

    All arms at one development point share each role bank. The hash domain is
    explicit; it does not use Python hash(), machine state, or trial order.
    """
    if role not in ROLES:
        raise ValueError(f"unknown sample role: {role}")
    _positive_int(n, "n")
    payload = ["bb-ablation-sampler-v1", protocol, n, "X", role]
    return int(content_hash(payload)[:16], 16)


def controller_grid(plan: Mapping) -> list[dict]:
    """Cartesian controller grid, in sorted parameter-name order."""
    _validate_plan(plan)
    search = plan["hyperparameter_search"]
    grid = search["controller_grid"]
    names = sorted(grid)
    a, b = search["controller_grid_initialization"]
    result = []
    for values in itertools.product(*(grid[name] for name in names)):
        parameters = dict(zip(names, values))
        parameters.update(
            initial_gamma_min=a,
            initial_gamma_max=b,
            alpha=search["alpha_fixed"],
            denominator_delta=search["denominator_delta_fixed"],
            seed=plan["rng"]["main_decoder_seed"],
        )
        _validate_sgam(parameters)
        result.append(parameters)
    if len(result) != search["controller_grid_points_per_structure"]:
        raise ValueError("declared controller count disagrees with grid")
    return result


def _validate_sgam(p: Mapping) -> None:
    if not (
        p["gamma_min"]
        <= p["initial_gamma_min"]
        < p["initial_gamma_max"]
        <= p["gamma_max"]
    ):
        raise ValueError("gamma_min <= a < b <= gamma_max required")
    if not 0 <= p["beta"] <= 1:
        raise ValueError("beta must be in [0,1]")
    for key in (
        "kappa0",
        "confidence_temperature",
        "target_temperature",
        "denominator_delta",
    ):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")


def _record(
    plan: Mapping,
    point: Mapping,
    family: str,
    purpose: str,
    total: int,
    pre: int,
    k: int | None,
    parameters: Mapping,
) -> dict:
    _positive_int(total, "total_cap")
    _positive_int(pre, "pre_iter", allow_zero=True)
    if pre >= total:
        raise ValueError("pre_iter must be below total cap")
    if k is not None:
        _positive_int(k, "K")
    record = dict(
        schema_version=1,
        plan_sha256=content_hash(plan),
        purpose=purpose,
        family=family,
        n=point["n"],
        basis=point["basis"],
        p=point["p"],
        rounds=point["rounds"],
        total_cap=total,
        pre_iter=pre,
        main_cap=total - pre,
        K=k,
        parameters=copy.deepcopy(dict(parameters)),
        prepass="ordinary_BP" if pre else "none",
        stop="first_valid_in_prepass_or_main",
        sample_role="controller_training",
    )
    record["id"] = content_hash(record)
    return record


def build_manifest(plan: Mapping) -> dict:
    """Build history SGAM90, controller29160, BP9, Mem378 and DMem162.

    Each record's ``parameters`` uses semantic controller names (no
    ``adaptive_gamma_`` prefix). ``main_cap`` excludes the prepass. The separate
    purpose and plan hash prevent historical anchors from being mistaken for
    grid progress; an execution layer may explicitly reuse identical outcomes
    only after checking full algorithm and input identity.
    """
    _validate_plan(plan)
    search = plan["hyperparameter_search"]
    single = plan["single_trajectory"]
    history = {
        k.removeprefix("adaptive_gamma_"): v for k, v in plan["theta_history"].items()
    }
    history["alpha"] = single["alpha"]
    _validate_sgam(history)
    controllers = controller_grid(plan)
    records = []
    for point in plan["problem"]["single_decoder_development_points"]:
        for total in single["total_iteration_caps"]:
            records.append(
                _record(
                    plan,
                    point,
                    "BP",
                    "baseline",
                    total,
                    0,
                    None,
                    {"alpha": single["alpha"]},
                )
            )
            for pre in single["bp_prepass_caps"]:
                for k in single["sgam_update_intervals"]:
                    records.append(
                        _record(
                            plan,
                            point,
                            "SGAM",
                            "history_structure",
                            total,
                            pre,
                            k,
                            history,
                        )
                    )
                for gamma in search["mem_gamma_grid"]:
                    records.append(
                        _record(
                            plan,
                            point,
                            "Mem",
                            "mem_grid",
                            total,
                            pre,
                            None,
                            {"alpha": single["alpha"], "gamma0": gamma},
                        )
                    )
                refinement = search["initialization_joint_refinement"]
                for a, b in itertools.product(
                    refinement["initial_gamma_lower_grid"],
                    refinement["initial_gamma_upper_grid"],
                ):
                    if not a < b:
                        raise ValueError("invalid DMem initialization interval")
                    records.append(
                        _record(
                            plan,
                            point,
                            "DMem",
                            "dmem_grid",
                            total,
                            pre,
                            None,
                            {
                                "alpha": single["alpha"],
                                "initial_gamma_min": a,
                                "initial_gamma_max": b,
                                "seed": plan["rng"]["main_decoder_seed"],
                            },
                        )
                    )
        structure = search["retuned_structure_grid"]
        for pre, k in itertools.product(structure["pre_iter"], structure["K"]):
            for parameters in controllers:
                records.append(
                    _record(
                        plan,
                        point,
                        "SGAM",
                        "controller_grid",
                        structure["total_iteration_cap"],
                        pre,
                        k,
                        parameters,
                    )
                )
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate generated configuration IDs")
    counts = {
        purpose: sum(r["purpose"] == purpose for r in records)
        for purpose in sorted({r["purpose"] for r in records})
    }
    if (
        counts["controller_grid"]
        != search["controller_structure_configurations_all_sizes"]
    ):
        raise ValueError("declared controller/structure count disagrees with manifest")
    if counts["history_structure"] != single["sgam_structural_arms_all_sizes"]:
        raise ValueError("declared history structure count disagrees with manifest")
    seed_map = {
        str(p["n"]): {
            role: role_seed(plan["protocol_name"], p["n"], role) for role in ROLES
        }
        for p in plan["problem"]["single_decoder_development_points"]
    }
    seeds = [seed for values in seed_map.values() for seed in values.values()]
    if len(set(seeds)) != len(seeds):
        raise ValueError("role seed collision")
    manifest = dict(
        schema_version=1,
        protocol_name=plan["protocol_name"],
        plan_sha256=content_hash(plan),
        records=records,
        counts=counts,
        stages=copy.deepcopy(search["training_stages"]),
        role_seeds=seed_map,
    )
    manifest["manifest_sha256"] = content_hash(manifest)
    return manifest


def initialization_refinements(records: Iterable[Mapping], plan: Mapping) -> dict:
    """Enumerate selected controllers × intervals, retaining exclusion evidence.

    Call separately for each structure's selected (at most three) controllers.
    Rejected intervals are never clipped. Parent ID preserves training lineage.
    """
    records = list(records)
    rule = plan["hyperparameter_search"]["initialization_joint_refinement"]
    if not records or len(records) > rule["controller_finalists_per_structure"]:
        raise ValueError("expected one to three controller finalists")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate finalist")
    structure_keys = ("n", "basis", "p", "rounds", "total_cap", "pre_iter", "K")
    if len({tuple(r[k] for k in structure_keys) for r in records}) != 1:
        raise ValueError("refine one structure at a time")
    accepted, excluded = [], []
    for parent in records:
        if parent["family"] != "SGAM" or parent["plan_sha256"] != content_hash(plan):
            raise ValueError("finalist family or plan identity mismatch")
        for a, b in itertools.product(
            rule["initial_gamma_lower_grid"], rule["initial_gamma_upper_grid"]
        ):
            parameters = dict(
                parent["parameters"], initial_gamma_min=a, initial_gamma_max=b
            )
            row = dict(parent_id=parent["id"], initial_gamma_min=a, initial_gamma_max=b)
            if not parameters["gamma_min"] <= a < b <= parameters["gamma_max"]:
                excluded.append(dict(row, reason="outside_gamma_bounds"))
                continue
            child = _record(
                plan,
                parent,
                "SGAM",
                "initialization_refinement",
                parent["total_cap"],
                parent["pre_iter"],
                parent["K"],
                parameters,
            )
            child["parent_id"] = parent["id"]
            child["id"] = content_hash({k: v for k, v in child.items() if k != "id"})
            accepted.append(child)
    return {
        "records": accepted,
        "excluded": excluded,
        "requested_combinations": len(accepted) + len(excluded),
    }


def select_finalists(
    outcomes: Iterable[Mapping],
    count: int,
    *,
    expected_ids: Iterable[str] | None = None,
) -> list[str]:
    """Rank complete, equally sampled results by strict/total iterations/ID.

    Require ``id, status, shots, strict, total_iterations, sample_sha256``.
    Errors and partial rows raise: the caller must explicitly resolve or record
    their disposition, never silently rank them as decoder failures.
    """
    count = _positive_int(count, "count")
    rows = list(outcomes)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or count > len(rows):
        raise ValueError("duplicate IDs or insufficient candidates")
    if expected_ids is not None:
        expected_ids = list(expected_ids)
        if len(set(expected_ids)) != len(expected_ids) or set(ids) != set(expected_ids):
            raise ValueError("stage outcomes do not cover the expected candidate set")
    for r in rows:
        if r["status"] != "completed":
            raise ValueError(f"candidate {r['id']} is not completed")
        shots = _positive_int(r["shots"], "shots")
        strict = _positive_int(r["strict"], "strict", allow_zero=True)
        _positive_int(r["total_iterations"], "total_iterations", allow_zero=True)
        if (
            strict > shots
            or not isinstance(r["sample_sha256"], str)
            or not r["sample_sha256"]
        ):
            raise ValueError("invalid failure count or missing sample identity")
    if len({(r["shots"], r["sample_sha256"]) for r in rows}) != 1:
        raise ValueError("stage results must use the same complete sample bank")
    return [
        r["id"]
        for r in sorted(
            rows, key=lambda r: (r["strict"], r["total_iterations"], r["id"])
        )[:count]
    ]
