#!/usr/bin/env python3
"""Independent, read-only mathematical audit of an explicit standalone stage.

No decoder is run. Completion is established from the requested roster, frozen
bank, SQLite block coverage and artifacts, never from the producer status flag.
"""

from __future__ import annotations

import argparse
from collections import deque
import fcntl
import hashlib
import heapq
import json
import math
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
    sys.path.insert(0, str(item))

import numpy as np
from scipy.sparse import load_npz
from relay_bp.ablation_grid import content_hash
from relay_bp.ablation_store import digest, write_json
from run_sgam_p004_consistency import array_bundle_sha256, sparse_matrix_sha256


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def audit_scheduling_identity(identity, launch):
    """Check declared scheduling identity, without inferring actual concurrency."""
    present = ("scheduling" in identity, "scheduling" in launch)
    if present == (False, False):
        require(identity.get("run_kind") != "joint_search",
                "joint search scheduling provenance required")
        return dict(policy="legacy_not_recorded", runtime_concurrency_verified=False)
    require(all(present), "incomplete scheduling provenance")
    policy = identity["scheduling"]
    require(policy == launch["scheduling"], "launch scheduling provenance mismatch")
    require(
        isinstance(policy, dict)
        and set(policy)
        == {
            "policy",
            "workers",
            "max_inflight",
            "refill",
            "minimum_free_gib",
            "storage_reserve_policy",
        },
        "unknown scheduling fields",
    )
    workers, reserve = policy["workers"], policy["minimum_free_gib"]
    require(type(workers) is int and 1 <= workers <= 16, "invalid scheduling workers")
    require(
        type(policy["max_inflight"]) is int and policy["max_inflight"] == 2 * workers,
        "invalid scheduling inflight bound",
    )
    require(
        type(reserve) in (int, float) and math.isfinite(reserve) and reserve >= 0,
        "invalid scheduling storage reserve",
    )
    require(
        policy["policy"] == "bounded_prefetch_v1"
        and policy["refill"] == "after_each_publication"
        and policy["storage_reserve_policy"]
        == "stop_new_dispatch_then_drain_submitted",
        "unsupported scheduling policy",
    )
    if identity.get("run_kind") == "initialization_refinement":
        require(workers == 16, "refinement requires sixteen scheduling workers")
    if identity.get("run_kind") == "single_parameter_selection":
        require(workers == 16, "selection requires sixteen scheduling workers")
    if identity.get("run_kind") == "joint_search":
        require(workers == 16 and reserve >= 40,
                "joint search requires sixteen workers and 40 GiB reserve")
    return dict(policy=dict(policy), runtime_concurrency_verified=False)


def safe_path(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "artifact path escapes run root")
    return path


def load_bank(root, n, grid_hash, identity, role="controller_training"):
    require(
        role in ("controller_training", "structure_member_selection"),
        "unsupported bank role",
    )
    path = root / f"BB{n}-X-p004/{role}"
    require(
        digest(path / "manifest.json") == identity["bank_sha256"][str(n)],
        "bank manifest identity mismatch",
    )
    m = read_json(path / "manifest.json")
    require(
        (m["n"], m["basis"], m["p"], m["role"]) == (n, "X", 0.004, role),
        "bank cell mismatch",
    )
    if role == "structure_member_selection":
        require(
            type(m["shots"]) is int and m["shots"] == 32768,
            "selection bank must contain 32768 shots",
        )
    require(m["grid_manifest_sha256"] == grid_hash, "bank/grid mismatch")
    for name, sha in m["files"].items():
        require(digest(safe_path(path, name)) == sha, f"bank file corrupt: {name}")
    h, o = load_npz(path / "H.npz").tocsr(), load_npz(path / "O.npz").tocsr()
    require(
        h.shape == (m["num_detectors"], m["num_variables"])
        and o.shape == (m["num_observables"], m["num_variables"]),
        "bank matrix shape",
    )
    require(
        sparse_matrix_sha256(h) == m["H_sha256"]
        and sparse_matrix_sha256(o) == m["O_sha256"],
        "bank matrix hash",
    )
    require(
        np.all(h.data == 1)
        and np.all(o.data == 1)
        and h.has_canonical_format
        and o.has_canonical_format,
        "noncanonical binary matrix",
    )
    with np.load(path / "samples.npz", allow_pickle=False) as raw:
        a = {key: raw[key] for key in raw.files}
    require(array_bundle_sha256(a) == m["sample_content_sha256"], "sample content hash")
    require(
        np.array_equal(a["shots"], np.arange(m["shots"], dtype=np.uint64)),
        "sample shot IDs",
    )
    for key, width in (
        ("detectors", m["num_detectors"]),
        ("observables", m["num_observables"]),
    ):
        require(
            a[key].dtype == np.uint8 and a[key].shape == (m["shots"], (width + 7) // 8),
            "sample packed dimensions",
        )
    for key, width in (
        ("syndrome_bias", m["num_detectors"]),
        ("observable_bias", m["num_observables"]),
    ):
        require(a[key].shape == (width,) and np.all(a[key] <= 1), "invalid bias")
    priors = a["priors"]
    require(
        priors.shape == (m["num_variables"],)
        and np.all(np.isfinite(priors))
        and np.all((priors > 0) & (priors < 1)),
        "invalid priors",
    )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        llr = np.log((1 - priors) / priors)
    require(np.all(np.isfinite(llr)), "nonfinite physical LLR")
    det = (
        np.unpackbits(a["detectors"], axis=1, count=h.shape[0], bitorder="little")
        ^ a["syndrome_bias"]
    )
    truth = np.unpackbits(a["observables"], axis=1, count=o.shape[0], bitorder="little")
    return dict(h=h, o=o, arrays=a, det=det, truth=truth, metadata=m, llr=llr)


def exact_constraints(h, syndrome):
    """Independent degree-one parity substitution in original coordinates."""
    if not np.any(np.diff(h.indptr) == 1):
        return np.zeros(h.shape[1], dtype=bool), np.zeros(h.shape[1], dtype=np.uint8)
    rows = [set(h.indices[h.indptr[r] : h.indptr[r + 1]]) for r in range(h.shape[0])]
    neighbors = [set() for _ in range(h.shape[1])]
    for r, cols in enumerate(rows):
        for c in cols:
            neighbors[c].add(r)
    todo = deque(r for r, cols in enumerate(rows) if len(cols) == 1)
    reduced = syndrome.copy()
    mask = np.zeros(h.shape[1], dtype=bool)
    values = np.zeros(h.shape[1], dtype=np.uint8)
    while todo:
        r = todo.popleft()
        if len(rows[r]) != 1:
            continue
        c = next(iter(rows[r]))
        mask[c], values[c] = True, reduced[r]
        for neighbor in sorted(neighbors[c]):
            rows[neighbor].remove(c)
            reduced[neighbor] ^= values[c]
            if len(rows[neighbor]) == 1:
                todo.append(neighbor)
    return mask, values


def audit_artifact(path, record, bank, start, stop, audit_ids):
    with np.load(path, allow_pickle=False) as raw:
        v = {key: raw[key] for key in raw.files}
    count, width = stop - start, bank["h"].shape[1]
    require(
        v["shot_id"].dtype == np.uint64
        and np.array_equal(v["shot_id"], np.arange(start, stop, dtype=np.uint64)),
        "block shot IDs",
    )
    require(
        v["corrections"].dtype == np.uint8
        and v["corrections"].shape == (count, (width + 7) // 8),
        "correction shape",
    )
    c = np.unpackbits(v["corrections"], axis=1, count=width, bitorder="little")
    require(
        np.array_equal(np.packbits(c, axis=1, bitorder="little"), v["corrections"]),
        "nonzero correction padding",
    )
    valid = np.all((bank["h"] @ c.T).T % 2 == bank["det"][start:stop], axis=1)
    pred = ((bank["o"] @ c.T).T % 2).astype(np.uint8) ^ bank["arrays"][
        "observable_bias"
    ]
    mismatch = np.any(pred != bank["truth"][start:stop], axis=1)
    for key, expected in (
        ("valid", valid),
        ("predicted", pred),
        ("mismatch", mismatch),
        ("strict", ~valid | mismatch),
    ):
        require(np.array_equal(v[key], expected), f"mathematical mismatch: {key}")
    for key in ("iterations", "gamma_updates", "prepass_iterations", "main_iterations"):
        require(
            v[key].dtype == np.uint64 and v[key].shape == (count,),
            f"invalid integer field {key}",
        )
    pre, main, total = v["prepass_iterations"], v["main_iterations"], v["iterations"]
    require(
        np.all((total > 0) & (total <= record["total_cap"])), "total iteration bounds"
    )
    require(
        np.all(pre <= record["pre_iter"]) and np.all(main <= record["main_cap"]),
        "stage iteration bounds",
    )
    require(np.array_equal(total, pre + main), "stage iteration sum")
    require(
        np.all(pre[main > 0] == record["pre_iter"]),
        "main began before failed prepass cap",
    )
    require(
        np.all(valid[main == 0]) and np.all(pre[main == 0] > 0),
        "invalid prepass-only result",
    )
    require(np.all(main[~valid] == record["main_cap"]), "invalid main stopped early")
    expected_stage = np.where(valid, np.where(main == 0, 0, 1), -1)
    require(
        np.array_equal(v["candidate_stage"], expected_stage), "candidate stage mismatch"
    )
    updates = np.zeros(count, dtype=np.uint64)
    if record["family"] == "SGAM":
        updates[main > 0] = (main[main > 0] - 1) // record["K"]
    require(np.array_equal(updates, v["gamma_updates"]), "gamma cadence count mismatch")
    for key in ("prior_quality", "posterior_cost_free", "decoder_seconds"):
        require(
            v[key].shape == (count,) and np.all(np.isfinite(v[key])),
            f"nonfinite or malformed {key}",
        )
    require(np.all(v["decoder_seconds"] >= 0), "negative decode time")
    for i in np.flatnonzero(valid):
        quality = math.fsum(float(x) for x in bank["llr"][c[i] == 1])
        require(
            math.isclose(quality, v["prior_quality"][i], rel_tol=1e-10, abs_tol=1e-8),
            "prior quality mismatch",
        )
    require(
        np.all(v["prior_quality"][~valid] == np.finfo(np.float64).max),
        "invalid fallback quality mismatch",
    )
    require(v["posterior_sha256"].shape == (count,), "posterior hashes shape")
    require(v["posterior_sha256"].dtype == np.dtype("S64"), "posterior hashes dtype")
    require(
        all(
            len(x) == 64 and all(chr(c) in "0123456789abcdef" for c in x)
            for x in v["posterior_sha256"]
        ),
        "malformed posterior hash",
    )
    expected_audits = np.array(
        sorted(s for s in audit_ids if start <= s < stop), dtype=np.uint64
    )
    require(
        np.array_equal(v["audit_shot_id"], expected_audits),
        "posterior audit subset coverage",
    )
    for key in ("audit_posterior", "audit_fixed_mask", "audit_fixed_values"):
        require(v[key].shape == (len(expected_audits), width), f"invalid {key} shape")
    for j, shot in enumerate(expected_audits):
        i = int(shot) - start
        posterior = v["audit_posterior"][j]
        mask, values = exact_constraints(bank["h"], bank["det"][int(shot)])
        require(
            np.array_equal(v["audit_fixed_mask"][j], mask)
            and np.array_equal(v["audit_fixed_values"][j], values),
            "exact constraints mismatch",
        )
        require(np.all(np.isfinite(posterior[~mask])), "nonfinite free audit posterior")
        expected_inf = np.where(values[mask] == 0, np.inf, -np.inf)
        require(np.array_equal(posterior[mask], expected_inf), "fixed posterior signs")
        require(np.array_equal(c[i, mask], values[mask]), "fixed correction mismatch")
        sha = hashlib.sha256(np.asarray(posterior, dtype="<f8").tobytes()).hexdigest()
        require(
            v["posterior_sha256"][i].decode() == sha, "audit posterior hash mismatch"
        )
        score = math.fsum(float(x) for x in posterior[(~mask) & (c[i] == 1)])
        require(
            score == v["posterior_cost_free"][i], "posterior sufficient score mismatch"
        )
    return dict(
        shots=count,
        strict=int(np.count_nonzero(~valid | mismatch)),
        total_iterations=sum(int(x) for x in total),
    )


def refinement_context(path, banks, grid, shots, ids, identity):
    """Verify the new run's identity against the original selection evidence."""
    if path is None:
        require(
            identity.get("run_kind") is None,
            "refinement run requires explicit manifest",
        )
        return {r["id"]: r for r in grid["records"]}, {}
    from bb_refinement_manifest import load_refinement, refinement_identity

    manifest = load_refinement(path, banks)
    require(manifest.get("scope_revision") == identity.get("scope_revision"),
            "refinement scope identity mismatch")
    extra = refinement_identity(path, manifest)
    require(
        manifest["source_grid_sha256"] == grid["manifest_sha256"]
        and identity["grid_sha256"] == grid["manifest_sha256"],
        "refinement/original grid identity mismatch",
    )
    require(
        all(identity.get(k) == v for k, v in extra.items()),
        "refinement run identity mismatch",
    )
    require(
        shots == 16384
        and list(ids) == manifest["selected_ids"]
        and identity["block_size"] == 16,
        "refinement requires full selected IDs, 16384 shots and block size 16",
    )
    require(
        identity["bank_sha256"]
        == {n: b["manifest_sha256"] for n, b in manifest["bank_identities"].items()},
        "refinement bank identity mismatch",
    )
    return {r["id"]: r for r in manifest["records"]}, dict(
        **extra,
        parent_configuration_ids=manifest["selected_parent_ids"],
        source_audit_identity=manifest["source_audit_identity"],
    )


def selection_context(path, banks, grid, shots, ids, identity):
    from bb_single_selection_manifest import load_selection, selection_identity

    manifest = load_selection(path, banks)
    require(manifest.get("scope_revision") == identity.get("scope_revision"),
            "selection scope identity mismatch")
    extra = selection_identity(path, manifest)
    require(
        manifest["source_grid_sha256"] == grid["manifest_sha256"]
        and identity["grid_sha256"] == grid["manifest_sha256"],
        "selection/original grid identity mismatch",
    )
    require(
        all(identity.get(k) == v for k, v in extra.items()),
        "selection run identity mismatch",
    )
    require(
        type(shots) is int
        and shots == 32768
        and list(ids) == manifest["selected_ids"]
        and type(identity["block_size"]) is int
        and identity["block_size"] == 16,
        "selection requires full selected IDs, 32768 shots and block size 16",
    )
    require(
        identity["bank_sha256"]
        == {n: b["manifest_sha256"] for n, b in manifest["bank_identities"].items()},
        "selection bank identity mismatch",
    )
    require(
        identity.get("audit_policy")
        == "smallest SHA256 over complete selection bank; min(32,N)",
        "selection posterior audit policy mismatch",
    )
    return {r["id"]: r for r in manifest["records"]}, extra


def joint_context(path, banks, grid, shots, ids, identity):
    from bb_joint_manifest import load_joint, joint_identity

    manifest = load_joint(path, banks)
    extra = joint_identity(path, manifest)
    require(manifest.get("scope_revision") == identity.get("scope_revision"),
            "joint scope identity mismatch")
    require(manifest["source_grid_sha256"] == grid["manifest_sha256"],
            "joint/original grid identity mismatch")
    require(all(identity.get(k) == v for k, v in extra.items()),
            "joint run identity mismatch")
    selection = manifest["bank_role"] == "structure_member_selection"
    allowed_shots = (32768,) if selection else (1024, 4096, 16384)
    records = {r["id"]: r for r in manifest["records"]}
    require(type(shots) is int and shots in allowed_shots
            and isinstance(ids, list) and bool(ids)
            and len(set(ids)) == len(ids) and set(ids) <= records.keys()
            and type(identity["block_size"]) is int and identity["block_size"] == 16,
            "joint requires frozen shot stage, distinct manifest subset and block size 16")
    require(identity["bank_sha256"] == {
        n: b["manifest_sha256"] for n, b in manifest["bank_identities"].items()
    }, "joint bank identity mismatch")
    require(identity.get("audit_policy") == (
        "smallest SHA256 over complete selection bank; min(32,N)" if selection
        else "smallest SHA256 over complete training bank; min(32,N)"
    ), "joint posterior audit policy mismatch")
    return records, extra, manifest["bank_role"]


def audit_stage(
    banks, run, shots, ids, refinement_manifest=None, selection_manifest=None,
    scope_revision=None, prefix_admission=None, joint_manifest=None,
):
    banks, run = Path(banks).resolve(), Path(run).resolve()
    require(
        isinstance(shots, int)
        and shots > 0
        and bool(ids)
        and len(set(ids)) == len(ids),
        "invalid explicit stage roster",
    )
    lock = open(run / "coordinator.lock", "r")
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return _audit_stage_locked(
            banks, run, shots, ids, refinement_manifest, selection_manifest,
            scope_revision, prefix_admission, joint_manifest,
        )
    finally:
        lock.close()


def _audit_stage_locked(
    banks, run, shots, ids, refinement_manifest=None, selection_manifest=None,
    scope_revision=None, prefix_admission=None, joint_manifest=None,
    *, derive_scope_prefix=False,
):
    require(
        sum(p is not None for p in (refinement_manifest, selection_manifest, joint_manifest)) <= 1,
        "joint, selection and refinement cannot share a run",
    )
    grid = read_json(banks / "grid_manifest.json")
    require(
        content_hash({k: v for k, v in grid.items() if k != "manifest_sha256"})
        == grid["manifest_sha256"],
        "grid manifest hash",
    )
    records = {r["id"]: r for r in grid["records"]}
    require(len(records) == len(grid["records"]), "duplicate manifest configuration")
    for record in records.values():
        require(
            content_hash({k: v for k, v in record.items() if k != "id"})
            == record["id"],
            "record content hash",
        )
        require(record["plan_sha256"] == grid["plan_sha256"], "record plan hash")
    identity, launch = read_json(run / "identity.json"), read_json(
        run / "launch_provenance.json"
    )
    scope = None
    if scope_revision is not None:
        from bb_scope_revision import scope_binding
        scope = scope_binding(scope_revision, grid)
    require(identity.get("scope_revision") == scope, "explicit scope identity mismatch")
    prefix = None
    if prefix_admission is not None:
        from bb_prefix_admission import load_admission
        require(scope is not None and refinement_manifest is None
                and selection_manifest is None and joint_manifest is None and not derive_scope_prefix,
                "prefix audit requires scoped controller execution")
        prefix = load_admission(prefix_admission, grid, scope, banks)
        require(identity.get("prefix_admission") == prefix.identity()["prefix_admission"],
                "prefix admission execution identity mismatch")
    else:
        require("prefix_admission" not in identity, "explicit prefix admission required")
    if joint_manifest is not None:
        records, refinement_metadata, joint_role = joint_context(
            joint_manifest, banks, grid, shots, ids, identity
        )
    elif selection_manifest is not None:
        records, refinement_metadata = selection_context(
            selection_manifest, banks, grid, shots, ids, identity
        )
    else:
        records, refinement_metadata = refinement_context(
            refinement_manifest, banks, grid, shots, ids, identity
        )
    role = joint_role if joint_manifest is not None else (
        "structure_member_selection"
        if selection_manifest is not None
        else "controller_training"
    )
    require(
        all(records[i]["sample_role"] == role for i in ids if i in records),
        "record bank role differs from explicit run kind",
    )
    require(set(ids) <= set(records), "roster ID missing from configuration manifest")
    if scope is not None:
        require(all(records[i]["n"] in scope["sizes"] for i in ids),
                "audited configuration outside revised scope")
    require(identity["grid_sha256"] == grid["manifest_sha256"], "run/grid identity")
    for key, source in (
        ("code", "git_commit"),
        ("extension", "relay_bp_extension_sha256"),
        ("python", "python"),
        ("dependencies", "dependencies"),
        ("thread_environment", "thread_environment"),
    ):
        require(identity[key] == launch[source], f"launch provenance mismatch: {key}")
    scheduling = audit_scheduling_identity(identity, launch)
    block_size = identity["block_size"]
    require(isinstance(block_size, int) and 1 <= block_size <= 64, "invalid block size")
    data = {
        n: load_bank(banks, n, grid["manifest_sha256"], identity, role)
        for n in {records[i]["n"] for i in ids}
    }
    # Only the separate scope-reuse auditor invokes this internal derivation.
    # It never writes an aggregate or a completion flag to the historical run.
    if derive_scope_prefix:
        require(shots == 1024 and refinement_manifest is None
                and selection_manifest is None and joint_manifest is None and block_size == 16,
                "scope reuse is restricted to the original 1024-shot prefix")
        require(all(records[i]["purpose"] == "controller_grid"
                    and records[i]["n"] in (72, 144) for i in ids),
                "scope reuse accepts only BB72/144 controller prefixes")
        by_id = None
    else:
        outcomes = read_json(run / f"outcomes-{shots}.json")
        by_id = {r["id"]: r for r in outcomes}
        require(len(by_id) == len(outcomes) and set(by_id) == set(ids),
                "outcomes roster mismatch")
    db = sqlite3.connect((run / "trials.sqlite").as_uri() + "?mode=ro", uri=True)
    results, blocks_checked, posterior_shots = [], 0, 0
    try:
        require(
            db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
            "SQLite integrity failure",
        )
        for key in ids:
            record, bank = records[key], data[records[key]["n"]]
            require(shots <= bank["metadata"]["shots"], "insufficient frozen shots")
            expected_audits = heapq.nsmallest(
                32,
                range(bank["metadata"]["shots"]),
                key=lambda s: content_hash(
                    [grid["protocol_name"], record["n"], "X", 0.004, key, s]
                ),
            )
            audit_root = prefix.run if prefix is not None and shots == 1024 else run
            require(read_json(audit_root / "audits" / f"{key}.json") == expected_audits,
                    "frozen audit IDs mismatch")
            if prefix is not None:
                require(read_json(prefix.run / "audits" / f"{key}.json") == expected_audits,
                        "historical prefix frozen audit IDs mismatch")
            rows = db.execute(
                "SELECT start,stop,state,path,sha,summary FROM blocks WHERE id=? AND start<? ORDER BY start,stop",
                (key, shots),
            ).fetchall()
            imported = {}
            if prefix is not None:
                require(block_size == 16 and shots >= 1024,
                        "prefix audit block size/target mismatch")
                require(all(row[0] >= 1024 for row in rows),
                        "new producer ledger overlaps historical prefix")
                for start in range(0, 1024, block_size):
                    block = prefix.get_block(record, start, start + block_size)
                    imported[start] = block
                    rows.append((start, start + block_size, "completed", None,
                                 block["sha256"], json.dumps(block["summary"])))
                rows.sort(key=lambda row: row[0])
            expected_ranges = [
                (s, min(shots, s + block_size)) for s in range(0, shots, block_size)
            ]
            require(
                [(r[0], r[1]) for r in rows] == expected_ranges,
                "block coverage gap/overlap",
            )
            summary = dict(shots=0, strict=0, total_iterations=0)
            for start, stop, state, relative, sha, stored in rows:
                require(state == "completed", "noncompleted block in requested stage")
                path = imported[start]["path"] if start in imported else safe_path(run, relative)
                require(digest(path) == sha, "committed block hash mismatch")
                checked = audit_artifact(
                    path, record, bank, start, stop, expected_audits
                )
                require(checked == json.loads(stored), "database summary mismatch")
                for field in summary:
                    summary[field] += checked[field]
                blocks_checked += 1
            expected = dict(
                id=key,
                n=record["n"],
                status="completed",
                **summary,
                sample_sha256=bank["metadata"]["sample_content_sha256"],
            )
            if by_id is not None:
                require(expected == by_id[key], "stage outcome summary mismatch")
            results.append(expected)
            posterior_shots += sum(s < shots for s in expected_audits)
    finally:
        db.close()
    if prefix is not None:
        prefix.verify_boundary()
        prefix.close()
    if refinement_manifest is not None:
        _, current_metadata = refinement_context(
            refinement_manifest, banks, grid, shots, ids, identity
        )
        require(
            current_metadata == refinement_metadata,
            "refinement sources changed during audit",
        )
    if selection_manifest is not None:
        _, current_metadata = selection_context(
            selection_manifest, banks, grid, shots, ids, identity
        )
        require(
            current_metadata == refinement_metadata,
            "selection sources changed during audit",
        )
    if joint_manifest is not None:
        _, current_metadata, _ = joint_context(
            joint_manifest, banks, grid, shots, ids, identity
        )
        require(current_metadata == refinement_metadata,
                "joint sources changed during audit")
    scope_metadata = {} if scope is None else {"scope_revision": scope}
    if prefix_admission is not None:
        scope_metadata["prefix_producer_identity"] = prefix.producer_identity
    return dict(
        valid=True,
        scope=(
            "single SGAM parameter selection only"
            if selection_manifest is not None
            else (
                "initialization refinement training only"
                if refinement_manifest
                else "explicit standalone development stage only"
            )
        ),
        **refinement_metadata,
        **scope_metadata,
        shots_per_configuration=shots,
        configuration_count=len(ids),
        blocks_checked=blocks_checked,
        posterior_samples_checked=posterior_shots,
        grid_sha256=grid["manifest_sha256"],
        identity=identity,
        scheduling_identity=scheduling,
        outcomes=results,
        limitations=[
            "No decoder execution or whole-trajectory proof",
            "Full posterior source checked only on prespecified subset",
            "Saved provenance checked for consistency; current audit host need not match producer",
            "Not a complete experiment or confirmation audit",
        ],
        prior_quality_tolerance=dict(relative=1e-10, absolute=1e-8),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--shots", type=int, required=True)
    parser.add_argument("--refinement-manifest", type=Path)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--joint-manifest", type=Path)
    parser.add_argument("--scope-revision", type=Path)
    parser.add_argument("--prefix-admission", type=Path)
    parser.add_argument(
        "--ids",
        type=Path,
        required=True,
        help="Frozen JSON list of expected configuration IDs",
    )
    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="New report path, never overwrite an earlier audit",
    )
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists")
    try:
        report = audit_stage(
            args.banks,
            args.run,
            args.shots,
            read_json(args.ids),
            args.refinement_manifest,
            args.selection_manifest,
            args.scope_revision,
            args.prefix_admission,
            args.joint_manifest,
        )
    except Exception as error:
        write_json(
            args.report,
            dict(
                valid=False,
                scope=(
                    "single SGAM parameter selection only"
                    if args.selection_manifest is not None
                    else (
                        "initialization refinement training only"
                        if args.refinement_manifest
                        else "explicit standalone development stage only"
                    )
                ),
                error=f"{type(error).__name__}: {error}",
            ),
        )
        raise
    write_json(args.report, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("outcomes", "identity")},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
