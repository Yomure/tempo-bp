"""Aggregate completed native shots into development-only member selections.

The caller owns the coordinator lock and supplies independently derived physical
inputs and context for every shot. This module reopens shot publications and the
predeclared raw-audit IDs, not run/bank/roster source originals. It never decodes,
samples, selects a structure, or writes a roster. Sizes are parameterized solely
for component tests; defaults implement the declared 120 -> 30 prefixes.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .ablation_member_selection import (
    SEMANTICS,
    _hash,
    _ids,
    _role,
    _sha,
    _shots,
    _uint,
    cache_member_rows,
    select_member_rosters,
)
from .ablation_native_capture_store import _context
from .ablation_native_shot_store import load_native_shot
from .ablation_store import digest


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def aggregate_native_selection(
    publications,
    *,
    shot_ids,
    expected_member_ids,
    sample_sha256,
    sample_role,
    truth,
    random_seed,
    pool_size=120,
    retain=30,
    prefix_sizes=(1, 5, 10, 20, 30),
):
    """Return a hashed selection plus source receipts, without publishing.

    ``publications`` yields ``(directory, source_inputs)`` once per shot, in the
    exact order of ``shot_ids``. ``source_inputs`` are the keyword arguments of
    load_native_shot, including expected_context and the externally hashed audit
    IDs file. Truth follows that same shot order. No in-memory capture is taken.
    At most one capture/raw pair is retained; compact member columns are kept
    until full coverage, then transposed through the existing cache API.
    """
    ids = _shots(shot_ids)
    members = _ids(expected_member_ids, "expected members")
    _sha(sample_sha256, "sample SHA256")
    _role(sample_role)
    size, keep = _uint(pool_size, "pool_size"), _uint(retain, "retain")
    prefixes = tuple(_uint(p, "prefix") for p in prefix_sizes)
    _uint(random_seed, "random seed")
    _require(len(members) == size and 0 < keep <= size, "invalid pool/retained size")
    _require(
        prefixes
        and prefixes == tuple(sorted(set(prefixes)))
        and all(0 < p <= keep for p in prefixes),
        "invalid prefix sizes",
    )
    truth = np.asarray(truth)
    _require(
        truth.ndim == 2
        and truth.shape[0] == len(ids)
        and truth.shape[1] > 0
        and np.all((truth == 0) | (truth == 1)),
        "truth must cover the complete ordered shot bank",
    )
    truth = truth.astype(np.uint8, copy=True)
    shape = (size, len(ids))
    valid = np.empty(shape, dtype=bool)
    costs = np.empty(shape, dtype=np.float64)
    iterations = np.empty(shape, dtype=np.uint64)
    record_indices = np.empty(shape, dtype=np.uint64)
    observables = np.empty((*shape, truth.shape[1]), dtype=np.uint8)
    pool_hashes, receipts, source_receipts = [], [], {}
    common = audit_identity = None
    directories = set()
    count = 0
    raw_count = 0
    for position, publication in enumerate(publications):
        _require(position < len(ids), "extra native shot publication")
        directory, inputs = publication
        directory = Path(directory).absolute()
        canonical_directory = directory.resolve()
        _require(
            canonical_directory not in directories, "duplicate native shot directory"
        )
        directories.add(canonical_directory)
        context = copy.deepcopy(inputs["expected_context"])
        _context(context)
        _require(
            context["global_shot_id"] == ids[position], "shot order/coverage mismatch"
        )
        _require(
            context["sample_sha256"] == sample_sha256
            and context["sample_role"] == sample_role,
            "native shot uses a different expected sample/role",
        )
        _require(
            [m["id"] for m in context["ordered_members"]] == list(members),
            "native shot does not use the complete ordered expected roster",
        )
        shared = {k: v for k, v in context.items() if k != "global_shot_id"}
        if common is None:
            common = shared
        _require(
            shared == common, "native shots mix run/bank/roster/temperature/context"
        )
        audit_path = Path(inputs["audit_ids_path"]).resolve()
        audit_sha = inputs["expected_audit_ids_sha256"]
        _sha(audit_sha, "audit IDs SHA256")
        current_audit = (str(audit_path), audit_sha)
        if audit_identity is None:
            audit_identity = current_audit
            audit_raw = audit_path.read_bytes()
            _require(
                hashlib.sha256(audit_raw).hexdigest() == audit_sha,
                "audit IDs hash mismatch",
            )
            audit_ids = _shots(json.loads(audit_raw))
            _require(
                set(audit_ids) <= set(ids), "raw audit IDs outside complete shot bank"
            )
            source_receipts[str(audit_path)] = audit_sha
        _require(current_audit == audit_identity, "native shots mix raw audit subsets")
        complete_path = directory / "complete.json"
        capture, raw, checked = load_native_shot(directory, **inputs)
        complete_sha = checked["complete_file_sha256"]
        _require(checked["valid"] is True, "native shot audit did not pass")
        rows = checked["capture"]["selection_rows"]
        _require(
            [r["member_id"] for r in rows] == list(members),
            "audited rows have wrong roster",
        )
        source_pool = rows[0]["source_pool_sha256"]
        for index, (row, member) in enumerate(zip(rows, common["ordered_members"])):
            _require(
                row["shot_id"] == ids[position]
                and row["sample_sha256"] == sample_sha256
                and row["sample_role"] == sample_role
                and row["cache_semantics"] == SEMANTICS
                and row["source_pool_sha256"] == source_pool
                and row["native_roster_sha256"] == common["native_source_roster_sha256"]
                and row["constructor_overrides_sha256"]
                == member["constructor_overrides_sha256"],
                "audited member row source mismatch",
            )
            valid[index, position] = row["valid"]
            costs[index, position] = row["prior_cost"]
            iterations[index, position] = row["iterations"]
            observables[index, position] = row["observables"]
            record_indices[index, position] = row["reference_record_index"] or 0
        pool_hashes.append(source_pool)
        source_receipts[str(complete_path)] = complete_sha
        for name, sha in checked["files"].items():
            source_receipts[str(directory / name)] = sha
        receipts.append(
            dict(
                shot_id=ids[position],
                directory=str(directory),
                completion_file_sha256=complete_sha,
                completion_content_sha256=checked["content_sha256"],
                component_files_sha256=dict(checked["files"]),
                raw_required=checked["raw_required"],
            )
        )
        raw_count += int(checked["raw_required"])
        count += 1
        # In particular release raw posterior arrays before loading the next shot.
        del capture, raw, checked, rows, row
    _require(count == len(ids), "missing native shot publications")
    _require(raw_count == len(audit_ids), "incomplete raw audit subset coverage")

    caches = []
    for index, member in enumerate(common["ordered_members"]):

        def rows():
            for position, shot_id in enumerate(ids):
                yield dict(
                    member_id=member["id"],
                    shot_id=shot_id,
                    sample_sha256=sample_sha256,
                    sample_role=sample_role,
                    cache_semantics=SEMANTICS,
                    valid=bool(valid[index, position]),
                    prior_cost=float(costs[index, position]),
                    observables=observables[index, position].tolist(),
                    iterations=int(iterations[index, position]),
                    constructor_overrides_sha256=member["constructor_overrides_sha256"],
                    source_pool_sha256=pool_hashes[position],
                    native_roster_sha256=common["native_source_roster_sha256"],
                    reference_record_index=(
                        int(record_indices[index, position])
                        if valid[index, position]
                        else None
                    ),
                )

        caches.append(
            cache_member_rows(
                rows(),
                member_id=member["id"],
                shot_ids=ids,
                sample_sha256=sample_sha256,
                sample_role=sample_role,
            )
        )
    del valid, costs, iterations, record_indices, observables
    selection = select_member_rosters(
        caches,
        truth=truth,
        shot_ids=ids,
        sample_sha256=sample_sha256,
        sample_role=sample_role,
        expected_member_ids=members,
        random_seed=random_seed,
        pool_size=size,
        retain=keep,
        prefix_sizes=prefixes,
    )
    _require(
        all(digest(p) == sha for p, sha in source_receipts.items()),
        "native source file changed during aggregation",
    )
    result = dict(
        schema="bb_native_selection_aggregation_v1",
        selection=selection,
        common_context=common,
        audit_ids_sha256=audit_identity[1],
        shot_receipts=receipts,
        source_files_sha256=source_receipts,
        complete_shots=count,
        raw_audit_shots=raw_count,
        source_originals_opened=False,
        decoder_trajectory_verified=False,
        scope="Parameterized development aggregation; caller admits source originals and formal protocol; no independent confirmation or publication",
    )
    result["content_sha256"] = _hash(result)
    return result
