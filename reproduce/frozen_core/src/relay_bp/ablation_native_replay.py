"""Verify selected-member replay against a complete native development shot.

No decoder, selection policy or roster is constructed here. The caller retains
the original and replay source objects, holds the coordinator lock, and derives
both contexts from their frozen originals. A successful check permits scoring
the replayed NativeShot with its actual subset posterior means; it does not make
the old 120-member scores reusable for a new subset.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

from .ablation_grid import content_hash
from .ablation_native_capture_store import (
    _context,
    make_bound_native_capture,
    audit_bound_native_capture,
)
from .ablation_native_shot_store import load_native_shot
from .ablation_scored_shot import REFERENCES, _require
from .ablation_store import digest


def verify_native_member_replay(
    original_directory,
    replayed_shot,
    *,
    original_source_inputs,
    expected_replay_context,
):
    """Return bound verification evidence; neither publish nor change the shot.

    ``original_source_inputs`` is the complete load_native_shot keyword mapping.
    The external replay context contains exactly the selected members in their
    frozen replay order, including their original seeds and constructor hashes.
    It may use a new run identity and subset execution-roster hash; sample,
    physical inputs, temperature and global shot ID must match the original.
    Caller still admits the selection manifest and checks all source originals.
    """
    original_context = copy.deepcopy(original_source_inputs["expected_context"])
    replay_context = copy.deepcopy(expected_replay_context)
    _context(original_context)
    _context(replay_context)
    for key in (
        "bank_manifest_sha256",
        "sample_sha256",
        "sample_role",
        "global_shot_id",
        "posterior_temperature",
    ):
        _require(
            replay_context[key] == original_context[key],
            f"replay changed original sample or temperature: {key}",
        )
    original_members = {m["id"]: m for m in original_context["ordered_members"]}
    selected = replay_context["ordered_members"]
    for member in selected:
        _require(
            member["id"] in original_members
            and member == original_members[member["id"]],
            "replay member identity, seed or constructor differs from original",
        )
    directory = Path(original_directory)
    original_capture, original_raw, original_check = load_native_shot(
        directory, **original_source_inputs
    )
    # The loader verifies a required original raw audit before these arrays are
    # released. Only small audited member identities are needed for comparison.
    del original_capture, original_raw
    replay_capture = make_bound_native_capture(
        replayed_shot,
        **{k: replay_context[k] for k in (*REFERENCES, "sample_role")},
    )
    physical = {
        k: original_source_inputs[k]
        for k in ("H", "O", "prior_llrs", "syndrome", "observable_bias")
    }
    replay_check = audit_bound_native_capture(
        replay_capture, expected_context=replay_context, **physical
    )
    before = original_check["capture"]
    _require(
        replay_check["factory_kind"] == before["factory_kind"],
        "replay decoder factory provenance differs from original",
    )
    original_hashes = dict(
        zip(
            original_members,
            before["member_output_sha256"],
            strict=True,
        )
    )
    replay_hashes = dict(
        zip(
            [m["id"] for m in selected],
            replay_check["member_output_sha256"],
            strict=True,
        )
    )
    for member_id, value in replay_hashes.items():
        _require(
            value == original_hashes[member_id],
            f"selected member replay differs from original captured output: {member_id}",
        )
    # Re-read file bytes after comparison. The exclusive caller lock is still
    # necessary; these checks do not provide concurrent-writer coordination.
    source_files = {
        str(directory / "complete.json"): original_check["complete_file_sha256"],
        **{str(directory / n): h for n, h in original_check["files"].items()},
        str(original_source_inputs["audit_ids_path"]): original_source_inputs[
            "expected_audit_ids_sha256"
        ],
    }
    _require(
        all(digest(path) == sha for path, sha in source_files.items()),
        "original native publication changed during replay verification",
    )
    result = dict(
        schema="bb_native_selected_member_replay_v1",
        valid=True,
        original_context=original_context,
        replay_context=replay_context,
        original_completion_content_sha256=original_check["content_sha256"],
        original_source_files_sha256=source_files,
        original_raw_required=original_check["raw_required"],
        replay_capture_content_sha256=replay_check["content_sha256"],
        selected_member_output_sha256=replay_hashes,
        selected_member_ids=[m["id"] for m in selected],
        replay_iterations=sum(map(int, replay_capture["capture_member_iterations"])),
        replay_gamma_updates=sum(
            map(int, replay_capture["capture_member_gamma_updates"])
        ),
        replay_member_decoder_seconds=math.fsum(
            map(float, replay_capture["capture_member_decoder_seconds"])
        ),
        factory_kind=replay_check["factory_kind"],
        source_originals_opened=False,
        selection_manifest_verified=False,
        decoder_trajectory_verified=False,
        scope="Captured per-member output replay only; score actual replay subsets separately; no independent confirmation",
    )
    result["content_sha256"] = content_hash(result)
    return result
