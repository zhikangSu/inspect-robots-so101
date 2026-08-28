"""Tests for pre-execution review of complete VLA chunks."""

from __future__ import annotations

import numpy as np
import pytest
from inspect_robots.scene import Scene
from inspect_robots.types import Observation

from inspect_robots_so101.config import LeRobotPolicyConfig
from inspect_robots_so101.policy import LeRobotPolicy
from inspect_robots_so101.review import ChunkReviewDecision, ReviewedLeRobotPolicy


def _obs() -> Observation:
    return Observation(
        images={"front": np.zeros((4, 4, 3), dtype=np.uint8)},
        state={"joint_pos": np.arange(6, dtype=float)},
        extra={"env_step": 7},
    )


def _policy() -> LeRobotPolicy:
    return LeRobotPolicy(
        LeRobotPolicyConfig(cam_height=4, cam_width=4),
        predict_fn=lambda _obs: np.arange(18, dtype=float).reshape(3, 6),
    )


def test_review_approves_only_a_prefix_and_records_transcript() -> None:
    pol = ReviewedLeRobotPolicy(
        _policy(),
        lambda _obs, _chunk: ChunkReviewDecision(2, "prefix is safe", "codex"),
    )
    pol.reset(Scene(id="s", instruction="pick"))
    chunk = pol.act(_obs())
    assert len(chunk) == 2
    assert chunk.actions[0].meta["chunk_reviewed"] is True
    assert chunk.actions[1].meta["review_approved_steps"] == 2
    assert pol.transcript() == [
        {
            "env_step": 7,
            "proposed_steps": 3,
            "approved_steps": 2,
            "reason": "prefix is safe",
            "reviewer": "codex",
            "metadata": {},
        }
    ]


def test_rejection_holds_current_state_and_requests_safe_stop() -> None:
    pol = ReviewedLeRobotPolicy(
        _policy(),
        lambda _obs, _chunk: ChunkReviewDecision(0, "trajectory reaches table", "claude"),
    )
    pol.reset(Scene(id="s", instruction="pick"))
    chunk = pol.act(_obs())
    assert len(chunk) == 1
    assert np.array_equal(chunk.actions[0].data, np.arange(6, dtype=float))
    assert chunk.actions[0].meta["request_stop"] is True
    assert chunk.actions[0].meta["stop_reason"] == "chunk_rejected"


def test_review_rejects_invalid_decisions_and_missing_hold_state() -> None:
    with pytest.raises(ValueError, match="approved_steps"):
        ChunkReviewDecision(-1, "bad", "tester")
    with pytest.raises(ValueError, match="reason"):
        ChunkReviewDecision(0, " ", "tester")
    with pytest.raises(ValueError, match="reviewer"):
        ChunkReviewDecision(0, "bad", " ")
    with pytest.raises(ValueError, match="only valid"):
        ChunkReviewDecision(1, "bad", "tester", hold_state=(0.0,) * 6)

    too_many = ReviewedLeRobotPolicy(
        _policy(), lambda _obs, _chunk: ChunkReviewDecision(4, "too many", "tester")
    )
    too_many.reset(Scene(id="s", instruction="pick"))
    with pytest.raises(ValueError, match="chunk has only 3"):
        too_many.act(_obs())


def test_transcript_is_detached_and_reset_clears_it() -> None:
    pol = ReviewedLeRobotPolicy(
        _policy(),
        lambda _obs, _chunk: ChunkReviewDecision(1, "safe", "codex", metadata={"review_id": "r1"}),
    )
    scene = Scene(id="s", instruction="pick")
    pol.reset(scene)
    pol.act(_obs())
    transcript = pol.transcript()
    transcript[0]["metadata"]["review_id"] = "changed"
    assert pol.transcript()[0]["metadata"]["review_id"] == "r1"
    pol.reset(scene)
    assert pol.transcript() == []


def test_rejection_can_hold_a_newer_revalidated_state() -> None:
    pol = ReviewedLeRobotPolicy(
        _policy(),
        lambda _obs, _chunk: ChunkReviewDecision(
            0,
            "scene changed",
            "revalidation",
            hold_state=(5.0,) * 6,
        ),
    )
    pol.reset(Scene(id="s", instruction="pick"))
    chunk = pol.act(_obs())
    assert np.array_equal(chunk.actions[0].data, np.full(6, 5.0))
