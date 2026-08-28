"""Human or agent review of complete LeRobot action chunks before execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.scene import Scene
from inspect_robots.types import Action, ActionChunk, Observation

from inspect_robots_so101 import packing
from inspect_robots_so101.policy import LeRobotPolicy


@dataclass(frozen=True)
class ChunkReviewDecision:
    """A bounded decision over one proposed VLA action chunk.

    ``approved_steps=0`` rejects the proposal. Positive values approve only the
    corresponding prefix; a reviewer can never append or rewrite motor commands.
    """

    approved_steps: int
    reason: str
    reviewer: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    hold_state: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.approved_steps < 0:
            raise ValueError("approved_steps must be >= 0")
        if not self.reason.strip():
            raise ValueError("reason must be non-empty")
        if not self.reviewer.strip():
            raise ValueError("reviewer must be non-empty")
        if self.approved_steps > 0 and self.hold_state is not None:
            raise ValueError("hold_state is only valid when rejecting a chunk")


ChunkReviewer = Callable[[Observation, ActionChunk], ChunkReviewDecision]


class ReviewedLeRobotPolicy:
    """Wrap a LeRobot policy and require one review per inferred action chunk.

    Approval may only shorten a chunk. Rejection emits one absolute hold action
    carrying ``request_stop`` so no proposed VLA action reaches the embodiment.
    This safe-stop behavior is deliberate; a higher-level harness may start a
    separate recovery phase after observing the recorded rejection.
    """

    def __init__(self, policy: LeRobotPolicy, reviewer: ChunkReviewer) -> None:
        self.policy = policy
        self.reviewer = reviewer
        self.info = PolicyInfo(
            name="reviewed_lerobot",
            action_space=policy.info.action_space,
            observation_space=policy.info.observation_space,
            control_hz=policy.info.control_hz,
        )
        self.config = PolicyConfig(action_horizon=policy.config.action_horizon)
        self._decisions: list[dict[str, Any]] = []

    def reset(self, scene: Scene) -> None:
        """Reset the wrapped VLA and clear this trial's review transcript."""
        self.policy.reset(scene)
        self._decisions.clear()

    def act(self, observation: Observation) -> ActionChunk:
        """Infer, review, and return only the approved proposal prefix."""
        chunk = self.policy.act(observation)
        decision = self.reviewer(observation, chunk)
        if decision.approved_steps > len(chunk):
            raise ValueError(
                f"review approved {decision.approved_steps} steps, but chunk has only {len(chunk)}"
            )
        record = {
            "env_step": observation.extra.get("env_step"),
            "proposed_steps": len(chunk),
            "approved_steps": decision.approved_steps,
            "reason": decision.reason,
            "reviewer": decision.reviewer,
            "metadata": dict(decision.metadata),
        }
        self._decisions.append(record)
        review_meta = {
            "chunk_reviewed": True,
            "review_approved_steps": decision.approved_steps,
            "review_reason": decision.reason,
            "reviewer": decision.reviewer,
            **dict(decision.metadata),
        }
        if decision.approved_steps == 0:
            # The wrapped LeRobotPolicy has already validated this state key
            # before returning its proposal.
            hold_source = (
                decision.hold_state
                if decision.hold_state is not None
                else observation.state[packing.STATE_KEY]
            )
            hold = packing.validate_dim(hold_source).copy()
            return ActionChunk(
                actions=[
                    Action(
                        data=hold,
                        meta={
                            **review_meta,
                            "request_stop": True,
                            "stop_reason": "chunk_rejected",
                        },
                    )
                ],
                control_hz=chunk.control_hz,
                inference_latency_s=chunk.inference_latency_s,
                meta=review_meta,
            )
        approved = [
            replace(action, meta={**dict(action.meta), **review_meta})
            for action in chunk.actions[: decision.approved_steps]
        ]
        return replace(chunk, actions=approved, meta={**dict(chunk.meta), **review_meta})

    def transcript(self) -> list[dict[str, Any]]:
        """Return a detached audit record of review decisions in this trial."""
        return [
            {
                **entry,
                "metadata": dict(entry["metadata"]),
            }
            for entry in self._decisions
        ]
