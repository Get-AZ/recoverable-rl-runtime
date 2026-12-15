from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Protocol, TypeVar

ObsT = TypeVar("ObsT")
ActT = TypeVar("ActT")


class ReplayMode(str, Enum):
    DETERMINISTIC = "deterministic"
    RECORDED_EXTERNAL = "recorded_external"
    LIVE_NONDETERMINISTIC = "live_nondeterministic"


@dataclass(frozen=True)
class StepResult(Generic[ObsT]):
    observation: ObsT
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)
    replay_mode: ReplayMode = ReplayMode.DETERMINISTIC

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


@dataclass(frozen=True)
class Checkpoint:
    schema_version: int
    env_id: str
    seed: int
    step_count: int
    episode_reward: float
    done: bool
    env_state: dict[str, Any]
    rng_state: dict[str, Any]
    checksum: str


class RecoverableEnv(Protocol[ObsT, ActT]):
    env_id: str

    def reset(self, *, seed: int) -> ObsT: ...

    def step(self, action: ActT) -> StepResult[ObsT]: ...

    def export_state(self) -> dict[str, Any]: ...

    def load_state(self, state: dict[str, Any]) -> None: ...

    def export_rng(self) -> dict[str, Any]: ...

    def load_rng(self, rng_state: dict[str, Any]) -> None: ...