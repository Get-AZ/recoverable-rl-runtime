from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random

from rl_runtime.fenced_runner import FencedEpisodeRunner
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.store import ContentAddressedCheckpointStore
from rl_runtime.types import StepResult


@dataclass
class _TerminatingEnv:
    env_id: str = "term_grid_v1"
    pos: int = 0
    steps: int = 0
    terminate_on_step: int = 2
    truncate_on_step: int = 99
    _rng: random.Random = field(default_factory=lambda: random.Random(0))

    def reset(self, *, seed: int = 0) -> int:
        self._rng = random.Random(seed)
        self.pos = 0
        self.steps = 0
        return self.pos

    def step(self, action: int) -> StepResult[int]:
        self.steps += 1
        self.pos += int(action)
        terminated = self.steps >= self.terminate_on_step
        truncated = self.steps >= self.truncate_on_step
        return StepResult(
            observation=self.pos,
            reward=1.0,
            terminated=terminated,
            truncated=truncated,
            info={"step": self.steps},
        )

    def export_state(self) -> dict[str, object]:
        return {"observation": self.pos, "pos": self.pos, "steps": self.steps}

    def load_state(self, state: dict[str, object]) -> None:
        self.pos = int(state["pos"])
        self.steps = int(state["steps"])

    def export_rng(self) -> dict[str, object]:
        raw = self._rng.getstate()
        return {"version": raw[0], "state": list(raw[1]), "gauss_next": raw[2]}

    def load_rng(self, rng_state: dict[str, object]) -> None:
        self._rng.setstate((int(rng_state["version"]), tuple(rng_state["state"]), rng_state["gauss_next"]))


def test_lease_coordinator_custom_event_and_commit_tracking() -> None:
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    lease = coord.acquire("ep-term", "worker-1", now=1.0, ttl_seconds=10.0)
    coord.record_event(
        "ep-term",
        "custom_probe",
        owner_id=lease.owner_id,
        lease_epoch=lease.lease_epoch,
        now=2.0,
        detail="probe-ok",
    )

    custom_events = coord.events("ep-term", action="custom_probe")
    assert len(custom_events) == 1
    assert custom_events[0].detail == "probe-ok"


def test_fenced_runner_stops_on_terminated_before_exhausting_actions(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    env = _TerminatingEnv(terminate_on_step=2)
    runner = FencedEpisodeRunner(env, coordinator=coord, store=store)

    outcome = runner.run_fenced("ep-stop", "worker-1", [1, 1, 1, 1], seed=7, now=10.0)
    assert outcome.terminated is True
    assert outcome.truncated is False
    assert outcome.steps_executed == 2
    assert outcome.last_observation == 2
