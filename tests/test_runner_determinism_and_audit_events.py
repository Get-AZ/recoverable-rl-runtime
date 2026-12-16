from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random

from rl_runtime.fenced_runner import FencedEpisodeRunner
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.store import ContentAddressedCheckpointStore
from rl_runtime.types import StepResult


@dataclass
class _DeterministicEnv:
    env_id: str = "det_grid_v1"
    pos: int = 0
    steps: int = 0
    _rng: random.Random = field(default_factory=lambda: random.Random(0))

    def reset(self, *, seed: int = 0) -> int:
        self._rng = random.Random(seed)
        self.pos = 0
        self.steps = 0
        return self.pos

    def step(self, action: int) -> StepResult[int]:
        self.steps += 1
        jitter = self._rng.randint(0, 2)
        self.pos += int(action) + jitter
        return StepResult(
            observation=self.pos,
            reward=float(self.pos) * 0.1,
            terminated=False,
            truncated=False,
            info={"jitter": jitter},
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


def test_fenced_runner_resumes_with_matching_rng_and_state(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    coord = LeaseCoordinator(default_ttl_seconds=10.0)

    first_runner = FencedEpisodeRunner(
        _DeterministicEnv(_rng=random.Random(42)),
        coordinator=coord,
        store=store,
    )
    first_outcome = first_runner.run_fenced("ep-det", "worker-1", [1, 2], seed=42, now=10.0)
    assert first_outcome.steps_executed == 2

    resumed_runner = FencedEpisodeRunner(
        _DeterministicEnv(_rng=random.Random(999)),
        coordinator=coord,
        store=store,
    )
    resumed_outcome = resumed_runner.run_fenced("ep-det", "worker-1", [1, 2], resume_latest=True, now=12.0)
    assert resumed_outcome.seed == 42
    assert resumed_outcome.steps_executed == 4
    assert resumed_runner.env.steps == 4
    assert resumed_outcome.last_observation == resumed_runner.env.pos
    assert resumed_runner.env.pos > 0


def test_lease_coordinator_records_audit_events_and_filters_by_action() -> None:
    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    lease = coord.acquire("ep-audit", "worker-1", now=10.0, ttl_seconds=5.0)
    coord.heartbeat("ep-audit", owner_id="worker-1", lease_epoch=lease.lease_epoch, now=12.0)

    all_events = coord.events("ep-audit")
    assert len(all_events) >= 1
    assert all_events[0].action == "acquire"

    acq_events = coord.events("ep-audit", action="acquire")
    assert len(acq_events) == 1
