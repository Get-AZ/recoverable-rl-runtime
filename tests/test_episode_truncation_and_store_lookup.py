from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.fenced_runner import FencedEpisodeRunner
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.store import ContentAddressedCheckpointStore
from rl_runtime.types import StepResult


@dataclass
class _TruncatingEnv:
    env_id: str = "trunc_grid_v1"
    pos: int = 0
    steps: int = 0
    truncate_on_step: int = 2
    _rng: random.Random = field(default_factory=lambda: random.Random(0))

    def reset(self, *, seed: int = 0) -> int:
        self._rng = random.Random(seed)
        self.pos = 0
        self.steps = 0
        return self.pos

    def step(self, action: int) -> StepResult[int]:
        self.steps += 1
        self.pos += int(action)
        truncated = self.steps >= self.truncate_on_step
        return StepResult(
            observation=self.pos,
            reward=0.5,
            terminated=False,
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


def test_fenced_runner_stops_on_truncated_before_exhausting_actions(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    env = _TruncatingEnv(truncate_on_step=2)
    runner = FencedEpisodeRunner(env, coordinator=coord, store=store)

    outcome = runner.run_fenced("ep-trunc", "worker-1", [2, 2, 2, 2], seed=9, now=10.0)
    assert outcome.terminated is False
    assert outcome.truncated is True
    assert outcome.steps_executed == 2
    assert outcome.last_observation == 4


def test_store_list_manifests_empty_and_ordered(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    assert store.list_manifests("ep-missing") == []

    for step in (1, 2, 3):
        ckpt = build_checkpoint(
            env_id="trunc_grid_v1",
            seed=9,
            step_count=step,
            episode_reward=float(step),
            done=False,
            env_state={"observation": step, "pos": step, "steps": step},
            rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
        )
        store.put_checkpoint("ep-ordered", ckpt)

    manifests = store.list_manifests("ep-ordered")
    assert [m.step_count for m in manifests] == [1, 2, 3]
