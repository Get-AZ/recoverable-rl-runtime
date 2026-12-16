from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.fenced_runner import FencedEpisodeRunner
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.store import ContentAddressedCheckpointStore
from rl_runtime.types import StepResult


@dataclass
class _GridEnv:
    env_id: str = "grid_nav_v1"
    pos: int = 0
    steps: int = 0
    _rng: random.Random = random.Random(0)

    def reset(self, *, seed: int = 0) -> int:
        self._rng = random.Random(seed)
        self.pos = 0
        self.steps = 0
        return self.pos

    def step(self, action: int) -> StepResult[int]:
        self.steps += 1
        self.pos += int(action)
        return StepResult(
            observation=self.pos,
            reward=0.5,
            terminated=False,
            truncated=False,
            info={},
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


def test_run_fenced_resume_rejects_mismatched_env_id(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    ckpt = build_checkpoint(
        env_id="other_env_v9",
        seed=1,
        step_count=2,
        episode_reward=1.0,
        done=False,
        env_state={"observation": 2, "pos": 2, "steps": 2},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )
    store.put_checkpoint("ep-env-mismatch", ckpt)

    runner = FencedEpisodeRunner(_GridEnv(env_id="grid_nav_v1"), coordinator=coord, store=store)
    with pytest.raises(ValueError, match="does not match env"):
        runner.run_fenced("ep-env-mismatch", "worker-1", [1], resume_latest=True, now=20.0)


def test_run_fenced_rejects_contending_active_lease_before_ttl(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    runner = FencedEpisodeRunner(_GridEnv(), coordinator=coord, store=store)

    coord.acquire("ep-active-lock", "worker-1", now=30.0, ttl_seconds=10.0)
    with pytest.raises(CheckpointError):
        runner.run_fenced("ep-active-lock", "worker-2", [1], now=35.0)
