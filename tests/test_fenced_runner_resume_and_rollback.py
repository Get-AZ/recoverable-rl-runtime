from __future__ import annotations

from dataclasses import dataclass
import json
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
class _CounterEnv:
    env_id: str = "counter_env_v1"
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
            reward=1.0,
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


def test_fenced_runner_resumes_from_latest_checkpoint(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    env = _CounterEnv()
    runner = FencedEpisodeRunner(env, coordinator=coord, store=store, checkpoint_every=1)

    first = runner.run_fenced("ep-resume", "worker-1", [1, 2], seed=42, now=10.0)
    assert first.steps_executed == 2
    assert first.total_reward == 2.0
    assert first.last_observation == 3

    resumed = runner.run_fenced("ep-resume", "worker-1", [5], seed=42, resume_latest=True, now=11.0)
    assert resumed.steps_executed == 3
    assert resumed.total_reward == 3.0
    assert resumed.last_observation == 8


def test_rollback_rejects_tampered_blob_digest(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    ckpt = build_checkpoint(
        env_id="counter_env_v1",
        seed=1,
        step_count=1,
        episode_reward=1.0,
        done=False,
        env_state={"observation": 1, "pos": 1, "steps": 1},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )
    ptr = store.put_checkpoint("ep-tamper", ckpt)
    blob_path = store.blobs_dir / f"{ptr.blob_digest}.json"
    payload = json.loads(blob_path.read_text(encoding="utf-8"))
    payload["episode_reward"] = 999.0
    blob_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CheckpointError):
        store.rollback_to("ep-tamper", step_count=1)
