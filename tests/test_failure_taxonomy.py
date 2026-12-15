import json
from pathlib import Path

import pytest

from rl_runtime.checkpoint import build_checkpoint, load_checkpoint, save_checkpoint
from rl_runtime.envs.grid_nav import GridNavEnv
from rl_runtime.errors import CheckpointError, InfraError, InvalidObservationError
from rl_runtime.runner import EpisodeRunner
from rl_runtime.types import ReplayMode, StepResult


class _FlakyEnv(GridNavEnv):
    def __init__(self, fail_times: int) -> None:
        super().__init__(width=4, height=4, max_steps=10, slip_prob=0.0)
        self.remaining_failures = fail_times
        self.calls = 0

    def step(self, action: str):
        self.calls += 1
        if self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise InfraError("simulated worker timeout")
        return super().step(action)


class _BadObsEnv(GridNavEnv):
    def step(self, action: str):
        return StepResult(
            observation=None,  # type: ignore[arg-type]
            reward=0.0,
            terminated=False,
            truncated=False,
            replay_mode=ReplayMode.DETERMINISTIC,
        )


def test_infra_error_retries_within_budget() -> None:
    env = _FlakyEnv(fail_times=2)
    runner = EpisodeRunner(env, max_infra_retries=2)
    outcome = runner.run(["RIGHT"], seed=1)

    assert outcome.steps_executed == 1
    assert outcome.infra_retries == 2
    assert env.calls == 3


def test_infra_error_exceeding_budget_raises() -> None:
    env = _FlakyEnv(fail_times=3)
    runner = EpisodeRunner(env, max_infra_retries=2)

    with pytest.raises(InfraError):
        runner.run(["RIGHT"], seed=1)


def test_invalid_observation_raises() -> None:
    runner = EpisodeRunner(_BadObsEnv())
    with pytest.raises(InvalidObservationError):
        runner.run(["RIGHT"], seed=1)


def test_checkpoint_corruption_and_schema_mismatch_raise(tmp_path: Path) -> None:
    env = GridNavEnv()
    env.reset(seed=5)
    ckpt = build_checkpoint(
        env_id=env.env_id,
        seed=5,
        step_count=0,
        episode_reward=0.0,
        done=False,
        env_state=env.export_state(),
        rng_state=env.export_rng(),
    )
    good_path = tmp_path / "ckpt.json"
    save_checkpoint(ckpt, good_path)

    # Tamper with payload without updating checksum
    raw = json.loads(good_path.read_text(encoding="utf-8"))
    raw["step_count"] = 99
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(tampered_path)

    # Schema version mismatch
    raw_ver = json.loads(good_path.read_text(encoding="utf-8"))
    raw_ver["schema_version"] = 999
    ver_path = tmp_path / "bad_ver.json"
    ver_path.write_text(json.dumps(raw_ver), encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(ver_path)
