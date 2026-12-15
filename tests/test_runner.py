import math
from pathlib import Path

import pytest

from rl_runtime.envs.grid_nav import GridNavEnv
from rl_runtime.errors import InvalidObservationError
from rl_runtime.runner import EpisodeRunner
from rl_runtime.types import ReplayMode, StepResult


class _BadRewardEnv(GridNavEnv):
    def __init__(self, bad_reward: object) -> None:
        super().__init__(width=4, height=4, max_steps=10, slip_prob=0.0)
        self.bad_reward = bad_reward

    def step(self, action: str):
        res = super().step(action)
        return StepResult(
            observation=res.observation,
            reward=self.bad_reward,  # type: ignore[arg-type]
            terminated=res.terminated,
            truncated=res.truncated,
            info=res.info,
            replay_mode=ReplayMode.DETERMINISTIC,
        )


@pytest.mark.parametrize("bad_reward", [math.nan, math.inf, -math.inf, "0.0", True])
def test_invalid_reward_raises(bad_reward: object) -> None:
    runner = EpisodeRunner(_BadRewardEnv(bad_reward))
    with pytest.raises(InvalidObservationError):
        runner.run(["RIGHT"], seed=1)


def test_checkpoint_every_and_resume(tmp_path: Path) -> None:
    actions = ["RIGHT", "DOWN", "RIGHT", "DOWN"]
    seed = 19

    env_full = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)
    full_outcome = EpisodeRunner(env_full).run(actions, seed=seed)

    env_part = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)
    runner_part = EpisodeRunner(
        env_part,
        checkpoint_dir=tmp_path,
        checkpoint_every=2,
    )
    first_half = runner_part.run(actions[:2], seed=seed)
    assert first_half.steps_executed == 2
    assert first_half.last_checkpoint_path is not None
    assert first_half.last_checkpoint_path.exists()

    env_resumed = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)
    runner_resumed = EpisodeRunner(
        env_resumed,
        checkpoint_dir=tmp_path,
        checkpoint_every=2,
    )
    resumed_outcome = runner_resumed.run(
        actions[2:],
        resume_from=first_half.last_checkpoint_path,
    )
    assert resumed_outcome.steps_executed == 4
    assert resumed_outcome.last_observation == full_outcome.last_observation
    assert resumed_outcome.total_reward == pytest.approx(full_outcome.total_reward)


class _FlakyStepEnv(GridNavEnv):
    def __init__(self, fail_times: int) -> None:
        super().__init__(width=4, height=4, max_steps=10, slip_prob=0.0)
        self.fail_times = fail_times
        self.calls = 0

    def step(self, action: str):
        self.calls += 1
        if self.calls <= self.fail_times:
            from rl_runtime.errors import InfraError

            raise InfraError("simulated worker drop")
        return super().step(action)


def test_infra_error_exhausted_raises_without_advancing() -> None:
    from rl_runtime.errors import InfraError

    env = _FlakyStepEnv(fail_times=3)
    runner = EpisodeRunner(env, max_infra_retries=2)
    with pytest.raises(InfraError):
        runner.run(["RIGHT", "DOWN"], seed=7)
    assert env.calls == 3


def test_corrupt_checkpoint_raises_checkpoint_error(tmp_path: Path) -> None:
    from rl_runtime.errors import CheckpointError

    ckpt_path = tmp_path / "tampered.json"
    env = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)
    runner = EpisodeRunner(env, checkpoint_dir=tmp_path, checkpoint_every=1)
    outcome = runner.run(["RIGHT"], seed=5)
    assert outcome.last_checkpoint_path is not None

    raw = outcome.last_checkpoint_path.read_text(encoding="utf-8")
    ckpt_path.write_text(raw.replace("\"step_count\": 1", "\"step_count\": 99"), encoding="utf-8")

    with pytest.raises(CheckpointError):
        EpisodeRunner(GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)).run(
            ["DOWN"],
            resume_from=ckpt_path,
        )


def test_stochastic_slip_checkpoint_resume_matches_full_run(tmp_path: Path) -> None:
    actions = ["RIGHT", "RIGHT", "DOWN", "DOWN", "LEFT"]
    seed = 42

    full_outcome = EpisodeRunner(
        GridNavEnv(width=5, height=5, max_steps=10, slip_prob=0.35)
    ).run(actions, seed=seed)

    first = EpisodeRunner(
        GridNavEnv(width=5, height=5, max_steps=10, slip_prob=0.35),
        checkpoint_dir=tmp_path,
        checkpoint_every=1,
    ).run(actions[:2], seed=seed)

    resumed = EpisodeRunner(
        GridNavEnv(width=5, height=5, max_steps=10, slip_prob=0.35),
        checkpoint_dir=tmp_path,
        checkpoint_every=1,
    ).run(actions[2:], resume_from=first.last_checkpoint_path)

    assert resumed.steps_executed == full_outcome.steps_executed
    assert resumed.last_observation == full_outcome.last_observation
    assert resumed.total_reward == pytest.approx(full_outcome.total_reward)


def test_schema_version_mismatch_raises_checkpoint_error(tmp_path: Path) -> None:
    import json
    from rl_runtime.errors import CheckpointError

    env = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)
    outcome = EpisodeRunner(env, checkpoint_dir=tmp_path, checkpoint_every=1).run(["RIGHT"], seed=3)
    assert outcome.last_checkpoint_path is not None

    payload = json.loads(outcome.last_checkpoint_path.read_text(encoding="utf-8"))
    payload["schema_version"] = payload["schema_version"] + 99
    bad_ckpt = tmp_path / "bad_schema.json"
    bad_ckpt.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CheckpointError):
        EpisodeRunner(GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)).run(
            ["DOWN"],
            resume_from=bad_ckpt,
        )


def test_env_id_mismatch_raises_value_error(tmp_path: Path) -> None:
    from rl_runtime.envs.inventory_coord import InventoryCoordEnv

    nav_env = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)
    outcome = EpisodeRunner(nav_env, checkpoint_dir=tmp_path, checkpoint_every=1).run(["RIGHT"], seed=11)
    assert outcome.last_checkpoint_path is not None

    inv_env = InventoryCoordEnv()
    with pytest.raises(ValueError, match="env_id"):
        EpisodeRunner(inv_env).run([], resume_from=outcome.last_checkpoint_path)  # type: ignore[arg-type]


def test_inventory_coord_checkpoint_resume_parity(tmp_path: Path) -> None:
    from rl_runtime.envs.inventory_coord import InventoryCoordEnv

    seed = 23
    actions = ["RESERVE_1", "HANDOFF", "RESERVE_2", "HANDOFF"]

    full = EpisodeRunner(InventoryCoordEnv()).run(actions, seed=seed)

    first = EpisodeRunner(
        InventoryCoordEnv(),
        checkpoint_dir=tmp_path,
        checkpoint_every=2,
    ).run(actions[:2], seed=seed)
    assert first.last_checkpoint_path is not None

    resumed = EpisodeRunner(
        InventoryCoordEnv(),
        checkpoint_dir=tmp_path,
        checkpoint_every=2,
    ).run(actions[2:], resume_from=first.last_checkpoint_path)

    assert resumed.steps_executed == full.steps_executed
    assert resumed.last_observation == full.last_observation
    assert resumed.total_reward == pytest.approx(full.total_reward)
    assert resumed.terminated == full.terminated
    assert resumed.truncated == full.truncated
