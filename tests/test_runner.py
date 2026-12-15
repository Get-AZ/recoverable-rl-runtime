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
