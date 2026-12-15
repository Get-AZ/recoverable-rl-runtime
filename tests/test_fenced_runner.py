from pathlib import Path

import pytest

from rl_runtime.envs.grid_nav import GridNavEnv
from rl_runtime.errors import CheckpointError
from rl_runtime.fenced_runner import FencedEpisodeRunner, assert_fenced_epoch_advances
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.runner import EpisodeRunner
from rl_runtime.store import ContentAddressedCheckpointStore


def test_fenced_runner_takeover_and_resume_latest(tmp_path: Path) -> None:
    actions = ["RIGHT", "DOWN", "RIGHT", "DOWN"]
    seed = 29

    full = EpisodeRunner(GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)).run(actions, seed=seed)

    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    store = ContentAddressedCheckpointStore(tmp_path, coordinator=coord)

    runner_w1 = FencedEpisodeRunner(
        GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0),
        coordinator=coord,
        store=store,
        checkpoint_every=2,
    )
    part = runner_w1.run_fenced("ep-fenced", "worker-1", actions[:2], seed=seed, now=100.0)
    assert part.steps_executed == 2

    with pytest.raises(CheckpointError, match="active lease"):
        runner_w1.run_fenced("ep-fenced", "worker-2", actions[2:], resume_latest=True, now=102.0)

    runner_w2 = FencedEpisodeRunner(
        GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0),
        coordinator=coord,
        store=store,
        checkpoint_every=2,
    )
    resumed = runner_w2.run_fenced("ep-fenced", "worker-2", actions[2:], resume_latest=True, now=107.0)
    assert resumed.steps_executed == full.steps_executed
    assert resumed.last_observation == full.last_observation
    assert resumed.total_reward == pytest.approx(full.total_reward)

    assert_fenced_epoch_advances(coord, "ep-fenced", "worker-1", 1, now=108.0)
