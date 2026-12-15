from pathlib import Path

import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.envs.grid_nav import GridNavEnv
from rl_runtime.envs.inventory_coord import InventoryCoordEnv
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


def test_expired_lease_commit_rejected_and_heartbeat_renewal_succeeds(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=4.0)
    lease = coord.acquire("ep-ttl", "worker-a", now=10.0)
    lease = coord.heartbeat("ep-ttl", "worker-a", lease.lease_epoch, now=13.0)
    assert not lease.is_expired(now=16.5)

    ckpt = build_checkpoint(
        env_id="grid_nav_v1",
        seed=7,
        step_count=1,
        episode_reward=0.1,
        done=False,
        env_state={"pos": [1, 0], "steps": 1},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )
    with pytest.raises(CheckpointError, match="Lease expired"):
        coord.commit_checkpoint("ep-ttl", "worker-a", lease.lease_epoch, ckpt, tmp_path / "expired.json", now=17.5)


def test_inventory_coord_fenced_takeover_parity(tmp_path: Path) -> None:
    actions = ["RESERVE_1", "HANDOFF", "RESERVE_2", "HANDOFF"]
    seed = 31

    full = EpisodeRunner(InventoryCoordEnv()).run(actions, seed=seed)

    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    store = ContentAddressedCheckpointStore(tmp_path, coordinator=coord)

    w1_runner = FencedEpisodeRunner(
        InventoryCoordEnv(),
        coordinator=coord,
        store=store,
        checkpoint_every=2,
    )
    w1_runner.run_fenced("ep-inv", "picker-worker", actions[:2], seed=seed, now=200.0)

    w2_runner = FencedEpisodeRunner(
        InventoryCoordEnv(),
        coordinator=coord,
        store=store,
        checkpoint_every=2,
    )
    resumed = w2_runner.run_fenced("ep-inv", "allocator-worker", actions[2:], resume_latest=True, now=206.0)
    assert resumed.steps_executed == full.steps_executed
    assert resumed.last_observation == full.last_observation
    assert resumed.total_reward == pytest.approx(full.total_reward)
def test_fenced_takeover_rollback_and_resume_parity(tmp_path: Path) -> None:
    actions = ["RIGHT", "DOWN", "RIGHT", "DOWN"]
    seed = 41

    expected_full = EpisodeRunner(GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0)).run(
        actions,
        seed=seed,
    )

    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    store = ContentAddressedCheckpointStore(tmp_path, coordinator=coord)

    w1 = FencedEpisodeRunner(
        GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0),
        coordinator=coord,
        store=store,
        checkpoint_every=1,
    )
    w1.run_fenced("ep-rb-resume", "worker-1", actions[:2], seed=seed, now=10.0)

    # Acquire after TTL expiry to advance epoch to 2, roll back latest pointer to step 1, then resume.
    lease_w2 = coord.acquire("ep-rb-resume", "worker-2", now=16.0)
    store.rollback_to(
        "ep-rb-resume",
        step_count=1,
        lease_epoch=1,
        owner_id="worker-2",
        active_epoch=lease_w2.lease_epoch,
        now=16.0,
    )
    # Advance past 5.0s TTL from 16.0 so run_fenced acquires at epoch 3 without a release method.
    w2 = FencedEpisodeRunner(
        GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.0),
        coordinator=coord,
        store=store,
        checkpoint_every=1,
    )
    resumed = w2.run_fenced("ep-rb-resume", "worker-2", actions[1:], seed=seed, resume_latest=True, now=22.0)
    assert resumed.steps_executed == expected_full.steps_executed
    assert resumed.last_observation == expected_full.last_observation
    assert resumed.total_reward == pytest.approx(expected_full.total_reward)
