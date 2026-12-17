from pathlib import Path
import pytest

from rl_runtime.checkpoint import Checkpoint, build_checkpoint
from rl_runtime.store import ContentAddressedCheckpointStore


def _advance_grid(
    ckpt: Checkpoint,
    *,
    max_steps: int,
    horizon: int = 4,
) -> tuple[Checkpoint, list[tuple[int, float, int, bool]]]:
    env_id = ckpt.env_id
    seed = ckpt.seed
    step_count = ckpt.step_count
    episode_reward = ckpt.episode_reward
    done = step_count >= horizon
    pos = int(ckpt.env_state["pos"])
    rng_state = dict(ckpt.rng_state)
    history: list[tuple[int, float, int, bool]] = []

    while step_count < max_steps and not done:
        step_count += 1
        pos += 1
        episode_reward += 1.5
        done = step_count >= horizon
        ckpt = build_checkpoint(
            env_id=env_id,
            seed=seed,
            step_count=step_count,
            episode_reward=episode_reward,
            done=done,
            env_state={"observation": pos, "pos": pos, "steps": step_count},
            rng_state=rng_state,
        )
        history.append((step_count, episode_reward, pos, done))

    return ckpt, history


def test_resumed_trajectory_matches_uninterrupted_run(tmp_path: Path) -> None:
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}
    initial = build_checkpoint(
        env_id="grid_v1",
        seed=7,
        step_count=0,
        episode_reward=0.0,
        done=False,
        env_state={"observation": 0, "pos": 0, "steps": 0},
        rng_state=rng_state,
    )

    _, full_history = _advance_grid(initial, max_steps=4, horizon=4)

    store = ContentAddressedCheckpointStore(tmp_path / "store")
    after_two, prefix_history = _advance_grid(initial, max_steps=2, horizon=4)
    store.put_checkpoint("ep-traj", after_two, owner_id="worker-1", lease_epoch=1, now=2.0)

    resumed_start = store.load_latest("ep-traj")
    _, suffix_history = _advance_grid(resumed_start, max_steps=4, horizon=4)

    assert prefix_history + suffix_history == full_history
    assert full_history[-1] == (4, pytest.approx(6.0), 4, True)


def test_rollback_trajectory_resumes_from_target_step(tmp_path: Path) -> None:
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}
    initial = build_checkpoint(
        env_id="grid_v1",
        seed=7,
        step_count=0,
        episode_reward=0.0,
        done=False,
        env_state={"observation": 0, "pos": 0, "steps": 0},
        rng_state=rng_state,
    )

    store = ContentAddressedCheckpointStore(tmp_path / "store")
    cur = initial
    for step in range(1, 5):
        cur, _ = _advance_grid(cur, max_steps=step, horizon=4)
        store.put_checkpoint("ep-rb-traj", cur, owner_id="worker-1", lease_epoch=1, now=float(step))

    ptr = store.rollback_to("ep-rb-traj", step_count=2, lease_epoch=1, owner_id="worker-1", now=10.0)
    assert ptr.step_count == 2

    restored = store.load_latest("ep-rb-traj")
    _, expected_suffix = _advance_grid(restored, max_steps=4, horizon=4)
    assert [row[0] for row in expected_suffix] == [3, 4]
    assert expected_suffix[-1][1] == pytest.approx(6.0)
    assert expected_suffix[-1][3] is True
