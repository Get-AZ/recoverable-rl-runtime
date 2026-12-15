from pathlib import Path

from rl_runtime.checkpoint import build_checkpoint, load_checkpoint, save_checkpoint
from rl_runtime.envs.grid_nav import GridNavEnv


def test_forced_restart_matches_uninterrupted_trajectory(tmp_path: Path) -> None:
    seed = 42
    actions = ["RIGHT", "DOWN", "RIGHT", "DOWN", "RIGHT", "DOWN"]
    split_at = 2

    # 1. Uninterrupted run
    env_full = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.25)
    env_full.reset(seed=seed)
    full_tail = []
    for idx, act in enumerate(actions):
        res = env_full.step(act)
        if idx >= split_at:
            full_tail.append((res.observation, res.reward, res.terminated, res.truncated, res.info["actual_action"]))

    # 2. Interrupted run: step through split_at, save checkpoint, simulate worker restart
    env_a = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.25)
    env_a.reset(seed=seed)
    episode_reward = 0.0
    step_count = 0
    done = False
    for act in actions[:split_at]:
        res = env_a.step(act)
        episode_reward += res.reward
        step_count += 1
        done = res.done

    ckpt_path = tmp_path / "ckpt_step2.json"
    ckpt = build_checkpoint(
        env_id=env_a.env_id,
        seed=seed,
        step_count=step_count,
        episode_reward=episode_reward,
        done=done,
        env_state=env_a.export_state(),
        rng_state=env_a.export_rng(),
    )
    save_checkpoint(ckpt, ckpt_path)

    # Fresh worker/environment instance restoring from disk checkpoint
    env_restarted = GridNavEnv(width=4, height=4, max_steps=10, slip_prob=0.25)
    loaded = load_checkpoint(ckpt_path)
    env_restarted.load_state(loaded.env_state)
    env_restarted.load_rng(loaded.rng_state)

    restarted_tail = []
    for act in actions[split_at:]:
        res = env_restarted.step(act)
        restarted_tail.append((res.observation, res.reward, res.terminated, res.truncated, res.info["actual_action"]))

    assert restarted_tail == full_tail