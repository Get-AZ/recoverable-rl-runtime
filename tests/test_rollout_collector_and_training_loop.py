from dataclasses import dataclass
from pathlib import Path
import pytest

from rl_runtime.checkpoint import Checkpoint, build_checkpoint
from rl_runtime.store import ContentAddressedCheckpointStore


@dataclass
class RolloutTransition:
    step_count: int
    reward: float
    done: bool
    pos: int


def _collect_rollout(
    ckpt: Checkpoint,
    *,
    steps: int,
    horizon: int = 4,
    step_reward: float = 1.5,
) -> tuple[Checkpoint, list[RolloutTransition]]:
    env_id = ckpt.env_id
    seed = ckpt.seed
    step_count = ckpt.step_count
    episode_reward = ckpt.episode_reward
    done = step_count >= horizon
    pos = int(ckpt.env_state["pos"])
    rng_state = dict(ckpt.rng_state)
    transitions: list[RolloutTransition] = []

    target_step = min(step_count + steps, horizon)
    while step_count < target_step and not done:
        step_count += 1
        pos += 1
        episode_reward += step_reward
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
        transitions.append(
            RolloutTransition(
                step_count=step_count,
                reward=step_reward,
                done=done,
                pos=pos,
            )
        )

    return ckpt, transitions


def _apply_policy_update(weight: float, transitions: list[RolloutTransition], *, lr: float = 0.1) -> float:
    updated = weight
    for item in transitions:
        updated += lr * item.reward
    return updated


def test_rollout_collector_and_training_update_match_resumed_run(tmp_path: Path) -> None:
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}
    initial = build_checkpoint(
        env_id="grid_v1",
        seed=11,
        step_count=0,
        episode_reward=0.0,
        done=False,
        env_state={"observation": 0, "pos": 0, "steps": 0},
        rng_state=rng_state,
    )

    # Uninterrupted path: two batches of 2 steps across horizon=4
    ckpt_after_b1, b1_full = _collect_rollout(initial, steps=2, horizon=4)
    _, b2_full = _collect_rollout(ckpt_after_b1, steps=2, horizon=4)
    full_weight = _apply_policy_update(1.0, b1_full + b2_full, lr=0.1)

    # Resumed path: persist batch 1 checkpoint, reload, collect batch 2, apply updates
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    store.put_checkpoint("ep-train", ckpt_after_b1, owner_id="trainer-1", lease_epoch=1, now=2.0)

    resumed_ckpt = store.load_latest("ep-train")
    _, b2_resumed = _collect_rollout(resumed_ckpt, steps=2, horizon=4)

    w_after_b1 = _apply_policy_update(1.0, b1_full, lr=0.1)
    resumed_weight = _apply_policy_update(w_after_b1, b2_resumed, lr=0.1)

    assert b1_full + b2_resumed == b1_full + b2_full
    assert resumed_weight == pytest.approx(full_weight)
    assert resumed_weight == pytest.approx(1.6)


def test_rollback_resets_rollout_and_training_state_consistently(tmp_path: Path) -> None:
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}
    initial = build_checkpoint(
        env_id="grid_v1",
        seed=11,
        step_count=0,
        episode_reward=0.0,
        done=False,
        env_state={"observation": 0, "pos": 0, "steps": 0},
        rng_state=rng_state,
    )

    store = ContentAddressedCheckpointStore(tmp_path / "store")
    cur = initial
    for step in range(1, 5):
        cur, _ = _collect_rollout(cur, steps=1, horizon=4)
        store.put_checkpoint("ep-train-rb", cur, owner_id="trainer-1", lease_epoch=1, now=float(step))

    store.rollback_to("ep-train-rb", step_count=2, lease_epoch=1, owner_id="trainer-1", now=10.0)
    restored = store.load_latest("ep-train-rb")
    _, suffix = _collect_rollout(restored, steps=2, horizon=4)

    assert [t.step_count for t in suffix] == [3, 4]
    assert suffix[-1].done is True
    assert _apply_policy_update(1.0, suffix, lr=0.1) == pytest.approx(1.3)
