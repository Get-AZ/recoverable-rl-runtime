from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.store import ContentAddressedCheckpointStore


def test_second_seeded_environment_checkpoint_and_rollback(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}

    for env_id, seed in (("grid_v1", 101), ("line_world_v1", 202)):
        for step in (1, 2, 3):
            ckpt = build_checkpoint(
                env_id=env_id,
                seed=seed,
                step_count=step,
                episode_reward=float(step) * 0.5,
                done=(step == 3),
                env_state={"observation": step, "pos": step, "steps": step},
                rng_state=rng_state,
            )
            store.put_checkpoint(f"ep-{env_id}", ckpt, owner_id="worker-1", lease_epoch=1, now=float(step))

        ptr = store.rollback_to(f"ep-{env_id}", step_count=1, lease_epoch=1, owner_id="worker-1", now=9.0)
        assert ptr.step_count == 1
        restored = store.load_latest(f"ep-{env_id}")
        assert restored.env_id == env_id
        assert restored.seed == seed
        assert restored.step_count == 1
        assert restored.episode_reward == pytest.approx(0.5)
