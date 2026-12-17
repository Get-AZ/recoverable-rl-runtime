from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.store import ContentAddressedCheckpointStore


def test_store_load_manifest_by_step_and_epoch(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    for step, reward in ((1, 1.0), (2, 2.5), (3, 4.0)):
        ckpt = build_checkpoint(
            env_id="grid_v1",
            seed=99,
            step_count=step,
            episode_reward=reward,
            done=(step == 3),
            env_state={"observation": step, "pos": step, "steps": step},
            rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
        )
        store.put_checkpoint("ep-lookup", ckpt, owner_id="worker-1", lease_epoch=2, now=float(step))

    loaded = store.load_manifest("ep-lookup", step_count=2, lease_epoch=2)
    assert loaded.step_count == 2
    assert loaded.episode_reward == pytest.approx(2.5)
    assert loaded.env_state["pos"] == 2

    with pytest.raises(Exception):
        store.load_manifest("ep-lookup", step_count=2, lease_epoch=99)


def test_store_rollback_to_updates_latest_checkpoint(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    for step in (1, 2, 3):
        ckpt = build_checkpoint(
            env_id="grid_v1",
            seed=99,
            step_count=step,
            episode_reward=float(step * 10),
            done=(step == 3),
            env_state={"observation": step, "pos": step, "steps": step},
            rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
        )
        store.put_checkpoint("ep-rollback", ckpt, owner_id="worker-1", lease_epoch=1, now=float(step))

    ptr = store.rollback_to("ep-rollback", step_count=2, lease_epoch=1, owner_id="worker-1", now=10.0)
    assert ptr.step_count == 2

    latest = store.load_latest("ep-rollback")
    assert latest.step_count == 2
    assert latest.episode_reward == pytest.approx(20.0)
    assert latest.done is False
