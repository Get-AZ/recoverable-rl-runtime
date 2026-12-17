from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint, load_checkpoint, save_checkpoint
from rl_runtime.store import ContentAddressedCheckpointStore


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}
    env_state = {"observation": 7, "pos": 7, "steps": 3}
    ckpt = build_checkpoint(
        env_id="grid_v1",
        seed=123,
        step_count=3,
        episode_reward=2.5,
        done=False,
        env_state=env_state,
        rng_state=rng_state,
    )
    target = tmp_path / "ckpt_step_3.json"
    save_checkpoint(ckpt, target)
    loaded = load_checkpoint(target)

    assert loaded.env_id == "grid_v1"
    assert loaded.seed == 123
    assert loaded.step_count == 3
    assert loaded.episode_reward == pytest.approx(2.5)
    assert loaded.done is False
    assert loaded.env_state == env_state
    assert loaded.rng_state == rng_state


def test_store_retains_latest_manifests_and_prunes_unreferenced_blobs(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    for step in (1, 2, 3, 4):
        ckpt = build_checkpoint(
            env_id="grid_v1",
            seed=123,
            step_count=step,
            episode_reward=float(step),
            done=(step == 4),
            env_state={"observation": step, "pos": step, "steps": step},
            rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
        )
        store.put_checkpoint("ep-prune", ckpt)

    removed_manifests = store.prune_manifests("ep-prune", keep_last=2)
    assert len(removed_manifests) == 2

    remaining = store.list_manifests("ep-prune")
    assert [m.step_count for m in remaining] == [3, 4]

    removed_blobs = store.prune_unreferenced_blobs()
    assert len(removed_blobs) >= 1

    latest = store.load_latest("ep-prune")
    assert latest.step_count == 4
    assert latest.done is True
