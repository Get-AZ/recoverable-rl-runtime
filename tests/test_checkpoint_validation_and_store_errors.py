from __future__ import annotations

from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.store import ContentAddressedCheckpointStore


def _valid_ckpt(step_count: int = 1, reward: float = 0.5) -> object:
    return build_checkpoint(
        env_id="grid_nav_v1",
        seed=11,
        step_count=step_count,
        episode_reward=reward,
        done=False,
        env_state={"observation": step_count, "pos": step_count, "steps": step_count},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )


def test_build_checkpoint_computes_deterministic_checksum_and_preserves_fields() -> None:
    ckpt_a = _valid_ckpt(step_count=3, reward=1.5)
    ckpt_b = _valid_ckpt(step_count=3, reward=1.5)
    ckpt_c = _valid_ckpt(step_count=4, reward=1.5)

    assert ckpt_a.checksum == ckpt_b.checksum
    assert ckpt_a.checksum != ckpt_c.checksum
    assert ckpt_a.env_id == "grid_nav_v1"
    assert ckpt_a.step_count == 3


def test_store_prune_protects_latest_pointer_and_idempotent_blob_gc(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    ptr_1 = store.put_checkpoint("ep-zero-keep", _valid_ckpt(step_count=1, reward=1.0))
    ptr_2 = store.put_checkpoint("ep-zero-keep", _valid_ckpt(step_count=2, reward=2.0))

    with pytest.raises(ValueError):
        store.prune_manifests("ep-zero-keep", keep_last=-1)

    pruned = store.prune_manifests("ep-zero-keep", keep_last=0)
    assert len(pruned) == 1
    assert Path(ptr_1.manifest_path) in pruned
    assert Path(ptr_1.manifest_path).exists() is False
    assert Path(ptr_2.manifest_path).exists() is True

    first_gc = store.prune_unreferenced_blobs()
    assert len(first_gc) >= 1
    second_gc = store.prune_unreferenced_blobs()
    assert second_gc == []
