from __future__ import annotations

from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.store import ContentAddressedCheckpointStore


def _sample_ckpt(step_count: int, reward: float) -> object:
    return build_checkpoint(
        env_id="grid_nav_v1",
        seed=7,
        step_count=step_count,
        episode_reward=reward,
        done=False,
        env_state={"observation": step_count, "pos": step_count, "steps": step_count},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )


def test_lease_heartbeat_and_stale_epoch_commit_rejection(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    lease_1 = coord.acquire("ep-lease-epoch", "worker-1", now=100.0, ttl_seconds=10.0)
    assert lease_1.lease_epoch == 1

    renewed = coord.heartbeat("ep-lease-epoch", owner_id="worker-1", lease_epoch=lease_1.lease_epoch, now=106.0)
    assert renewed.heartbeat_at == 106.0

    with pytest.raises(CheckpointError):
        coord.acquire("ep-lease-epoch", "worker-2", now=110.0, ttl_seconds=10.0)

    lease_2 = coord.acquire("ep-lease-epoch", "worker-2", now=117.0, ttl_seconds=10.0)
    assert lease_2.owner_id == "worker-2"
    assert lease_2.lease_epoch > lease_1.lease_epoch

    ckpt = _sample_ckpt(step_count=1, reward=1.0)
    target = tmp_path / "stale_ckpt.json"
    with pytest.raises(CheckpointError):
        coord.commit_checkpoint(
            "ep-lease-epoch",
            "worker-1",
            lease_1.lease_epoch,
            ckpt,
            target,
            now=118.0,
        )


def test_pruning_retains_referenced_blobs_and_removes_unreferenced(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    ckpt_1 = _sample_ckpt(step_count=1, reward=1.0)
    ckpt_2 = _sample_ckpt(step_count=2, reward=2.5)

    ptr_1 = store.put_checkpoint("ep-prune", ckpt_1)
    ptr_2 = store.put_checkpoint("ep-prune", ckpt_2)

    manifest_1 = Path(ptr_1.manifest_path)
    manifest_2 = Path(ptr_2.manifest_path)

    orphan_blob = store.blobs_dir / ("f" * 64 + ".json")
    orphan_blob.write_text('{"corrupt": true}', encoding="utf-8")

    pruned_manifests = store.prune_manifests("ep-prune", keep_last=1)
    assert len(pruned_manifests) == 1
    assert manifest_1 in pruned_manifests
    assert manifest_1.exists() is False
    assert manifest_2.exists() is True

    pruned_blobs = store.prune_unreferenced_blobs()
    assert orphan_blob in pruned_blobs
    assert orphan_blob.exists() is False
    assert (store.blobs_dir / f"{ptr_2.blob_digest}.json").exists()
