from pathlib import Path

import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.store import ContentAddressedCheckpointStore


def _ckpt(step_count: int, reward: float = 0.5):
    return build_checkpoint(
        env_id="grid_nav_v1",
        seed=17,
        step_count=step_count,
        episode_reward=reward,
        done=False,
        env_state={"pos": [step_count, 1], "steps": step_count},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )


def test_content_addressed_dedup_and_latest_pointer(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path)
    c1 = _ckpt(step_count=1, reward=0.2)
    c1_dup = _ckpt(step_count=1, reward=0.2)

    p1 = store.put_checkpoint("ep-a", c1)
    p1_again = store.put_checkpoint("ep-a", c1_dup)
    assert p1.blob_digest == p1_again.blob_digest
    assert len(list((tmp_path / "blobs").glob("*.json"))) == 1

    c2 = _ckpt(step_count=2, reward=0.7)
    p2 = store.put_checkpoint("ep-a", c2)
    assert p2.blob_digest != p1.blob_digest

    latest = store.load_latest("ep-a")
    assert latest.step_count == 2
    assert latest.episode_reward == pytest.approx(0.7)


def test_fenced_store_rejects_stale_epoch_and_updates_on_takeover(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    store = ContentAddressedCheckpointStore(tmp_path, coordinator=coord)

    w1 = coord.acquire("ep-b", "worker-1", now=50.0)
    store.put_checkpoint("ep-b", _ckpt(step_count=1), owner_id="worker-1", lease_epoch=w1.lease_epoch, now=51.0)

    w2 = coord.acquire("ep-b", "worker-2", now=62.0)
    assert w2.lease_epoch == 2

    with pytest.raises(CheckpointError, match="Stale lease fencing token"):
        store.put_checkpoint(
            "ep-b",
            _ckpt(step_count=2),
            owner_id="worker-1",
            lease_epoch=w1.lease_epoch,
            now=63.0,
        )

    store.put_checkpoint(
        "ep-b",
        _ckpt(step_count=2, reward=1.25),
        owner_id="worker-2",
        lease_epoch=w2.lease_epoch,
        now=63.0,
    )
    latest = store.load_latest("ep-b")
    assert latest.step_count == 2
    assert latest.episode_reward == pytest.approx(1.25)


def test_manifest_listing_and_fenced_rollback(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    store = ContentAddressedCheckpointStore(tmp_path, coordinator=coord)

    w1 = coord.acquire("ep-c", "worker-1", now=10.0)
    store.put_checkpoint("ep-c", _ckpt(step_count=1, reward=0.25), owner_id="worker-1", lease_epoch=w1.lease_epoch, now=11.0)
    store.put_checkpoint("ep-c", _ckpt(step_count=2, reward=0.75), owner_id="worker-1", lease_epoch=w1.lease_epoch, now=12.0)

    manifests = store.list_manifests("ep-c")
    assert [m.step_count for m in manifests] == [1, 2]

    ckpt_step1 = store.load_manifest("ep-c", step_count=1, lease_epoch=1)
    assert ckpt_step1.episode_reward == pytest.approx(0.25)

    with pytest.raises(CheckpointError, match="Stale lease fencing token"):
        store.rollback_to(
            "ep-c",
            step_count=1,
            lease_epoch=1,
            owner_id="stale-worker",
            active_epoch=1,
            now=13.0,
        )

    ptr = store.rollback_to(
        "ep-c",
        step_count=1,
        lease_epoch=1,
        owner_id="worker-1",
        active_epoch=w1.lease_epoch,
        now=13.0,
    )
    assert ptr.step_count == 1
    assert store.load_latest("ep-c").episode_reward == pytest.approx(0.25)
def test_missing_blob_rejected_on_load_manifest_and_rollback(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path)
    ckpt = _ckpt(step_count=1, reward=0.4)
    ptr = store.put_checkpoint("ep-missing", ckpt)
    blob_path = tmp_path / "blobs" / f"{ptr.blob_digest}.json"
    blob_path.unlink()

    with pytest.raises(CheckpointError, match="Checkpoint blob missing"):
        store.load_manifest("ep-missing", step_count=1, lease_epoch=0)

    with pytest.raises(CheckpointError, match="Checkpoint blob missing"):
        store.rollback_to("ep-missing", step_count=1, lease_epoch=0)


def test_multi_episode_pointer_and_manifest_isolation(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path)
    c1 = _ckpt(step_count=1, reward=0.3)
    c2 = _ckpt(step_count=2, reward=0.9)

    store.put_checkpoint("ep-one", c1)
    store.put_checkpoint("ep-two", c1)
    store.put_checkpoint("ep-two", c2)

    assert [m.step_count for m in store.list_manifests("ep-one")] == [1]
    assert [m.step_count for m in store.list_manifests("ep-two")] == [1, 2]
    assert store.load_latest("ep-one").step_count == 1
    assert store.load_latest("ep-two").step_count == 2
def test_prune_unreferenced_blobs_preserves_referenced_blobs(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path)
    c1 = _ckpt(step_count=1, reward=0.2)
    c2 = _ckpt(step_count=2, reward=0.6)

    p1 = store.put_checkpoint("ep-gc", c1)
    p2 = store.put_checkpoint("ep-gc", c2)

    # Simulate a leftover/orphaned blob file not referenced by any manifest or pointer.
    orphan_path = tmp_path / "blobs" / ("f" * 64 + ".json")
    orphan_path.write_text("{}", encoding="utf-8")

    removed = store.prune_unreferenced_blobs()
    assert removed == [orphan_path]
    assert not orphan_path.exists()
    assert (tmp_path / "blobs" / f"{p1.blob_digest}.json").exists()
    assert (tmp_path / "blobs" / f"{p2.blob_digest}.json").exists()
def test_prune_manifests_retains_active_pointer_and_enables_blob_gc(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path)
    c1 = _ckpt(step_count=1, reward=0.1)
    c2 = _ckpt(step_count=2, reward=0.2)
    c3 = _ckpt(step_count=3, reward=0.3)

    store.put_checkpoint("ep-ret", c1)
    store.put_checkpoint("ep-ret", c2)
    p3 = store.put_checkpoint("ep-ret", c3)

    # Roll back latest pointer to step 1 while pruning so only step 1 (pointer) and step 3 (keep_last=1) remain.
    store.rollback_to("ep-ret", step_count=1, lease_epoch=0)
    removed_manifests = store.prune_manifests("ep-ret", keep_last=1)
    assert len(removed_manifests) == 1
    assert [m.step_count for m in store.list_manifests("ep-ret")] == [1, 3]

    pruned_blobs = store.prune_unreferenced_blobs()
    assert tmp_path / "blobs" / f"{p3.blob_digest}.json" not in pruned_blobs or len(pruned_blobs) == 1
    assert store.load_latest("ep-ret").step_count == 1
