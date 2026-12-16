from __future__ import annotations

from pathlib import Path

from rl_runtime.store import ContentAddressedCheckpointStore, make_test_checkpoint


def test_prune_keep_last_zero_preserves_pointer_manifest_and_prunes_blobs(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path)
    ckpt1 = make_test_checkpoint(step_count=1, reward=0.1)
    ckpt2 = make_test_checkpoint(step_count=2, reward=0.2)
    ckpt3 = make_test_checkpoint(step_count=3, reward=0.3)

    store.put_checkpoint("ep-gc", ckpt1)
    store.put_checkpoint("ep-gc", ckpt2)
    ptr3 = store.put_checkpoint("ep-gc", ckpt3)

    removed_manifests = store.prune_manifests("ep-gc", keep_last=0)
    assert len(removed_manifests) == 2
    assert Path(ptr3.manifest_path).exists()

    removed_blobs = store.prune_unreferenced_blobs()
    assert len(removed_blobs) == 2
    assert (store.blobs_dir / f"{ptr3.blob_digest}.json").exists()


def test_prune_tolerates_corrupt_pointer_json(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path)
    ckpt1 = make_test_checkpoint(step_count=1, reward=0.1)
    ckpt2 = make_test_checkpoint(step_count=2, reward=0.2)
    store.put_checkpoint("ep-corrupt-ptr", ckpt1)
    store.put_checkpoint("ep-corrupt-ptr", ckpt2)

    (store.pointers_dir / "ep-corrupt-ptr.json").write_text("{not-valid-json", encoding="utf-8")

    removed_manifests = store.prune_manifests("ep-corrupt-ptr", keep_last=1)
    assert len(removed_manifests) == 1
    removed_blobs = store.prune_unreferenced_blobs()
    assert len(removed_blobs) == 1
