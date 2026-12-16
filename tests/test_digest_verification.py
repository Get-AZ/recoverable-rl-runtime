from __future__ import annotations

from pathlib import Path

import pytest

from rl_runtime.errors import CheckpointError
from rl_runtime.store import ContentAddressedCheckpointStore, make_test_checkpoint


def test_store_recovery_rejects_blob_digest_mismatch(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path)
    ckpt1 = make_test_checkpoint(step_count=1, reward=0.25)
    ckpt2 = make_test_checkpoint(step_count=2, reward=0.50)

    store.put_checkpoint("ep-digest", ckpt1)
    store.put_checkpoint("ep-digest", ckpt2)

    digest2 = store.compute_digest(ckpt2)
    blob2_path = store.blobs_dir / f"{digest2}.json"
    ckpt1_blob_text = (store.blobs_dir / f"{store.compute_digest(ckpt1)}.json").read_text(encoding="utf-8")
    blob2_path.write_text(ckpt1_blob_text, encoding="utf-8")

    with pytest.raises(CheckpointError, match="digest mismatch"):
        store.load_manifest("ep-digest", step_count=2)

    with pytest.raises(CheckpointError, match="digest mismatch"):
        store.rollback_to("ep-digest", step_count=2)

    with pytest.raises(CheckpointError, match="digest mismatch"):
        store.load_latest("ep-digest")
