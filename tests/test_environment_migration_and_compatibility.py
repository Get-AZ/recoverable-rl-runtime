from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.store import ContentAddressedCheckpointStore


def test_legacy_environment_migration_and_retention_compatibility(tmp_path: Path) -> None:
    legacy_records = [
        {"t": 1, "r": 1.0, "terminal": False, "x": 10},
        {"t": 2, "r": 2.5, "terminal": False, "x": 20},
        {"t": 3, "r": 4.0, "terminal": True, "x": 30},
    ]
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}
    store = ContentAddressedCheckpointStore(tmp_path / "store")

    for rec in legacy_records:
        ckpt = build_checkpoint(
            env_id="migrated_env_v1",
            seed=303,
            step_count=int(rec["t"]),
            episode_reward=float(rec["r"]),
            done=bool(rec["terminal"]),
            env_state={"observation": int(rec["x"]), "pos": int(rec["x"]), "steps": int(rec["t"])},
            rng_state=rng_state,
        )
        store.put_checkpoint("ep-migrated", ckpt, owner_id="migrator-1", lease_epoch=1, now=float(rec["t"]))

    store.rollback_to("ep-migrated", step_count=2, lease_epoch=1, owner_id="migrator-1", now=8.0)
    store.prune_manifests("ep-migrated", keep_last=2)
    store.prune_unreferenced_blobs()

    restored = store.load_latest("ep-migrated")
    assert restored.env_id == "migrated_env_v1"
    assert restored.seed == 303
    assert restored.step_count == 2
    assert restored.episode_reward == pytest.approx(2.5)
    assert restored.env_state["pos"] == 20
