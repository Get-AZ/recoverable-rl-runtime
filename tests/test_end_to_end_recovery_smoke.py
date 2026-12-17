from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.store import ContentAddressedCheckpointStore


def test_end_to_end_rollout_takeover_rollback_and_gc_smoke(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}

    for step in (1, 2, 3):
        ckpt = build_checkpoint(
            env_id="grid_v1",
            seed=7,
            step_count=step,
            episode_reward=float(step),
            done=(step == 3),
            env_state={"observation": step, "pos": step, "steps": step},
            rng_state=rng_state,
        )
        store.put_checkpoint("ep-e2e", ckpt, owner_id="worker-1", lease_epoch=1, now=float(step))

    store.put_checkpoint(
        "ep-e2e",
        build_checkpoint(
            env_id="grid_v1",
            seed=7,
            step_count=4,
            episode_reward=-5.0,
            done=True,
            env_state={"observation": 4, "pos": 4, "steps": 4},
            rng_state=rng_state,
        ),
        owner_id="worker-2",
        lease_epoch=2,
        now=5.0,
    )

    ptr = store.rollback_to("ep-e2e", step_count=2, lease_epoch=1, owner_id="worker-2", now=6.0)
    assert ptr.step_count == 2
    store.prune_manifests("ep-e2e", keep_last=2)
    store.prune_unreferenced_blobs()

    restored = store.load_latest("ep-e2e")
    assert restored.step_count == 2
    assert restored.episode_reward == pytest.approx(2.0)
