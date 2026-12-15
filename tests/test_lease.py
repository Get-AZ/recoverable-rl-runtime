from pathlib import Path

import pytest

from rl_runtime.checkpoint import build_checkpoint, load_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.lease import LeaseCoordinator


def _sample_checkpoint(step_count: int = 2):
    return build_checkpoint(
        env_id="grid_nav_v1",
        seed=11,
        step_count=step_count,
        episode_reward=0.5,
        done=False,
        env_state={"pos": [1, 1], "steps": step_count},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )


def test_lease_takeover_increments_epoch_and_rejects_stale_commit(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    w1 = coord.acquire("ep-1", "worker-a", now=100.0)
    assert w1.lease_epoch == 1

    with pytest.raises(CheckpointError, match="active lease"):
        coord.acquire("ep-1", "worker-b", now=105.0)

    w2 = coord.acquire("ep-1", "worker-b", now=111.0)
    assert w2.lease_epoch == 2
    assert w2.owner_id == "worker-b"

    ckpt = _sample_checkpoint(step_count=3)
    with pytest.raises(CheckpointError, match="Stale lease fencing token"):
        coord.commit_checkpoint("ep-1", "worker-a", w1.lease_epoch, ckpt, tmp_path / "stale.json", now=112.0)

    saved = coord.commit_checkpoint("ep-1", "worker-b", w2.lease_epoch, ckpt, tmp_path / "valid.json", now=112.0)
    loaded = load_checkpoint(saved)
    assert loaded.step_count == 3


def test_heartbeat_keeps_lease_alive_until_stalled(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    lease = coord.acquire("ep-2", "worker-a", now=10.0)

    lease = coord.heartbeat("ep-2", "worker-a", lease.lease_epoch, now=14.0)
    assert not lease.is_expired(now=18.5)

    ckpt = _sample_checkpoint(step_count=1)
    with pytest.raises(CheckpointError, match="Lease expired"):
        coord.commit_checkpoint("ep-2", "worker-a", lease.lease_epoch, ckpt, tmp_path / "late.json", now=19.5)
def test_lease_coordinator_records_audit_events() -> None:
    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    l1 = coord.acquire("ep-audit", "w1", now=1.0)
    coord.heartbeat("ep-audit", "w1", l1.lease_epoch, now=3.0)
    coord.record_event("ep-audit", "rollback", owner_id="w2", lease_epoch=2, now=8.0, detail="to step 1")
    evs = coord.events("ep-audit")
    assert len(evs) >= 2
    assert [e.episode_id for e in evs] == ["ep-audit"] * len(evs)
    assert evs[-1].action == "rollback"
    assert evs[-1].lease_epoch == 2
def test_rollback_records_lease_audit_event(tmp_path) -> None:
    from rl_runtime.store import ContentAddressedCheckpointStore, make_test_checkpoint

    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    store = ContentAddressedCheckpointStore(tmp_path, coordinator=coord)
    l1 = coord.acquire("ep-audit-rb", "w1", now=10.0)
    store.put_checkpoint("ep-audit-rb", make_test_checkpoint(1), owner_id="w1", lease_epoch=l1.lease_epoch, now=10.5)
    store.put_checkpoint("ep-audit-rb", make_test_checkpoint(2), owner_id="w1", lease_epoch=l1.lease_epoch, now=11.0)
    l2 = coord.acquire("ep-audit-rb", "w2", now=16.0)
    store.rollback_to("ep-audit-rb", step_count=1, lease_epoch=l1.lease_epoch, owner_id="w2", active_epoch=l2.lease_epoch, now=16.5)
    actions = [e.action for e in coord.events("ep-audit-rb")]
    assert "rollback" in actions
def test_prune_manifests_records_lease_audit_event(tmp_path) -> None:
    from rl_runtime.store import ContentAddressedCheckpointStore, make_test_checkpoint

    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    store = ContentAddressedCheckpointStore(tmp_path, coordinator=coord)
    lease = coord.acquire("ep-audit-prune", "w1", now=10.0)
    store.put_checkpoint("ep-audit-prune", make_test_checkpoint(1), owner_id="w1", lease_epoch=lease.lease_epoch, now=10.1)
    store.put_checkpoint("ep-audit-prune", make_test_checkpoint(2), owner_id="w1", lease_epoch=lease.lease_epoch, now=10.2)
    store.put_checkpoint("ep-audit-prune", make_test_checkpoint(3), owner_id="w1", lease_epoch=lease.lease_epoch, now=10.3)
    removed = store.prune_manifests("ep-audit-prune", keep_last=1)
    assert len(removed) == 2
    actions = [e.action for e in coord.events("ep-audit-prune")]
    assert "prune_manifests" in actions
def test_prune_blobs_records_lease_audit_event(tmp_path) -> None:
    from dataclasses import replace
    from rl_runtime.store import ContentAddressedCheckpointStore, make_test_checkpoint

    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    store = ContentAddressedCheckpointStore(tmp_path, coordinator=coord)
    lease = coord.acquire("ep-audit-gc", "w1", now=10.0)
    c1 = make_test_checkpoint(1)
    c2 = replace(make_test_checkpoint(2), episode_reward=9.75, env_state={"pos": [3, 3], "steps": 2})
    store.put_checkpoint("ep-audit-gc", c1, owner_id="w1", lease_epoch=lease.lease_epoch, now=10.1)
    store.put_checkpoint("ep-audit-gc", c2, owner_id="w1", lease_epoch=lease.lease_epoch, now=10.2)
    store.rollback_to("ep-audit-gc", step_count=1, lease_epoch=lease.lease_epoch, owner_id="w1", active_epoch=lease.lease_epoch, now=10.3)
    store.prune_manifests("ep-audit-gc", keep_last=0)
    pruned = store.prune_unreferenced_blobs()
    assert len(pruned) >= 1
    actions = [e.action for e in coord.events("ep-audit-gc")]
    assert "prune_blobs" in actions
