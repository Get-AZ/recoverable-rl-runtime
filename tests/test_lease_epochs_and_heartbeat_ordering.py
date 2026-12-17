from __future__ import annotations

from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.lease import LeaseCoordinator


def test_lease_epoch_advances_on_takeover_after_expiry() -> None:
    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    first = coord.acquire("ep-epoch", "worker-a", now=1.0, ttl_seconds=5.0)
    assert first.lease_epoch == 1
    assert first.owner_id == "worker-a"

    with pytest.raises(CheckpointError):
        coord.acquire("ep-epoch", "worker-b", now=4.0, ttl_seconds=5.0)

    second = coord.acquire("ep-epoch", "worker-b", now=7.0, ttl_seconds=5.0)
    assert second.lease_epoch > first.lease_epoch
    assert second.owner_id == "worker-b"


def test_lease_events_preserve_order_and_filter_by_action(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    lease = coord.acquire("ep-events", "worker-1", now=1.0, ttl_seconds=10.0)
    coord.heartbeat("ep-events", owner_id=lease.owner_id, lease_epoch=lease.lease_epoch, now=3.0)

    ckpt = build_checkpoint(
        env_id="grid_v1",
        seed=42,
        step_count=1,
        episode_reward=1.0,
        done=False,
        env_state={"observation": 1, "pos": 1, "steps": 1},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )
    target_path = tmp_path / "ckpt_step_1.json"
    written_path = coord.commit_checkpoint(
        "ep-events",
        lease.owner_id,
        lease.lease_epoch,
        ckpt,
        target_path,
        now=4.0,
    )
    assert written_path == target_path
    assert target_path.exists()

    coord.record_event(
        "ep-events",
        "audit_marker",
        owner_id=lease.owner_id,
        lease_epoch=lease.lease_epoch,
        now=5.0,
        detail="step-1-verified",
    )

    all_events = coord.events("ep-events")
    assert len(all_events) == 3
    assert [ev.action for ev in all_events] == ["acquire", "commit", "audit_marker"]
    assert [ev.timestamp for ev in all_events] == sorted(ev.timestamp for ev in all_events)

    markers = coord.events("ep-events", action="audit_marker")
    assert len(markers) == 1
    assert markers[0].detail == "step-1-verified"
