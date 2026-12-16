from __future__ import annotations

from pathlib import Path

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.lease import LeaseCoordinator


def test_commit_checkpoint_records_audit_event_and_events_filters_by_action(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=10.0)
    lease = coord.acquire("ep-commit-audit", "worker-1", now=50.0)
    ckpt = build_checkpoint(
        env_id="grid_nav_v1",
        seed=3,
        step_count=4,
        episode_reward=0.75,
        done=False,
        env_state={"pos": [2, 1], "steps": 4},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )
    coord.commit_checkpoint("ep-commit-audit", "worker-1", lease.lease_epoch, ckpt, tmp_path / "c4.json", now=52.0)

    commit_events = coord.events("ep-commit-audit", action="commit")
    assert len(commit_events) == 1
    assert commit_events[0].owner_id == "worker-1"
    assert commit_events[0].lease_epoch == lease.lease_epoch
    assert commit_events[0].timestamp == 52.0
    assert "step=4" in commit_events[0].detail
