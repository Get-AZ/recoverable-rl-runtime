from __future__ import annotations

from pathlib import Path
import pytest

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.lease import LeaseCoordinator


def test_expired_lease_allows_epoch_takeover_and_rejects_stale_commit(tmp_path: Path) -> None:
    coord = LeaseCoordinator(default_ttl_seconds=5.0)
    lease_w1 = coord.acquire("ep-takeover", "worker-1", now=100.0)
    assert lease_w1.lease_epoch == 1

    ckpt = build_checkpoint(
        env_id="grid_nav_v1",
        seed=7,
        step_count=2,
        episode_reward=0.5,
        done=False,
        env_state={"pos": [1, 1], "steps": 2},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )

    lease_w2 = coord.acquire("ep-takeover", "worker-2", now=106.0)
    assert lease_w2.owner_id == "worker-2"
    assert lease_w2.lease_epoch == 2

    with pytest.raises(CheckpointError):
        coord.commit_checkpoint("ep-takeover", "worker-1", 1, ckpt, tmp_path / "stale.json", now=106.0)

    saved = coord.commit_checkpoint("ep-takeover", "worker-2", 2, ckpt, tmp_path / "valid.json", now=106.0)
    assert saved.exists()
    commits = coord.events("ep-takeover", action="commit")
    assert len(commits) == 1
    assert commits[0].owner_id == "worker-2"
    assert commits[0].lease_epoch == 2
