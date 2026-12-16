from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

from rl_runtime.checkpoint import save_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.types import Checkpoint


@dataclass
class EpisodeLease:
    episode_id: str
    owner_id: str
    lease_epoch: int
    acquired_at: float
    heartbeat_at: float
    lease_ttl_seconds: float

    def is_expired(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        return (ts - self.heartbeat_at) > self.lease_ttl_seconds




@dataclass(frozen=True)
class LeaseAuditEvent:
    timestamp: float
    episode_id: str
    action: str
    owner_id: str | None
    lease_epoch: int
    detail: str = ""

class LeaseCoordinator:
    """In-memory single-process lease manager with fencing epochs and heartbeat checks."""

    def __init__(self, *, default_ttl_seconds: float = 5.0) -> None:
        if default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be positive")
        self.default_ttl_seconds = float(default_ttl_seconds)
        self._leases: dict[str, EpisodeLease] = {}

        self._events: list[LeaseAuditEvent] = []
    def acquire(
        self,
        episode_id: str,
        owner_id: str,
        *,
        now: float | None = None,
        ttl_seconds: float | None = None,
    ) -> EpisodeLease:
        ts = time.monotonic() if now is None else now
        ttl = self.default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        current = self._leases.get(episode_id)
        if current is None:
            lease = EpisodeLease(
                episode_id=episode_id,
                owner_id=owner_id,
                lease_epoch=1,
                acquired_at=ts,
                heartbeat_at=ts,
                lease_ttl_seconds=ttl,
            )
            lease = lease
            self._leases[episode_id] = lease
            self.record_event(episode_id, "acquire", owner_id=lease.owner_id, lease_epoch=lease.lease_epoch, now=ts)
            return lease

        if current.owner_id == owner_id and not current.is_expired(ts):
            current.heartbeat_at = ts
            return current

        if not current.is_expired(ts):
            raise CheckpointError(
                f"Episode {episode_id!r} holds an active lease owned by {current.owner_id!r} (epoch={current.lease_epoch})"
            )

        renewed = EpisodeLease(
            episode_id=episode_id,
            owner_id=owner_id,
            lease_epoch=current.lease_epoch + 1,
            acquired_at=ts,
            heartbeat_at=ts,
            lease_ttl_seconds=ttl,
        )
        lease = renewed
        self._leases[episode_id] = lease
        self.record_event(episode_id, "acquire", owner_id=lease.owner_id, lease_epoch=lease.lease_epoch, now=ts)
        return renewed

    def heartbeat(
        self,
        episode_id: str,
        owner_id: str,
        lease_epoch: int,
        *,
        now: float | None = None,
    ) -> EpisodeLease:
        ts = time.monotonic() if now is None else now
        lease = self._validate_holder(episode_id, owner_id, lease_epoch, now=ts)
        lease.heartbeat_at = ts
        return lease

    def commit_checkpoint(
        self,
        episode_id: str,
        owner_id: str,
        lease_epoch: int,
        checkpoint: Checkpoint,
        target_path: Path,
        *,
        now: float | None = None,
    ) -> Path:
        ts = time.monotonic() if now is None else now
        self._validate_holder(episode_id, owner_id, lease_epoch, now=ts)
        save_checkpoint(checkpoint, target_path)
        self.record_event(
            episode_id,
            "commit",
            owner_id=owner_id,
            lease_epoch=lease_epoch,
            now=ts,
            detail=f"step={checkpoint.step_count}",
        )
        return target_path

    def _validate_holder(
        self,
        episode_id: str,
        owner_id: str,
        lease_epoch: int,
        *,
        now: float,
    ) -> EpisodeLease:
        lease = self._leases.get(episode_id)
        if lease is None:
            raise CheckpointError(f"No active lease found for episode {episode_id!r}")
        if lease.owner_id != owner_id or lease.lease_epoch != lease_epoch:
            raise CheckpointError(
                f"Stale lease fencing token for {episode_id!r}: "
                f"got (owner={owner_id!r}, epoch={lease_epoch}), "
                f"expected (owner={lease.owner_id!r}, epoch={lease.lease_epoch})"
            )
        if lease.is_expired(now):
            raise CheckpointError(
                f"Lease expired for episode {episode_id!r} owned by {owner_id!r} (epoch={lease_epoch})"
            )
        return lease

    def record_event(
        self,
        episode_id: str,
        action: str,
        *,
        owner_id: str | None = None,
        lease_epoch: int = 0,
        now: float = 0.0,
        detail: str = "",
    ) -> LeaseAuditEvent:
        ev = LeaseAuditEvent(
            timestamp=float(now),
            episode_id=episode_id,
            action=action,
            owner_id=owner_id,
            lease_epoch=int(lease_epoch),
            detail=detail,
        )
        self._events.append(ev)
        return ev

    def events(
        self,
        episode_id: str | None = None,
        *,
        action: str | None = None,
    ) -> list[LeaseAuditEvent]:
        out = list(self._events)
        if episode_id is not None:
            out = [e for e in out if e.episode_id == episode_id]
        if action is not None:
            out = [e for e in out if e.action == action]
        return out
