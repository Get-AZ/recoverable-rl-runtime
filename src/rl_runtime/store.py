from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from rl_runtime.checkpoint import build_checkpoint, load_checkpoint, save_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.types import Checkpoint


@dataclass(frozen=True)
class CheckpointPointer:
    episode_id: str
    step_count: int
    lease_epoch: int
    blob_digest: str
    manifest_path: str


@dataclass(frozen=True)
class CheckpointManifest:
    episode_id: str
    step_count: int
    lease_epoch: int
    blob_digest: str
    manifest_path: str


class ContentAddressedCheckpointStore:
    """Content-addressed checkpoint store with step manifests and fenced latest pointers."""

    def __init__(
        self,
        root_dir: Path,
        *,
        coordinator: LeaseCoordinator | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.coordinator = coordinator
        self.blobs_dir = self.root_dir / "blobs"
        self.manifests_dir = self.root_dir / "manifests"
        self.pointers_dir = self.root_dir / "pointers"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.pointers_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_digest(checkpoint: Checkpoint) -> str:
        payload = {
            "schema_version": checkpoint.schema_version,
            "env_id": checkpoint.env_id,
            "seed": checkpoint.seed,
            "step_count": checkpoint.step_count,
            "episode_reward": checkpoint.episode_reward,
            "done": checkpoint.done,
            "env_state": checkpoint.env_state,
            "rng_state": checkpoint.rng_state,
            "checksum": checkpoint.checksum,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _atomic_write_json(self, target_path: Path, data: dict[str, object]) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(f"{target_path.suffix}.tmp")
        tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(target_path)

    def _write_pointer(self, pointer: CheckpointPointer) -> None:
        pointer_path = self.pointers_dir / f"{pointer.episode_id}.json"
        self._atomic_write_json(
            pointer_path,
            {
                "episode_id": pointer.episode_id,
                "step_count": pointer.step_count,
                "lease_epoch": pointer.lease_epoch,
                "blob_digest": pointer.blob_digest,
                "manifest_path": pointer.manifest_path,
            },
        )

    def put_checkpoint(
        self,
        episode_id: str,
        checkpoint: Checkpoint,
        *,
        owner_id: str | None = None,
        lease_epoch: int | None = None,
        now: float | None = None,
    ) -> CheckpointPointer:
        if self.coordinator is not None:
            if owner_id is None or lease_epoch is None:
                raise CheckpointError("owner_id and lease_epoch are required when a LeaseCoordinator is configured")
            ts = 0.0 if now is None else now
            self.coordinator._validate_holder(episode_id, owner_id, lease_epoch, now=ts)

        digest = self.compute_digest(checkpoint)
        blob_path = self.blobs_dir / f"{digest}.json"
        if not blob_path.exists():
            save_checkpoint(checkpoint, blob_path)

        epoch_val = 0 if lease_epoch is None else lease_epoch
        manifest_path = (
            self.manifests_dir
            / episode_id
            / f"step_{checkpoint.step_count:06d}_epoch_{epoch_val:06d}.json"
        )
        manifest_data: dict[str, object] = {
            "episode_id": episode_id,
            "step_count": checkpoint.step_count,
            "episode_reward": checkpoint.episode_reward,
            "done": checkpoint.done,
            "lease_epoch": epoch_val,
            "blob_digest": digest,
            "blob_path": str(blob_path),
        }
        self._atomic_write_json(manifest_path, manifest_data)

        pointer = CheckpointPointer(
            episode_id=episode_id,
            step_count=checkpoint.step_count,
            lease_epoch=epoch_val,
            blob_digest=digest,
            manifest_path=str(manifest_path),
        )
        self._write_pointer(pointer)
        return pointer

    def list_manifests(self, episode_id: str) -> list[CheckpointManifest]:
        ep_dir = self.manifests_dir / episode_id
        if not ep_dir.exists():
            return []
        entries: list[CheckpointManifest] = []
        for path in ep_dir.glob("*.json"):
            raw = json.loads(path.read_text(encoding="utf-8"))
            digest = raw.get("blob_digest")
            if not isinstance(digest, str) or not digest:
                raise CheckpointError(f"Invalid blob_digest in manifest {path}")
            entries.append(
                CheckpointManifest(
                    episode_id=episode_id,
                    step_count=int(raw["step_count"]),
                    lease_epoch=int(raw["lease_epoch"]),
                    blob_digest=digest,
                    manifest_path=str(path),
                )
            )
        entries.sort(key=lambda m: (m.step_count, m.lease_epoch, m.manifest_path))
        return entries

    def _resolve_manifest(
        self,
        episode_id: str,
        *,
        step_count: int,
        lease_epoch: int | None = None,
    ) -> CheckpointManifest:
        matches = [m for m in self.list_manifests(episode_id) if m.step_count == step_count]
        if lease_epoch is not None:
            matches = [m for m in matches if m.lease_epoch == lease_epoch]
        if not matches:
            raise CheckpointError(f"No manifest found for episode {episode_id!r} at step={step_count}, epoch={lease_epoch}")
        return matches[-1]

    def _load_verified_blob(self, blob_path: Path, expected_digest: str) -> Checkpoint:
        if not blob_path.exists():
            raise CheckpointError(f"Checkpoint blob missing for digest {expected_digest!r}")
        ckpt = load_checkpoint(blob_path)
        actual_digest = self.compute_digest(ckpt)
        if actual_digest != expected_digest:
            raise CheckpointError(
                f"Checkpoint blob digest mismatch for {expected_digest!r}: got {actual_digest!r}"
            )
        return ckpt

    def load_manifest(
        self,
        episode_id: str,
        *,
        step_count: int,
        lease_epoch: int | None = None,
    ) -> Checkpoint:
        manifest = self._resolve_manifest(episode_id, step_count=step_count, lease_epoch=lease_epoch)
        blob_path = self.blobs_dir / f"{manifest.blob_digest}.json"
        return self._load_verified_blob(blob_path, manifest.blob_digest)

    def rollback_to(
        self,
        episode_id: str,
        *,
        step_count: int,
        lease_epoch: int | None = None,
        owner_id: str | None = None,
        active_epoch: int | None = None,
        now: float | None = None,
    ) -> CheckpointPointer:
        if self.coordinator is not None:
            if owner_id is None or active_epoch is None:
                raise CheckpointError("owner_id and active_epoch are required when a LeaseCoordinator is configured")
            ts = 0.0 if now is None else now
            self.coordinator._validate_holder(episode_id, owner_id, active_epoch, now=ts)

        manifest = self._resolve_manifest(episode_id, step_count=step_count, lease_epoch=lease_epoch)
        blob_path = self.blobs_dir / f"{manifest.blob_digest}.json"
        # Validate blob presence, checksum, schema, and digest before advancing pointer.
        self._load_verified_blob(blob_path, manifest.blob_digest)

        pointer = CheckpointPointer(
            episode_id=episode_id,
            step_count=manifest.step_count,
            lease_epoch=manifest.lease_epoch,
            blob_digest=manifest.blob_digest,
            manifest_path=manifest.manifest_path,
        )
        self._write_pointer(pointer)
        if self.coordinator is not None:
            self.coordinator.record_event(episode_id, "rollback", owner_id=owner_id, lease_epoch=active_epoch if active_epoch is not None else lease_epoch, now=0.0 if now is None else now, detail=f"step={step_count}")
        return pointer

    def load_latest(self, episode_id: str) -> Checkpoint:
        pointer_path = self.pointers_dir / f"{episode_id}.json"
        if not pointer_path.exists():
            raise CheckpointError(f"No checkpoint pointer found for episode {episode_id!r}")
        raw = json.loads(pointer_path.read_text(encoding="utf-8"))
        digest = raw.get("blob_digest")
        if not isinstance(digest, str) or not digest:
            raise CheckpointError(f"Invalid blob_digest in pointer for episode {episode_id!r}")
        blob_path = self.blobs_dir / f"{digest}.json"
        return self._load_verified_blob(blob_path, digest)


    def prune_manifests(self, episode_id: str, *, keep_last: int = 2) -> list[Path]:
        if keep_last < 0:
            raise ValueError("keep_last must be non-negative")
        manifests = self.list_manifests(episode_id)
        if not manifests:
            return []

        protected_paths: set[str] = set()
        pointer_path = self.pointers_dir / f"{episode_id}.json"
        if pointer_path.exists():
            try:
                ptr_raw = json.loads(pointer_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                ptr_raw = {}
            if isinstance(ptr_raw, dict):
                ptr_manifest = ptr_raw.get("manifest_path")
                if isinstance(ptr_manifest, str) and ptr_manifest:
                    protected_paths.add(ptr_manifest)

        kept_recent = manifests[-keep_last:] if keep_last > 0 else []
        for m in kept_recent:
            protected_paths.add(m.manifest_path)

        removed: list[Path] = []
        for m in manifests:
            if m.manifest_path not in protected_paths:
                m_path = Path(m.manifest_path)
                if m_path.exists():
                    m_path.unlink()
                    removed.append(m_path)
        removed.sort()
        if self.coordinator is not None and removed:
            self.coordinator.record_event(episode_id, "prune_manifests", owner_id=None, lease_epoch=0, now=0.0, detail=f"removed={len(removed)}")
        return removed


    def _known_episodes(self) -> list[str]:
        eps: set[str] = set()
        if self.pointers_dir.exists():
            for p in self.pointers_dir.glob("*.json"):
                eps.add(p.stem)
        if not eps:
            eps.add("global")
        return sorted(eps)

    def _collect_digest_from_json(self, path: Path, out: set[str]) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        if isinstance(raw, dict):
            digest = raw.get("blob_digest")
            if isinstance(digest, str) and digest:
                out.add(digest)

    def prune_unreferenced_blobs(self) -> list[Path]:
        referenced: set[str] = set()
        for path in self.manifests_dir.glob("*/*.json"):
            self._collect_digest_from_json(path, referenced)
        for path in self.pointers_dir.glob("*.json"):
            self._collect_digest_from_json(path, referenced)

        removed: list[Path] = []
        for blob_path in sorted(self.blobs_dir.glob("*.json")):
            if blob_path.stem not in referenced:
                blob_path.unlink()
                removed.append(blob_path)
        if self.coordinator is not None and removed:
            for ep_id in self._known_episodes():
                self.coordinator.record_event(ep_id, "prune_blobs", owner_id=None, lease_epoch=0, now=0.0, detail=f"removed={len(removed)}")
        return removed


def make_test_checkpoint(step_count: int, reward: float = 0.25) -> Checkpoint:
    return build_checkpoint(
        env_id="grid_nav_v1",
        seed=17,
        step_count=step_count,
        episode_reward=reward,
        done=False,
        env_state={"pos": [step_count, 0], "steps": step_count},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )
