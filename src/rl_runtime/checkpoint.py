from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rl_runtime.errors import CheckpointError
from rl_runtime.types import Checkpoint

CURRENT_SCHEMA_VERSION = 1


def _canonical_payload_bytes(
    *,
    schema_version: int,
    env_id: str,
    seed: int,
    step_count: int,
    episode_reward: float,
    done: bool,
    env_state: dict[str, Any],
    rng_state: dict[str, Any],
) -> bytes:
    body = {
        "schema_version": schema_version,
        "env_id": env_id,
        "seed": seed,
        "step_count": step_count,
        "episode_reward": episode_reward,
        "done": done,
        "env_state": env_state,
        "rng_state": rng_state,
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_checksum(
    *,
    schema_version: int,
    env_id: str,
    seed: int,
    step_count: int,
    episode_reward: float,
    done: bool,
    env_state: dict[str, Any],
    rng_state: dict[str, Any],
) -> str:
    raw = _canonical_payload_bytes(
        schema_version=schema_version,
        env_id=env_id,
        seed=seed,
        step_count=step_count,
        episode_reward=episode_reward,
        done=done,
        env_state=env_state,
        rng_state=rng_state,
    )
    return hashlib.sha256(raw).hexdigest()


def build_checkpoint(
    *,
    env_id: str,
    seed: int,
    step_count: int,
    episode_reward: float,
    done: bool,
    env_state: dict[str, Any],
    rng_state: dict[str, Any],
    schema_version: int = CURRENT_SCHEMA_VERSION,
) -> Checkpoint:
    checksum = compute_checksum(
        schema_version=schema_version,
        env_id=env_id,
        seed=seed,
        step_count=step_count,
        episode_reward=episode_reward,
        done=done,
        env_state=env_state,
        rng_state=rng_state,
    )
    return Checkpoint(
        schema_version=schema_version,
        env_id=env_id,
        seed=seed,
        step_count=step_count,
        episode_reward=episode_reward,
        done=done,
        env_state=env_state,
        rng_state=rng_state,
        checksum=checksum,
    )


def save_checkpoint(checkpoint: Checkpoint, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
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
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def load_checkpoint(path: Path) -> Checkpoint:
    if not path.exists():
        raise CheckpointError(f"Checkpoint file does not exist: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        schema_version = int(data["schema_version"])
        if schema_version != CURRENT_SCHEMA_VERSION:
            raise CheckpointError(
                f"Incompatible checkpoint schema version {schema_version}; expected {CURRENT_SCHEMA_VERSION}"
            )
        ckpt = Checkpoint(
            schema_version=schema_version,
            env_id=str(data["env_id"]),
            seed=int(data["seed"]),
            step_count=int(data["step_count"]),
            episode_reward=float(data["episode_reward"]),
            done=bool(data["done"]),
            env_state=dict(data["env_state"]),
            rng_state=dict(data["rng_state"]),
            checksum=str(data["checksum"]),
        )
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"Corrupt or malformed checkpoint at {path}: {exc}") from exc

    expected = compute_checksum(
        schema_version=ckpt.schema_version,
        env_id=ckpt.env_id,
        seed=ckpt.seed,
        step_count=ckpt.step_count,
        episode_reward=ckpt.episode_reward,
        done=ckpt.done,
        env_state=ckpt.env_state,
        rng_state=ckpt.rng_state,
    )
    if ckpt.checksum != expected:
        raise CheckpointError(f"Checkpoint checksum mismatch at {path}: possible corruption or tampering")
    return ckpt