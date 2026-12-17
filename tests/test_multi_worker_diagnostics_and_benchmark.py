from dataclasses import dataclass
from pathlib import Path
import time
import pytest

from rl_runtime.checkpoint import Checkpoint, build_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.store import ContentAddressedCheckpointStore


@dataclass
class FailureTrace:
    episode_id: str
    operation: str
    error_type: str
    detail: str


class DiagnosticStoreRunner:
    def __init__(self, store: ContentAddressedCheckpointStore) -> None:
        self.store = store
        self.traces: list[FailureTrace] = []

    def safe_load_manifest(
        self,
        episode_id: str,
        *,
        step_count: int,
        lease_epoch: int | None = None,
    ) -> Checkpoint | None:
        try:
            return self.store.load_manifest(episode_id, step_count=step_count, lease_epoch=lease_epoch)
        except CheckpointError as exc:
            self.traces.append(
                FailureTrace(
                    episode_id=episode_id,
                    operation="load_manifest",
                    error_type=type(exc).__name__,
                    detail=str(exc),
                )
            )
            return None


def _make_ckpt(step: int, reward: float, *, done: bool = False) -> Checkpoint:
    rng_state = {"version": 3, "state": [0] * 624 + [624], "gauss_next": None}
    return build_checkpoint(
        env_id="grid_v1",
        seed=42,
        step_count=step,
        episode_reward=reward,
        done=done,
        env_state={"observation": step, "pos": step, "steps": step},
        rng_state=rng_state,
    )


def test_multi_worker_epochs_and_rollback_isolation(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")

    store.put_checkpoint("ep-mw", _make_ckpt(1, 1.0), owner_id="worker-a", lease_epoch=1, now=1.0)
    store.put_checkpoint("ep-mw", _make_ckpt(2, 2.0), owner_id="worker-a", lease_epoch=1, now=2.0)

    # Takeover worker writes step 3 under epoch 2, then rolls back to step 2 in epoch 1
    store.put_checkpoint("ep-mw", _make_ckpt(3, 9.9, done=True), owner_id="worker-b", lease_epoch=2, now=3.0)
    ptr = store.rollback_to("ep-mw", step_count=2, lease_epoch=1, owner_id="worker-b", now=4.0)

    assert ptr.step_count == 2
    latest = store.load_latest("ep-mw")
    assert latest.step_count == 2
    assert latest.episode_reward == pytest.approx(2.0)

    step3_epoch2 = store.load_manifest("ep-mw", step_count=3, lease_epoch=2)
    assert step3_epoch2.episode_reward == pytest.approx(9.9)


def test_failure_classification_records_missing_manifest_trace(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")
    store.put_checkpoint("ep-diag", _make_ckpt(1, 1.5), owner_id="worker-a", lease_epoch=1, now=1.0)

    runner = DiagnosticStoreRunner(store)
    assert runner.safe_load_manifest("ep-diag", step_count=1, lease_epoch=1) is not None
    missing = runner.safe_load_manifest("ep-diag", step_count=1, lease_epoch=99)

    assert missing is None
    assert len(runner.traces) == 1
    assert runner.traces[0].episode_id == "ep-diag"
    assert runner.traces[0].operation == "load_manifest"
    assert runner.traces[0].error_type == "CheckpointError"


def test_store_checkpoint_cycle_benchmark_timing(tmp_path: Path) -> None:
    store = ContentAddressedCheckpointStore(tmp_path / "store")

    start = time.perf_counter()
    for step in range(1, 11):
        store.put_checkpoint(
            "ep-bench",
            _make_ckpt(step, float(step), done=(step == 10)),
            owner_id="worker-a",
            lease_epoch=1,
            now=float(step),
        )
    store.rollback_to("ep-bench", step_count=5, lease_epoch=1, owner_id="worker-a", now=20.0)
    store.prune_manifests("ep-bench", keep_last=2)
    store.prune_unreferenced_blobs()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert store.load_latest("ep-bench").step_count == 5
    assert elapsed_ms < 5000.0
