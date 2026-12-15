# API, Replay Provenance, and Failure Classification Guarantees

## 1. SDK Contract (`RecoverableEnv` & `EpisodeRunner`)

- `reset(*, seed: int) -> ObsT` - Initializes state and RNG deterministically from `seed`.
- `step(action: ActT) -> StepResult[ObsT]` - Advances one step and returns `StepResult`.
- `export_state()` / `load_state(state)` - Serializes and restores environment state.
- `export_rng()` / `load_rng(rng_state)` - Serializes and restores RNG state for replay.

## 2. Replay Provenance (`ReplayMode`)

- `deterministic` - Seeded state/RNG transitions; identical after checkpoint restore.
- `recorded_external` - Outcomes from recorded external traces.
- `live_nondeterministic` - Outcomes from live or unseeded external sources.

## 3. Failure Classification Rules

| Category | Type / Signal | Meaning | Runtime & Metric Treatment |
| :--- | :--- | :--- | :--- |
| **Infrastructure Failure** | `InfraError` | Worker timeout, crash, or transport failure. | Retry up to `max_infra_retries`; abort without counting a policy loss if exhausted. |
| **Task Outcome** | `terminated=True` or `truncated=True` | Goal reached, stock exhausted, or step limit hit. | Valid episode outcome (`win`, `loss`, or horizon bound). |
| **Checkpoint / Restore Error** | `CheckpointError` | Missing file, bad JSON, schema or checksum mismatch. | Fail loudly on load/resume; never restore corrupt state. |
| **Contract Violation** | `InvalidObservationError` | `None` obs, non-finite/non-numeric reward, or validator fail. | Fail immediately; indicates an SDK or environment contract bug. |\n

## Lease Fencing, Manifests, and Takeover Guarantees

1. **Monotonic `lease_epoch` Fencing:** Taking over an expired lease increments `lease_epoch`; commits or store writes carrying a stale `owner_id` or older `lease_epoch` raise `CheckpointError`.
2. **TTL & Heartbeat Enforcement:** Advancing simulated time (`now`) past `heartbeat_at + lease_ttl_seconds` expires the lease and rejects subsequent commits until renewed or re-acquired.
3. **Content-Addressed Deduplication & Fenced Rollback:** Identical serialized checkpoints share one SHA-256 blob, while `rollback_to` validates lease authority and blob integrity before atomically advancing the episode `latest` pointer.

## Retention, Garbage Collection, and Audit Guarantees

1. **Pointer-Safe Manifest Pruning:** `prune_manifests` always retains the manifest referenced by `pointers/<episode_id>.json` alongside the newest `keep_last` manifests.
2. **Reference-Preserving Blob GC:** `prune_unreferenced_blobs` scans all remaining manifests and episode pointers and removes only blobs absent from that live digest set.
3. **Audit Trail Ordering:** `LeaseCoordinator.events()` preserves append order per episode so test suites and operators can inspect epoch transitions and recovery actions.
