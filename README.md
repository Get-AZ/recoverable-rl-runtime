![recoverable-rl-runtime cover banner](assets/cover-banner.svg)

# Recoverable RL Environment SDK & Runtime

[![CI](https://github.com/Get-AZ/recoverable-rl-runtime/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Get-AZ/recoverable-rl-runtime/actions/workflows/ci.yml)

A deterministic Python environment SDK and single-worker episode runner with schema-versioned checkpoints, checksum integrity verification, explicit failure classification, and forced-restart trajectory replay.

## Quickstart

Run from `C:\Users\hiw\Desktop\recoverable-rl-runtime` inside `.venv`:

- Install editable: `pip install -e ".[dev]"`
- Run tests: `pytest -q`

## Project Layout

- `src/rl_runtime/types.py` - `StepResult`, `Checkpoint`, `ReplayMode`, and `RecoverableEnv` protocol.
- `src/rl_runtime/errors.py` - `InfraError`, `CheckpointError`, and `InvalidObservationError`.
- `src/rl_runtime/checkpoint.py` - Atomic checkpoint writes, SHA-256 checksums, and schema checks.
- `src/rl_runtime/runner.py` - `EpisodeRunner` and `EpisodeOutcome` with retries, validation, and resume.
- `src/rl_runtime/envs/grid_nav.py` - Deterministic grid navigation with seeded slip probability.
- `src/rl_runtime/envs/inventory_coord.py` - Two-agent (`picker` / `allocator`) inventory coordination.
- `docs/api-and-replay-guarantees.md` - SDK contracts, replay provenance, and failure rules.
- `tests/` - Tests for environments, failure taxonomy, and forced-restart replay.\n

## Distributed Coordination & Content-Addressed Checkpoints

- **LeaseCoordinator (`rl_runtime.lease`):** Tracks per-episode `EpisodeLease` ownership with monotonic `lease_epoch` fencing tokens, heartbeat renewals, TTL expiry checks, and stale-holder rejection.
- **ContentAddressedCheckpointStore (`rl_runtime.store`):** Stores canonical checkpoint blobs under `blobs/<sha256>.json`, immutable step manifests under `manifests/<episode_id>/`, and fenced latest pointers under `pointers/<episode_id>.json`, supporting `list_manifests`, `load_manifest`, and `rollback_to`.
- **FencedEpisodeRunner (`rl_runtime.fenced_runner`):** Runs episodes under lease heartbeats, commits checkpoints through `ContentAddressedCheckpointStore`, and resumes from `load_latest` after lease takeover.

## Retention Pruning, Garbage Collection, Audit Log & CI

- **Manifest retention & blob GC (`ContentAddressedCheckpointStore`):** `prune_manifests(episode_id, keep_last=...)` trims older manifests while keeping active `latest` pointer targets intact; `prune_unreferenced_blobs()` deletes unreferenced blobs under `blobs/`.
- **Lease audit history (`LeaseCoordinator`):** `events(episode_id=...)` and `record_event(...)` track `LeaseAuditEvent` records across lease acquisitions, renewals, rollbacks, and custom actions.
- **Continuous integration (`.github/workflows/ci.yml`):** Runs `pytest -q` on pushes and pull requests to `master` across Python `3.11`, `3.12`, and `3.13`.
- API design and quickstart: `docs/api-design-and-quickstart.md`
- Environment migration and developer handoff: `docs/migration-and-handoff.md`

- [Interview & Architecture Q&A](docs/interview-and-architecture-qa.md)
