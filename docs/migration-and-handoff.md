# Environment Migration and Developer Handoff Guide

## Migrating an Existing Environment
- Map legacy environment step state, cumulative reward, terminal flag, and RNG state into `build_checkpoint(...)`.
- Persist checkpoints via `ContentAddressedCheckpointStore.put_checkpoint(...)` using explicit `owner_id`, `lease_epoch`, and monotonic `now` timestamps.

## Compatibility and Retention Rules
- Keep `step_count` and `lease_epoch` consistent when calling `load_manifest(...)` and `rollback_to(...)`.
- Call `prune_manifests(episode_id, keep_last=...)` followed by `prune_unreferenced_blobs()` after verifying active manifest pointers.

## Developer Handoff Checklist
- Confirm working tree is clean on `master` and `.\.venv\Scripts\pytest.exe -q` passes with zero failures.
- Tag milestone commits as `savepoint-YYYY-MM-DD-<short-sha>` and prune merged feature branches locally and on `origin`.
