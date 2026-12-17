# Recoverable RL Runtime - API Design Note and Quickstart

## Environment Lifecycle and Checkpoint Contract
- Checkpoints are constructed via `build_checkpoint(env_id, seed, step_count, episode_reward, done, env_state, rng_state)` to capture deterministic episode state, reward totals, terminal status, and RNG state.
- `ContentAddressedCheckpointStore` persists content-addressed blobs and episode manifests keyed by `episode_id`, `step_count`, and `lease_epoch`.

## Store Operations and Recovery
- Write checkpoints with `put_checkpoint(episode_id, ckpt, owner_id=..., lease_epoch=..., now=...)`.
- Inspect or restore state with `load_latest(episode_id)`, `load_manifest(episode_id, step_count=..., lease_epoch=...)`, and `rollback_to(episode_id, step_count=..., lease_epoch=..., owner_id=..., now=...)`.
- Reclaim storage with `prune_manifests(episode_id, keep_last=...)` and `prune_unreferenced_blobs()`.

## Reproducible Local Verification
Run `.\.venv\Scripts\pytest.exe -q` from `C:\Users\hiw\Desktop\recoverable-rl-runtime`.
