# Interview & Architecture Q&A

Thirty technical interview and system-design questions grounded in `recoverable-rl-runtime`.

## Checkpointing & Content-Addressed Storage

1. **Why use content-addressed storage for RL checkpoints?**  
   Deduplicates identical RNG/env blobs across episodes and lets manifests reference immutable digests so partial writes cannot corrupt prior snapshots.

2. **How does `build_checkpoint` preserve determinism?**  
   Captures `env_id`, `seed`, `step_count`, `episode_reward`, `done`, environment state, and RNG state in a canonical payload before hashing.

3. **Why separate manifests from blobs?**  
   Allows atomic pointer updates, retention pruning (`keep_last`), and rollback without rewriting payload bytes.

4. **What is the risk of non-atomic manifest writes?**  
   A crash mid-write can leave a truncated pointer; write to a temp file and replace or commit only after blob durability.

5. **How do you test round-trip integrity?**  
   Serialize, persist, reload, and assert exact schema, step counts, rewards, and RNG/env parity against in-memory rollouts.

## Lease Epochs, Fencing & Takeover

6. **What problem does lease-epoch fencing solve?**  
   Prevents a stalled or partitioned worker (`worker-1`) from overwriting newer state after a replacement worker (`worker-2`) takes over.

7. **How should heartbeat ordering interact with epochs?**  
   Reject heartbeats with stale epochs or regressed timestamps so delayed network packets cannot extend an expired lease.

8. **What happens during a simulated crash and takeover?**  
   Increment the lease epoch, validate ownership on writes, and audit the transition in failure diagnostics.

9. **Can a rollback happen across epochs?**  
   Yes, if explicitly authorized with epoch/owner checks and recorded as a new manifest pointer rather than mutating history.

10. **How do you surface split-brain bugs in tests?**  
   Interleave out-of-order writes and heartbeats from competing `owner_id` values and assert deterministic rejection.

## Rollback, Pruning & Garbage Collection

11. **Why run manifest pruning before blob GC?**  
   Deleting unreferenced blobs first creates a race where concurrent readers or manifests can point to missing digests.

12. **What does `rollback_to` need to verify?**  
   Target `step_count` exists for the episode, lease epoch is valid, and the restored pointer matches expected `done`/reward metadata.

13. **How do you protect active checkpoints during GC?**  
   Compute the reachability set across all retained manifests (including rollback targets) before unlinking any blob.

14. **What is the cost trade-off of aggressive `keep_last`?**  
   Lower storage footprint at the expense of shorter rewind windows for debugging reward spikes or regressions.

15. **How do you verify GC correctness end-to-end?**  
   Write steps, roll back to an earlier step, prune manifests, run `prune_unreferenced_blobs`, and assert `load_latest` still succeeds.

## Trajectory Resumption, Rollouts & Environments

16. **Why test both `grid_v1` and `line_world_v1`?**  
   Verifies that checkpoint/resume contracts are environment-agnostic rather than coupled to one observation or transition shape.

17. **What defines parity between full and resumed rollouts?**  
   Matching `total_reward`, `terminated`, `truncated`, and final state within floating-point tolerances.

18. **How should rollout collectors hook into training?**  
   Emit completed trajectories and checkpoint handles cleanly so resumed trainers never double-count transitions.

19. **What causes silent drift after resume?**  
   Unrestored RNG state, mismatched seed metadata, or unversioned environment state schemas.

20. **How do you handle schema changes during migration?**  
   Document versioned fields in `docs/migration-and-handoff.md` and guard deserialization with compatibility tests.

## Observability, Benchmarks & Release Hygiene

21. **What belongs in multi-worker failure diagnostics?**  
   Episode ID, `owner_id`, `lease_epoch`, last observed `step_count`, and rejection reason for post-mortem triage.

22. **What should a store benchmark measure?**  
   Write throughput, manifest lookup latency, rollback cost, and GC sweep time across varying blob sizes.

23. **Why use annotated tags and savepoints?**  
   Preserves immutable release metadata (`v0.2.2`) and exact recovery points (`savepoint-*`) for auditability.

24. **Why fast-forward merge and prune feature branches?**  
   Keeps `master` linear, easy to bisect, and free of stale remote refs.

25. **How do you keep CI trustworthy across refactors?**  
   Require a clean working tree, zero stray edits like `tests/test_runner.py`, and full `pytest` runs before tagging.
## Production Hardening & Scaling

26. **How do you prevent concurrent GC from racing with active writers?**  
    Acquire a store-level or episode-scoped lock or run mark-and-sweep against a consistent snapshot of active manifest digests.

27. **What makes a rollback audit trail trustworthy?**  
    Recording the prior pointer, target `step_count`, authorized `owner_id`, `lease_epoch`, and timestamp in an append-only history.

28. **How do you diagnose a test-only flakiness vs. a runtime bug?**  
    Reproduce with fixed seeds and isolated `tmp_path` stores; inspect whether failure occurs in `store.py` invariants or fixture setup.

29. **When should you cut a minor release (`v0.3.0`) vs. patch (`v0.2.x`)?**  
    Use minor bumps for additive APIs, new environments, or breaking schema changes; keep patches for tests, docs, and bug fixes.

30. **What is the fastest way to onboard a reviewer to this repo?**  
    Start at `assets/cover-banner.svg` and `README.md`, read `docs/api-design-and-quickstart.md`, then run `pytest -q` and inspect `tests/test_end_to_end_recovery_smoke.py`.
