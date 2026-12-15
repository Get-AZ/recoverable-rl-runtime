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