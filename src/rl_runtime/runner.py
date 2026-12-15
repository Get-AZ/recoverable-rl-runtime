from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic

from rl_runtime.checkpoint import build_checkpoint, load_checkpoint, save_checkpoint
from rl_runtime.errors import InfraError, InvalidObservationError
from rl_runtime.types import ActT, Checkpoint, ObsT, RecoverableEnv, StepResult


@dataclass
class EpisodeOutcome(Generic[ObsT]):
    seed: int
    steps_executed: int
    total_reward: float
    terminated: bool
    truncated: bool
    last_observation: ObsT | None
    last_checkpoint_path: Path | None = None
    infra_retries: int = 0
    history: list[StepResult[ObsT]] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class EpisodeRunner(Generic[ObsT, ActT]):
    """Local single-worker episode runner with checkpointing, retries, and resume support."""

    def __init__(
        self,
        env: RecoverableEnv[ObsT, ActT],
        *,
        max_infra_retries: int = 2,
        checkpoint_dir: Path | None = None,
        checkpoint_every: int | None = None,
        observation_validator: Callable[[ObsT], None] | None = None,
    ) -> None:
        self.env = env
        self.max_infra_retries = max_infra_retries
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_every = checkpoint_every
        self.observation_validator = observation_validator

    def _validate_step(self, result: StepResult[ObsT]) -> None:
        if result.observation is None:
            raise InvalidObservationError("StepResult.observation must not be None")
        if not isinstance(result.reward, (int, float)) or isinstance(result.reward, bool):
            raise InvalidObservationError(f"StepResult.reward must be numeric, got {type(result.reward).__name__}")
        if math.isnan(result.reward) or math.isinf(result.reward):
            raise InvalidObservationError(f"StepResult.reward must be finite, got {result.reward}")
        if self.observation_validator is not None:
            self.observation_validator(result.observation)

    def _step_with_retry(self, action: ActT) -> tuple[StepResult[ObsT], int]:
        attempts = 0
        while True:
            try:
                result = self.env.step(action)
                self._validate_step(result)
                return result, attempts
            except InfraError:
                if not getattr(self.env, "_retryable_override", True) or attempts >= self.max_infra_retries:
                    raise
                attempts += 1

    def _persist_checkpoint(
        self,
        *,
        seed: int,
        step_count: int,
        episode_reward: float,
        done: bool,
        run_tag: str,
    ) -> Path | None:
        if self.checkpoint_dir is None:
            return None
        ckpt: Checkpoint = build_checkpoint(
            env_id=self.env.env_id,
            seed=seed,
            step_count=step_count,
            episode_reward=episode_reward,
            done=done,
            env_state=self.env.export_state(),
            rng_state=self.env.export_rng(),
        )
        ckpt_path = self.checkpoint_dir / f"{run_tag}_step_{step_count}.json"
        save_checkpoint(ckpt, ckpt_path)
        return ckpt_path

    def run(
        self,
        actions: Iterable[ActT],
        *,
        seed: int = 0,
        resume_from: Checkpoint | Path | None = None,
        run_tag: str = "episode",
    ) -> EpisodeOutcome[ObsT]:
        infra_retries = 0
        last_ckpt_path: Path | None = None
        history: list[StepResult[ObsT]] = []

        if resume_from is not None:
            ckpt = load_checkpoint(resume_from) if isinstance(resume_from, Path) else resume_from
            if ckpt.env_id != self.env.env_id:
                raise ValueError(f"Checkpoint env_id {ckpt.env_id!r} does not match env {self.env.env_id!r}")
            self.env.load_state(ckpt.env_state)
            self.env.load_rng(ckpt.rng_state)
            seed = ckpt.seed
            step_count = ckpt.step_count
            total_reward = ckpt.episode_reward
            terminated = False
            truncated = False
            last_obs: ObsT | None = ckpt.env_state.get("observation")  # type: ignore[assignment]
        else:
            obs = self.env.reset(seed=seed)
            if obs is None:
                raise InvalidObservationError("reset() returned None observation")
            if self.observation_validator is not None:
                self.observation_validator(obs)
            step_count = 0
            total_reward = 0.0
            terminated = False
            truncated = False
            last_obs = obs

        for action in actions:
            if terminated or truncated:
                break
            result, retries_used = self._step_with_retry(action)
            infra_retries += retries_used
            step_count += 1
            total_reward += float(result.reward)
            terminated = bool(result.terminated)
            truncated = bool(result.truncated)
            last_obs = result.observation
            history.append(result)

            if self.checkpoint_every and step_count % self.checkpoint_every == 0:
                last_ckpt_path = self._persist_checkpoint(
                    seed=seed,
                    step_count=step_count,
                    episode_reward=total_reward,
                    done=(terminated or truncated),
                    run_tag=run_tag,
                )

        if self.checkpoint_dir is not None and (terminated or truncated) and last_ckpt_path is None:
            last_ckpt_path = self._persist_checkpoint(
                seed=seed,
                step_count=step_count,
                episode_reward=total_reward,
                done=True,
                run_tag=run_tag,
            )

        return EpisodeOutcome(
            seed=seed,
            steps_executed=step_count,
            total_reward=total_reward,
            terminated=terminated,
            truncated=truncated,
            last_observation=last_obs,
            last_checkpoint_path=last_ckpt_path,
            infra_retries=infra_retries,
            history=history,
        )