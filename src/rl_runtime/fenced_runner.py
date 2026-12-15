from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from rl_runtime.checkpoint import build_checkpoint
from rl_runtime.errors import CheckpointError
from rl_runtime.lease import LeaseCoordinator
from rl_runtime.runner import EpisodeOutcome, EpisodeRunner
from rl_runtime.store import ContentAddressedCheckpointStore
from rl_runtime.types import ActT, ObsT, RecoverableEnv


class FencedEpisodeRunner:
    """Runs an episode under a LeaseCoordinator and persists to ContentAddressedCheckpointStore."""

    def __init__(
        self,
        env: RecoverableEnv[ObsT, ActT],
        *,
        coordinator: LeaseCoordinator,
        store: ContentAddressedCheckpointStore,
        max_infra_retries: int = 2,
        checkpoint_every: int | None = 1,
    ) -> None:
        self.env = env
        self.coordinator = coordinator
        self.store = store
        self.checkpoint_every = checkpoint_every
        self._runner = EpisodeRunner(
            env,
            max_infra_retries=max_infra_retries,
            checkpoint_dir=None,
            checkpoint_every=None,
        )

    def run_fenced(
        self,
        episode_id: str,
        owner_id: str,
        actions: Iterable[ActT],
        *,
        seed: int = 0,
        resume_latest: bool = False,
        now: float | None = None,
        ttl_seconds: float | None = None,
    ) -> EpisodeOutcome[ObsT]:
        lease = self.coordinator.acquire(
            episode_id,
            owner_id,
            now=now,
            ttl_seconds=ttl_seconds,
        )
        resume_ckpt = self.store.load_latest(episode_id) if resume_latest else None
        action_list = list(actions)
        start_step = resume_ckpt.step_count if resume_ckpt is not None else 0
        start_reward = resume_ckpt.episode_reward if resume_ckpt is not None else 0.0
        start_seed = resume_ckpt.seed if resume_ckpt is not None else seed

        if resume_ckpt is not None:
            if resume_ckpt.env_id != self.env.env_id:
                raise ValueError(f"Checkpoint env_id {resume_ckpt.env_id!r} does not match env {self.env.env_id!r}")
            self.env.load_state(resume_ckpt.env_state)
            self.env.load_rng(resume_ckpt.rng_state)
            obs = resume_ckpt.env_state.get("observation")  # type: ignore[assignment]
            step_count = start_step
            total_reward = start_reward
            terminated = False
            truncated = False
            last_obs = obs
        else:
            obs = self.env.reset(seed=start_seed)
            step_count = 0
            total_reward = 0.0
            terminated = False
            truncated = False
            last_obs = obs

        infra_retries = 0
        history = []
        for action in action_list:
            if terminated or truncated:
                break
            lease = self.coordinator.heartbeat(episode_id, owner_id, lease.lease_epoch, now=now)
            result, retries_used = self._runner._step_with_retry(action)
            infra_retries += retries_used
            step_count += 1
            total_reward += float(result.reward)
            terminated = bool(result.terminated)
            truncated = bool(result.truncated)
            last_obs = result.observation
            history.append(result)

            should_ckpt = bool(self.checkpoint_every and step_count % self.checkpoint_every == 0) or (
                terminated or truncated
            )
            if should_ckpt:
                ckpt = build_checkpoint(
                    env_id=self.env.env_id,
                    seed=start_seed,
                    step_count=step_count,
                    episode_reward=total_reward,
                    done=(terminated or truncated),
                    env_state=self.env.export_state(),
                    rng_state=self.env.export_rng(),
                )
                self.store.put_checkpoint(
                    episode_id,
                    ckpt,
                    owner_id=owner_id,
                    lease_epoch=lease.lease_epoch,
                    now=now,
                )

        return EpisodeOutcome(
            seed=start_seed,
            steps_executed=step_count,
            total_reward=total_reward,
            terminated=terminated,
            truncated=truncated,
            last_observation=last_obs,
            last_checkpoint_path=None,
            infra_retries=infra_retries,
            history=history,
        )


def assert_fenced_epoch_advances(coord: LeaseCoordinator, episode_id: str, stale_owner: str, stale_epoch: int, now: float) -> None:
    ckpt = build_checkpoint(
        env_id="grid_nav_v1",
        seed=0,
        step_count=1,
        episode_reward=0.0,
        done=False,
        env_state={"pos": [0, 0], "steps": 1},
        rng_state={"version": 3, "state": [0] * 624 + [624], "gauss_next": None},
    )
    try:
        coord.commit_checkpoint(episode_id, stale_owner, stale_epoch, ckpt, Path("unused.json"), now=now)
    except CheckpointError:
        return
    raise AssertionError("Expected stale owner/epoch commit to fail")
