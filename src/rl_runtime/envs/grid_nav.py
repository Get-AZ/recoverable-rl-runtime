from __future__ import annotations

import random
from typing import Any

from rl_runtime.types import ReplayMode, StepResult


class GridNavEnv:
    """Deterministic grid navigation environment with seeded slip/wind noise."""

    env_id = "grid_nav_v1"
    ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

    def __init__(self, width: int = 5, height: int = 5, max_steps: int = 20, slip_prob: float = 0.0) -> None:
        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.slip_prob = slip_prob
        self._rng = random.Random(0)
        self._pos = (0, 0)
        self._goal = (width - 1, height - 1)
        self._steps = 0

    def reset(self, *, seed: int) -> dict[str, Any]:
        self._rng = random.Random(seed)
        self._pos = (0, 0)
        self._steps = 0
        return self._obs()

    def step(self, action: str) -> StepResult[dict[str, Any]]:
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")
        self._steps += 1
        actual_action = action
        if self.slip_prob > 0.0 and self._rng.random() < self.slip_prob:
            actual_action = self._rng.choice(self.ACTIONS)

        x, y = self._pos
        if actual_action == "UP":
            y = max(0, y - 1)
        elif actual_action == "DOWN":
            y = min(self.height - 1, y + 1)
        elif actual_action == "LEFT":
            x = max(0, x - 1)
        elif actual_action == "RIGHT":
            x = min(self.width - 1, x + 1)

        self._pos = (x, y)
        reached_goal = self._pos == self._goal
        truncated = (not reached_goal) and (self._steps >= self.max_steps)
        reward = 1.0 if reached_goal else (-0.05 if not truncated else -0.25)

        return StepResult(
            observation=self._obs(),
            reward=reward,
            terminated=reached_goal,
            truncated=truncated,
            info={"requested_action": action, "actual_action": actual_action, "step": self._steps},
            replay_mode=ReplayMode.DETERMINISTIC,
        )

    def _obs(self) -> dict[str, Any]:
        return {
            "pos": list(self._pos),
            "goal": list(self._goal),
            "steps": self._steps,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "max_steps": self.max_steps,
            "slip_prob": self.slip_prob,
            "pos": list(self._pos),
            "goal": list(self._goal),
            "steps": self._steps,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.width = int(state["width"])
        self.height = int(state["height"])
        self.max_steps = int(state["max_steps"])
        self.slip_prob = float(state["slip_prob"])
        self._pos = (int(state["pos"][0]), int(state["pos"][1]))
        self._goal = (int(state["goal"][0]), int(state["goal"][1]))
        self._steps = int(state["steps"])

    def export_rng(self) -> dict[str, Any]:
        # random.Random.getstate() returns a tuple (version, internal_state_tuple, gauss_next)
        state = self._rng.getstate()
        return {
            "version": state[0],
            "state": list(state[1]),
            "gauss_next": state[2],
        }

    def load_rng(self, rng_state: dict[str, Any]) -> None:
        restored = (
            int(rng_state["version"]),
            tuple(int(x) for x in rng_state["state"]),
            rng_state["gauss_next"],
        )
        self._rng.setstate(restored)