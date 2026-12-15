from __future__ import annotations

import random
from typing import Any

from rl_runtime.types import ReplayMode, StepResult


class InventoryCoordEnv:
    """Two-agent synthetic inventory coordination environment.

    Active roles hand off between 'picker' and 'allocator':
    - 'picker' reserves stock toward `target_reserved` (actions: 'RESERVE_1', 'RESERVE_2', 'HANDOFF').
    - 'allocator' dispatches reserved stock to fulfill `demand` (actions: 'DISPATCH_1', 'DISPATCH_2', 'HANDOFF').
    Reaching `fulfilled >= demand` within `max_steps` is a win (`terminated=True`, positive reward).
    Depleting stock below remaining demand or running out of steps is a valid task loss (`terminated`/`truncated`).
    """

    env_id = "inventory_coord_v1"

    def __init__(self, initial_stock: int = 8, demand: int = 5, max_steps: int = 12) -> None:
        self.initial_stock = initial_stock
        self.demand = demand
        self.max_steps = max_steps
        self._rng = random.Random(0)
        self._stock = initial_stock
        self._reserved = 0
        self._fulfilled = 0
        self._active_role = "picker"
        self._steps = 0

    def reset(self, *, seed: int) -> dict[str, Any]:
        self._rng = random.Random(seed)
        self._stock = self.initial_stock
        self._reserved = 0
        self._fulfilled = 0
        self._active_role = "picker"
        self._steps = 0
        return self._obs()

    def step(self, action: str) -> StepResult[dict[str, Any]]:
        self._steps += 1
        reward = -0.05
        terminated = False
        outcome = "in_progress"

        if action == "HANDOFF":
            self._active_role = "allocator" if self._active_role == "picker" else "picker"
            reward = -0.02
        elif self._active_role == "picker" and action in {"RESERVE_1", "RESERVE_2"}:
            qty = 1 if action == "RESERVE_1" else 2
            take = min(qty, self._stock)
            self._stock -= take
            self._reserved += take
        elif self._active_role == "allocator" and action in {"DISPATCH_1", "DISPATCH_2"}:
            qty = 1 if action == "DISPATCH_1" else 2
            ship = min(qty, self._reserved)
            self._reserved -= ship
            self._fulfilled += ship
            reward += 0.2 * ship
        else:
            reward = -0.2
            outcome = "invalid_role_action"

        if self._fulfilled >= self.demand:
            terminated = True
            reward += 1.0
            outcome = "fulfilled"
        elif (self._stock + self._reserved) < (self.demand - self._fulfilled):
            # Valid losing state: remaining stock can no longer satisfy remaining demand.
            terminated = True
            reward -= 1.0
            outcome = "stock_exhausted_loss"

        truncated = (not terminated) and (self._steps >= self.max_steps)
        if truncated and outcome == "in_progress":
            outcome = "max_steps_reached"

        return StepResult(
            observation=self._obs(),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={"active_role": self._active_role, "outcome": outcome, "step": self._steps},
            replay_mode=ReplayMode.DETERMINISTIC,
        )

    def _obs(self) -> dict[str, Any]:
        return {
            "stock": self._stock,
            "reserved": self._reserved,
            "fulfilled": self._fulfilled,
            "demand": self.demand,
            "active_role": self._active_role,
            "steps": self._steps,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "initial_stock": self.initial_stock,
            "demand": self.demand,
            "max_steps": self.max_steps,
            "stock": self._stock,
            "reserved": self._reserved,
            "fulfilled": self._fulfilled,
            "active_role": self._active_role,
            "steps": self._steps,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.initial_stock = int(state["initial_stock"])
        self.demand = int(state["demand"])
        self.max_steps = int(state["max_steps"])
        self._stock = int(state["stock"])
        self._reserved = int(state["reserved"])
        self._fulfilled = int(state["fulfilled"])
        self._active_role = str(state["active_role"])
        self._steps = int(state["steps"])

    def export_rng(self) -> dict[str, Any]:
        state = self._rng.getstate()
        return {"version": state[0], "state": list(state[1]), "gauss_next": state[2]}

    def load_rng(self, rng_state: dict[str, Any]) -> None:
        restored = (int(rng_state["version"]), tuple(int(x) for x in rng_state["state"]), rng_state["gauss_next"])
        self._rng.setstate(restored)