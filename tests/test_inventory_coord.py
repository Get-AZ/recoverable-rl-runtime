from rl_runtime.envs.inventory_coord import InventoryCoordEnv


def test_picker_handoff_and_allocator_fulfillment() -> None:
    env = InventoryCoordEnv(initial_stock=6, demand=4, max_steps=10)
    obs = env.reset(seed=11)
    assert obs["active_role"] == "picker"

    env.step("RESERVE_2")
    env.step("RESERVE_2")
    handoff = env.step("HANDOFF")
    assert handoff.observation["active_role"] == "allocator"

    env.step("DISPATCH_2")
    final = env.step("DISPATCH_2")
    assert final.observation["fulfilled"] == 4
    assert final.terminated is True
    assert final.info["outcome"] == "fulfilled"


def test_stock_exhaustion_is_valid_task_loss() -> None:
    env = InventoryCoordEnv(initial_stock=2, demand=5, max_steps=10)
    env.reset(seed=3)
    final = env.step("RESERVE_2")

    assert final.terminated is True
    assert final.reward < 0
    assert final.info["outcome"] == "stock_exhausted_loss"
