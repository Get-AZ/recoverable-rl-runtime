from rl_runtime.envs.grid_nav import GridNavEnv


def test_deterministic_seed_and_goal() -> None:
    env = GridNavEnv(width=3, height=3, max_steps=10, slip_prob=0.0)
    obs0 = env.reset(seed=7)
    assert obs0["pos"] == [0, 0]

    for act in ["RIGHT", "RIGHT", "DOWN", "DOWN"]:
        res = env.step(act)

    assert res.observation["pos"] == [2, 2]
    assert res.terminated is True
    assert res.truncated is False
    assert res.done is True


def test_truncation_on_max_steps() -> None:
    env = GridNavEnv(width=5, height=5, max_steps=2, slip_prob=0.0)
    env.reset(seed=1)
    r1 = env.step("RIGHT")
    r2 = env.step("RIGHT")

    assert r1.done is False
    assert r2.terminated is False
    assert r2.truncated is True
    assert r2.done is True
