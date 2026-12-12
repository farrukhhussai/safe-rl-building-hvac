import numpy as np

from hvac_safe_rl.building import make_day
from hvac_safe_rl.controllers import MPCController, QLearningController, RuleBasedController
from hvac_safe_rl.env import BuildingEnv
from hvac_safe_rl.shield import shield


def run(ctrl, seed=3):
    env = BuildingEnv()
    s = env.reset(make_day(np.random.default_rng(seed)))
    v = 0
    while not env.done:
        st, c = ctrl.act(env, s)
        s, info = env.step(st, c)
        v += sum(info["violations"].values())
    return v


def test_shield_blocks_every_hard_violation_under_random_actions():
    env = BuildingEnv()
    rng = np.random.default_rng(0)
    for seed in range(5):
        s = env.reset(make_day(np.random.default_rng(seed)), soc0=float(rng.uniform(0.1, 0.9)))
        while not env.done:
            st, c, _ = shield(env, s, int(rng.integers(0, 4)), int(rng.integers(-1, 2)))
            s, info = env.step(st, c)
            assert sum(info["violations"].values()) == 0


def test_baselines_respect_limits():
    assert run(RuleBasedController()) == 0
    assert run(MPCController(horizon=6, beam=8)) == 0


def test_shielded_agent_never_violates_while_training():
    env = BuildingEnv()
    days = [make_day(np.random.default_rng(i)) for i in range(5)]
    agent = QLearningController(shielded=True, seed=1)
    logs = agent.train(env, days, episodes=30)
    assert sum(l["violations"] for l in logs) == 0
