import numpy as np

from hvac_safe_rl.building import STEPS_PER_DAY, ThermalZone, ZoneParams, make_day
from hvac_safe_rl.env import BuildingEnv


def day(seed=0):
    return make_day(np.random.default_rng(seed))


def test_zone_steady_state_matches_resistance_network():
    # With constant inputs the 2R2C model must settle at To + Qnet*Rao.
    z = ThermalZone()
    x = np.array([20.0, 20.0])
    for _ in range(3000):
        x = z.step(x, 30.0, 0.0, 5e3, 0.0)
    assert abs(x[0] - (30.0 + 5e3 * ZoneParams().Rao)) < 0.01


def test_episode_length_and_energy_accounting():
    env = BuildingEnv()
    env.reset(day())
    kwh = 0.0
    while not env.done:
        _, info = env.step(1 if env.s.k >= 2 else 0, 0)
        kwh += info["chiller_kwh"]
    assert env.s.k == STEPS_PER_DAY
    assert kwh > 0


def test_short_cycle_is_counted():
    env = BuildingEnv()
    s = env.reset(day())
    s, _ = env.step(1, 0)               # compressor on
    _, info = env.step(0, 0)            # off after 15 min < 30 min minimum
    assert info["violations"]["timer"] == 1


def test_staging_violation_is_counted():
    env = BuildingEnv()
    env.reset(day())
    _, info = env.step(3, 0)            # 0 -> 3 in one step
    assert info["violations"]["staging"] == 1


def test_battery_soc_stays_within_limits():
    env = BuildingEnv()
    env.reset(day(), soc0=0.85)
    for _ in range(10):
        s, info = env.step(0, 1)
    b = env.cfg.battery
    assert s.soc <= b.soc_max + 1e-9
    assert info["violations"]["soc"] == 1
