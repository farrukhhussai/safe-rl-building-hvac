"""Safety shield.

The shield sits between any controller (here the RL agent) and the plant. It
never lets a hard equipment limit be broken, and it uses the physics model for
a one-step look-ahead on comfort:

1. Hard limits (always enforced): compressor minimum run/off time, one stage
   change per step, battery SOC limits.
2. Soft limit (model-based): if the requested stage would push the zone out
   of the comfort band in the next step, pick the feasible stage closest to
   the request that keeps it inside (or, if none can, the one with the
   smallest predicted deviation).

The shield changes the action as little as possible, so the learning agent
still explores and still owns the decision whenever it is safe.
"""
from __future__ import annotations

import numpy as np

from .building import comfort_band
from .env import BuildingEnv, PlantState


def feasible_stages(env: BuildingEnv, s: PlantState) -> list[int]:
    ch = env.cfg.chiller
    return [
        st for st in range(ch.n_stages + 1)
        if not env.timer_violation(s, st) and not env.staging_violation(s, st)
    ]


def predicted_Ta(env: BuildingEnv, s: PlantState, stage: int) -> float:
    d, k = env.day, s.k
    Qcool = stage * env.cfg.chiller.stage_kw * 1e3
    x = env.zone.step(np.array([s.Ta, s.Tm]), d.To[k], d.Qsol[k], d.Qint[k], Qcool)
    return float(x[0])


def shield(env: BuildingEnv, s: PlantState, stage: int, cmd: int, margin: float = 0.2):
    """Return a safe (stage, cmd) and whether the shield intervened."""
    feas = feasible_stages(env, s)
    k_next = min(s.k + 1, env.day.occupied.size - 1)
    lo, hi = comfort_band(bool(env.day.occupied[k_next]))
    lo, hi = lo + margin, hi - margin

    def deviation(st: int) -> float:
        Ta = predicted_Ta(env, s, st)
        return max(lo - Ta, 0.0) + max(Ta - hi, 0.0)

    if stage in feas and deviation(stage) == 0.0:
        safe_stage = stage
    else:
        ok = [st for st in feas if deviation(st) == 0.0]
        pool = ok if ok else feas
        if ok:
            safe_stage = min(pool, key=lambda st: (abs(st - stage), st))
        else:
            safe_stage = min(pool, key=lambda st: (deviation(st), abs(st - stage)))

    safe_cmd = 0 if env.soc_violation(s, cmd) else cmd
    return safe_stage, safe_cmd, (safe_stage != stage or safe_cmd != cmd)
