"""Controllers: rule-based BMS logic, model predictive control and tabular
Q-learning (plain or behind the safety shield)."""
from __future__ import annotations

import numpy as np

from .building import STEPS_PER_DAY, hour_of, is_occupied
from .env import BATTERY_CMDS, BuildingEnv, PlantState
from .shield import feasible_stages, shield

COMFORT_WEIGHT = 5.0      # $ per K*h outside the band
VIOLATION_PENALTY = 2.0   # $ per broken equipment limit (plain RL reward only)
# Time-of-day periods for the RL state: tariff changes at 7, 12, 18, 22 h and
# occupancy at 8 and 18 h, with 2-hour slices inside the occupied day.
PERIOD_EDGES = np.array([5.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0])


def tou_battery_rule(env: BuildingEnv, s: PlantState) -> int:
    """Charge off-peak, discharge on-peak, respect SOC limits."""
    h = hour_of(s.k)
    cmd = 1 if h < 7 else (-1 if 12 <= h < 18 else 0)
    return 0 if env.soc_violation(s, cmd) else cmd


# ---------------------------------------------------------------------------
class RuleBasedController:
    """Typical BMS sequence: thermostat with dead-band, one stage per step,
    built-in anti-short-cycle timers, and a time-of-use battery schedule."""
    name = "Rule-based BMS"

    def act(self, env: BuildingEnv, s: PlantState):
        occ = is_occupied(hour_of(s.k))
        sp = 24.0 if occ else 27.0
        want = s.stage
        if s.Ta > sp + 0.4:
            want = s.stage + 1
        elif s.Ta < sp - 1.0:
            want = s.stage - 1
        feas = feasible_stages(env, s)
        stage = min(feas, key=lambda st: abs(st - want))
        return stage, tou_battery_rule(env, s)


# ---------------------------------------------------------------------------
class MPCController:
    """Beam-search MPC over chiller stage sequences with a perfect forecast.

    It simulates the same physics model, enforces the equipment limits inside
    the search and minimises energy cost + comfort penalty over the horizon.
    The battery follows the time-of-use rule.
    """
    name = "MPC (perfect forecast)"

    def __init__(self, horizon: int = 12, beam: int = 24):
        self.H, self.beam = horizon, beam

    def act(self, env: BuildingEnv, s: PlantState):
        from .building import comfort_band
        d, ch = env.day, env.cfg.chiller
        # node: (cost, Ta, Tm, stage, run, off, first_stage)
        nodes = [(0.0, s.Ta, s.Tm, s.stage, s.run_steps, s.off_steps, None)]
        for j in range(self.H):
            k = s.k + j
            if k >= STEPS_PER_DAY:
                break
            cop = ch.cop(d.To[k])
            lo, hi = comfort_band(bool(d.occupied[k]))
            children = []
            for cost, Ta, Tm, st, run, off, first in nodes:
                for nst in range(max(0, st - 1), min(ch.n_stages, st + 1) + 1):
                    if st > 0 and nst == 0 and run < ch.min_on_steps:
                        continue
                    if st == 0 and nst > 0 and off < ch.min_off_steps:
                        continue
                    x = env.zone.step(np.array([Ta, Tm]), d.To[k], d.Qsol[k], d.Qint[k],
                                      nst * ch.stage_kw * 1e3)
                    dev = max(lo + 0.3 - x[0], 0.0) + max(x[0] - (hi - 0.3), 0.0)
                    c = cost + nst * ch.stage_kw / cop * 0.25 * d.price[k] + COMFORT_WEIGHT * 4 * dev * 0.25
                    on, was = nst > 0, st > 0
                    nrun = run + 1 if (on and was) else (1 if on else 0)
                    noff = off + 1 if (not on and not was) else (1 if not on else 0)
                    children.append((c, x[0], x[1], nst, nrun, noff, nst if first is None else first))
            children.sort(key=lambda n: n[0])
            nodes = children[: self.beam]
        return nodes[0][6], tou_battery_rule(env, s)


# ---------------------------------------------------------------------------
class QLearningController:
    """Tabular Q-learning over a discretised plant state.

    State: zone temperature (0.5 K bins), time-of-day period (aligned with the
    tariff and occupancy changes), chiller stage, whether the compressor
    timer allows a change, battery SOC (4 bins).
    Action: (stage down / hold / up) x (battery discharge / idle / charge).
    Relative stage moves are the natural action space for a staged chiller.
    """

    def __init__(self, shielded: bool, seed: int = 0, n_stages: int = 3):
        self.shielded = shielded
        self.name = "Shielded Q-learning (safe RL)" if shielded else "Plain Q-learning"
        self.n_stages = n_stages
        self.actions = [(dst, c) for dst in (-1, 0, 1) for c in BATTERY_CMDS]
        self.shape = (18, len(PERIOD_EDGES) + 1, n_stages + 1, 2, 4)
        self.Q = np.zeros(self.shape + (len(self.actions),))
        self.rng = np.random.default_rng(seed)
        self.eps = 0.0

    def encode(self, env: BuildingEnv, s: PlantState):
        ch = env.cfg.chiller
        tb = int(np.clip((s.Ta - 20.0) / 0.5, 0, self.shape[0] - 1))
        hb = int(np.searchsorted(PERIOD_EDGES, hour_of(s.k), side="right"))
        can = int(s.run_steps >= ch.min_on_steps if s.stage > 0 else s.off_steps >= ch.min_off_steps)
        sb = int(np.clip((s.soc - 0.1) / 0.2, 0, 3))
        return (tb, hb, s.stage, can, sb)

    def act(self, env: BuildingEnv, s: PlantState):
        idx = self.choose(self.encode(env, s))
        dst, c = self.actions[idx]
        st = int(np.clip(s.stage + dst, 0, self.n_stages))
        if self.shielded:
            st, c, _ = shield(env, s, st, c)
        return st, c

    def choose(self, key) -> int:
        if self.rng.random() < self.eps:
            return int(self.rng.integers(len(self.actions)))
        q = self.Q[key]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def train(self, env: BuildingEnv, days, episodes: int, alpha: float = 0.1, gamma: float = 0.98,
              eps_start: float = 1.0, eps_end: float = 0.03, log_every: int = 50):
        """Train on a pool of days. Returns per-episode logs."""
        logs = []
        for ep in range(episodes):
            self.eps = eps_start + (eps_end - eps_start) * min(1.0, ep / (0.8 * episodes))
            s = env.reset(days[int(self.rng.integers(len(days)))],
                          Ta0=float(self.rng.uniform(22.5, 26.5)), soc0=float(self.rng.uniform(0.2, 0.8)))
            key = self.encode(env, s)
            tot = {"cost": 0.0, "comfort_kh": 0.0, "violations": 0, "interventions": 0}
            while not env.done:
                a = self.choose(key)
                dst, c = self.actions[a]
                st = int(np.clip(s.stage + dst, 0, self.n_stages))
                learn = [a]
                if self.shielded:
                    st2, c2, hit = shield(env, s, st, c)
                    tot["interventions"] += int(hit)
                    st, c = st2, c2
                    # Update both the proposed action (the shield is part of
                    # the environment from the agent's view) and the action
                    # actually applied, as in shielded RL (Alshiekh et al., 2018).
                    applied = self.actions.index((int(np.clip(st - s.stage, -1, 1)), c))
                    if applied != a:
                        learn.append(applied)
                s, info = env.step(st, c)
                nv = sum(info["violations"].values())
                r = -(info["cost"] + COMFORT_WEIGHT * info["comfort_kh"] + VIOLATION_PENALTY * nv)
                key2 = self.encode(env, s) if not env.done else None
                target = r + (gamma * self.Q[key2].max() if key2 is not None else 0.0)
                for b in learn:
                    self.Q[key + (b,)] += alpha * (target - self.Q[key + (b,)])
                key = key2
                tot["cost"] += info["cost"]
                tot["comfort_kh"] += info["comfort_kh"]
                tot["violations"] += nv
            logs.append(tot)
        self.eps = 0.0
        return logs
