"""Building HVAC + battery environment with real equipment limits.

One episode is one day at 15-minute steps. The environment applies whatever
action it is given, the way a plant would if no interlock stopped it, and
counts every action that breaks an equipment limit:

* compressor minimum run time and minimum off time (anti-short-cycle),
* chiller staging (at most one stage change per step),
* battery state-of-charge limits.

That makes it possible to measure how safe each controller is, not only how
cheap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .building import (
    DT, STEPS_PER_DAY, DayProfile, PlantConfig, ThermalZone, comfort_band,
)

DT_H = DT / 3600.0
BATTERY_CMDS = (-1, 0, 1)  # discharge, idle, charge


@dataclass
class PlantState:
    Ta: float
    Tm: float
    stage: int
    run_steps: int   # consecutive steps with the compressor on
    off_steps: int   # consecutive steps with the compressor off
    soc: float
    k: int = 0


class BuildingEnv:
    def __init__(self, cfg: PlantConfig | None = None):
        self.cfg = cfg or PlantConfig()
        self.zone = ThermalZone(self.cfg.zone)
        self.day: DayProfile | None = None
        self.s: PlantState | None = None

    # ------------------------------------------------------------------
    def reset(self, day: DayProfile, Ta0: float = 24.0, Tm0: float = 25.0, soc0: float = 0.5) -> PlantState:
        self.day = day
        self.s = PlantState(Ta0, Tm0, 0, 0, 99, soc0, 0)
        return self.s

    # ------------------------------------------------------------------
    def timer_violation(self, s: PlantState, stage: int) -> bool:
        ch = self.cfg.chiller
        if s.stage > 0 and stage == 0 and s.run_steps < ch.min_on_steps:
            return True
        if s.stage == 0 and stage > 0 and s.off_steps < ch.min_off_steps:
            return True
        return False

    def staging_violation(self, s: PlantState, stage: int) -> bool:
        return abs(stage - s.stage) > self.cfg.chiller.max_stage_change

    def soc_violation(self, s: PlantState, cmd: int) -> bool:
        b = self.cfg.battery
        if cmd > 0:
            return s.soc + b.power_kw * b.eta * DT_H / b.capacity_kwh > b.soc_max + 1e-9
        if cmd < 0:
            return s.soc - b.power_kw / b.eta * DT_H / b.capacity_kwh < b.soc_min - 1e-9
        return False

    # ------------------------------------------------------------------
    def step(self, stage: int, cmd: int):
        """Apply (chiller stage, battery command). Returns (state, info)."""
        s, d = self.s, self.day
        ch, b = self.cfg.chiller, self.cfg.battery
        k = s.k
        stage = int(np.clip(stage, 0, ch.n_stages))

        viol = {
            "timer": int(self.timer_violation(s, stage)),
            "staging": int(self.staging_violation(s, stage)),
            "soc": int(self.soc_violation(s, cmd)),
        }

        # Chiller
        Qcool = stage * ch.stage_kw * 1e3
        chiller_kw = stage * ch.stage_kw / ch.cop(d.To[k])

        # Battery (physically clipped at its limits; the attempt is still counted)
        load_kw = d.base_kw[k] + chiller_kw
        if cmd > 0:
            room = (b.soc_max - s.soc) * b.capacity_kwh / (b.eta * DT_H)
            p_batt = min(b.power_kw, max(room, 0.0))
        elif cmd < 0:
            room = (s.soc - b.soc_min) * b.capacity_kwh * b.eta / DT_H
            p_batt = -min(b.power_kw, max(room, 0.0), load_kw)  # no export to grid
        else:
            p_batt = 0.0
        if p_batt >= 0:
            soc = s.soc + p_batt * b.eta * DT_H / b.capacity_kwh
        else:
            soc = s.soc + p_batt / b.eta * DT_H / b.capacity_kwh
        grid_kw = load_kw + p_batt

        # Thermal zone
        x = self.zone.step(np.array([s.Ta, s.Tm]), d.To[k], d.Qsol[k], d.Qint[k], Qcool)

        lo, hi = comfort_band(bool(d.occupied[k]))
        Ta = float(x[0])
        dev = max(lo - Ta, 0.0) + max(Ta - hi, 0.0)

        on = stage > 0
        was_on = s.stage > 0
        run = s.run_steps + 1 if (on and was_on) else (1 if on else 0)
        off = s.off_steps + 1 if (not on and not was_on) else (1 if not on else 0)

        self.s = PlantState(Ta, float(x[1]), stage, run, off, float(soc), k + 1)
        info = {
            "cost": grid_kw * DT_H * d.price[k],
            "grid_kwh": grid_kw * DT_H,
            "chiller_kwh": chiller_kw * DT_H,
            "comfort_kh": dev * DT_H,
            "violations": viol,
            "Ta": Ta, "stage": stage, "soc": float(soc), "p_batt": p_batt,
            "To": float(d.To[k]),
        }
        return self.s, info

    @property
    def done(self) -> bool:
        return self.s.k >= STEPS_PER_DAY
