"""Physics-based models of the plant: a 2R2C thermal zone, a staged chiller,
a battery, synthetic weather and a time-of-use tariff.

All models use SI units internally (J, W, K, s). Powers reported to the user
are in kW and energies in kWh.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm

DT = 900.0            # control step [s] (15 min)
STEPS_PER_DAY = 96
STEPS_PER_HOUR = 4


# ---------------------------------------------------------------------------
# Thermal zone: 2R2C grey-box network
# ---------------------------------------------------------------------------
@dataclass
class ZoneParams:
    """Lumped parameters of a ~600 m2 open-plan office zone."""
    Ca: float = 6.0e6      # air + furniture heat capacity [J/K]
    Cm: float = 6.0e7      # building mass heat capacity [J/K]
    Rao: float = 1 / 450   # air <-> outdoor (envelope + infiltration) [K/W]
    Ram: float = 1 / 2500  # air <-> mass (surface convection) [K/W]
    f_sol_air: float = 0.4  # share of solar gain landing on the air node

    def as_vector(self) -> np.ndarray:
        return np.array([self.Ca, self.Cm, self.Rao, self.Ram])


class ThermalZone:
    """Exact zero-order-hold discretisation of

        Ca dTa/dt = (To - Ta)/Rao + (Tm - Ta)/Ram + f*Qsol + Qint - Qcool
        Cm dTm/dt = (Ta - Tm)/Ram + (1 - f)*Qsol

    State x = [Ta, Tm]; input u = [To, Qsol, Qint, Qcool].
    """

    def __init__(self, p: ZoneParams | None = None, dt: float = DT):
        self.p = p or ZoneParams()
        self.dt = dt
        self.Ad, self.Bd = self.discretise(self.p, dt)

    @staticmethod
    def continuous(p: ZoneParams):
        A = np.array([
            [-(1 / p.Rao + 1 / p.Ram) / p.Ca, 1 / (p.Ram * p.Ca)],
            [1 / (p.Ram * p.Cm), -1 / (p.Ram * p.Cm)],
        ])
        B = np.array([
            [1 / (p.Rao * p.Ca), p.f_sol_air / p.Ca, 1 / p.Ca, -1 / p.Ca],
            [0.0, (1 - p.f_sol_air) / p.Cm, 0.0, 0.0],
        ])
        return A, B

    @classmethod
    def discretise(cls, p: ZoneParams, dt: float):
        A, B = cls.continuous(p)
        n, m = A.shape[0], B.shape[1]
        M = np.zeros((n + m, n + m))
        M[:n, :n] = A
        M[:n, n:] = B
        E = expm(M * dt)
        return E[:n, :n], E[:n, n:]

    def step(self, x: np.ndarray, To: float, Qsol: float, Qint: float, Qcool: float) -> np.ndarray:
        return self.Ad @ x + self.Bd @ np.array([To, Qsol, Qint, Qcool])


# ---------------------------------------------------------------------------
# Staged chiller with anti-short-cycle timers
# ---------------------------------------------------------------------------
@dataclass
class ChillerParams:
    stage_kw: float = 22.0      # thermal cooling per stage [kW]
    n_stages: int = 3           # stages 0..3
    min_on_steps: int = 2       # compressor minimum run time (30 min)
    min_off_steps: int = 2      # compressor minimum off time (30 min)
    max_stage_change: int = 1   # staging: one stage per step

    def cop(self, To: float) -> float:
        """Air-cooled chiller COP falling with outdoor temperature."""
        return float(np.clip(4.6 - 0.09 * (To - 25.0), 2.4, 5.2))


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------
@dataclass
class BatteryParams:
    capacity_kwh: float = 60.0
    power_kw: float = 20.0
    eta: float = 0.95           # one-way efficiency
    soc_min: float = 0.10
    soc_max: float = 0.90


# ---------------------------------------------------------------------------
# Weather, occupancy and tariff
# ---------------------------------------------------------------------------
@dataclass
class DayProfile:
    To: np.ndarray       # outdoor temperature [C], length STEPS_PER_DAY
    Qsol: np.ndarray     # solar gain [W]
    Qint: np.ndarray     # internal gains [W]
    base_kw: np.ndarray  # non-HVAC electrical load [kW]
    price: np.ndarray    # energy price [$/kWh]
    occupied: np.ndarray  # bool


def hour_of(k: int) -> float:
    return (k % STEPS_PER_DAY) / STEPS_PER_HOUR


def tou_price(h: float) -> float:
    if 12 <= h < 18:
        return 0.26   # on-peak
    if 7 <= h < 12 or 18 <= h < 22:
        return 0.13   # mid-peak
    return 0.08       # off-peak


def is_occupied(h: float) -> bool:
    return 8 <= h < 18


def make_day(rng: np.random.Generator) -> DayProfile:
    h = np.arange(STEPS_PER_DAY) / STEPS_PER_HOUR
    mean = rng.uniform(26.0, 32.0)
    amp = rng.uniform(3.5, 6.5)
    To = mean + amp * np.sin(2 * np.pi * (h - 9.0) / 24.0) + rng.normal(0, 0.3, h.size)
    cloud = rng.uniform(0.45, 1.0)
    Qsol = 22e3 * cloud * np.clip(np.sin(np.pi * (h - 6.0) / 12.0), 0, None)
    occ = (h >= 8) & (h < 18)
    Qint = np.where(occ, rng.uniform(13e3, 18e3), 2.5e3)
    base_kw = np.where(occ, 12.0, 3.0)
    price = np.array([tou_price(x) for x in h])
    return DayProfile(To, Qsol, Qint, base_kw, price, occ)


def comfort_band(occupied: bool) -> tuple[float, float]:
    return (22.0, 25.0) if occupied else (18.0, 28.0)


@dataclass
class PlantConfig:
    zone: ZoneParams = field(default_factory=ZoneParams)
    chiller: ChillerParams = field(default_factory=ChillerParams)
    battery: BatteryParams = field(default_factory=BatteryParams)
