"""Grey-box system identification from BMS-style logs.

A BMS logs zone temperature, outdoor temperature, chiller stage and a solar
or irradiance signal. The building mass temperature is not measured. Here we
fit the four physical parameters of the 2R2C model (Ca, Cm, Rao, Ram) by
output-error least squares, and compare its multi-step prediction with a
purely data-driven ARX model fitted to the same data.

The grey-box model keeps physical meaning (resistances, capacitances), which
is what a controller needs when it is moved to a new season or setpoint.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .building import DT, STEPS_PER_DAY, ThermalZone, ZoneParams, make_day


@dataclass
class BmsLog:
    Ta: np.ndarray      # measured zone temperature (noisy)
    To: np.ndarray
    Qsol: np.ndarray
    occ: np.ndarray
    Qcool: np.ndarray
    Qint_nominal: float = 15e3


def generate_log(days: int, seed: int, true: ZoneParams | None = None, noise: float = 0.1,
                 heat_wave: float = 0.0, occupied_sp: tuple[float, float] = (22.0, 25.5)) -> BmsLog:
    """Simulate a building under a thermostat and log it like a BMS.

    The setpoint is stepped every two hours inside a normal range, as in a
    setpoint-perturbation test that an engineer would run on a real BMS to get
    informative data for model fitting.

    `heat_wave` adds degrees to the outdoor temperature and `occupied_sp`
    sets the occupied setpoint range, so a validation log can come from an
    operating regime the model was not fitted on."""
    rng = np.random.default_rng(seed)
    zone = ThermalZone(true or ZoneParams())
    x = np.array([24.0, 25.0])
    stage = 0
    cols = {k: [] for k in ("Ta", "To", "Qsol", "occ", "Qcool")}
    for _ in range(days):
        d = make_day(rng)
        d.To = d.To + heat_wave
        for k in range(STEPS_PER_DAY):
            if k % 8 == 0:
                sp = rng.uniform(*occupied_sp) if d.occupied[k] else rng.uniform(24.0, 28.0)
            if x[0] > sp + 0.4:
                stage = min(stage + 1, 3)
            elif x[0] < sp - 1.0:
                stage = max(stage - 1, 0)
            Q = stage * 22e3
            cols["Ta"].append(x[0] + rng.normal(0, noise))
            cols["To"].append(d.To[k]); cols["Qsol"].append(d.Qsol[k])
            cols["occ"].append(float(d.occupied[k])); cols["Qcool"].append(Q)
            x = zone.step(x, d.To[k], d.Qsol[k], d.Qint[k], Q)
    return BmsLog(**{k: np.asarray(v) for k, v in cols.items()})


def simulate_greybox(theta: np.ndarray, log: BmsLog) -> np.ndarray:
    Ca, Cm, Rao, Ram, qint = np.exp(theta)
    p = ZoneParams(Ca=Ca, Cm=Cm, Rao=Rao, Ram=Ram)
    Ad, Bd = ThermalZone.discretise(p, DT)
    # unmeasured mass node: start it at the first measured air temperature
    x = np.array([log.Ta[0], log.Ta[0]])
    out = np.empty_like(log.Ta)
    for k in range(log.Ta.size):
        out[k] = x[0]
        Qint = qint if log.occ[k] > 0.5 else 0.17 * qint
        x = Ad @ x + Bd @ np.array([log.To[k], log.Qsol[k], Qint, log.Qcool[k]])
    return out


def fit_greybox(log: BmsLog, guess: ZoneParams | None = None) -> tuple[ZoneParams, float]:
    """Fit Ca, Cm, Rao, Ram and the internal-gain level. Returns params and Qint."""
    g = guess or ZoneParams(Ca=3e6, Cm=3e7, Rao=1 / 300, Ram=1 / 1500)
    theta0 = np.log([g.Ca, g.Cm, g.Rao, g.Ram, 10e3])
    res = least_squares(lambda th: simulate_greybox(th, log) - log.Ta, theta0,
                        x_scale=1.0, max_nfev=400)
    Ca, Cm, Rao, Ram, qint = np.exp(res.x)
    return ZoneParams(Ca=Ca, Cm=Cm, Rao=Rao, Ram=Ram), float(qint)


def greybox_predict(p: ZoneParams, qint: float, log: BmsLog) -> np.ndarray:
    return simulate_greybox(np.log([p.Ca, p.Cm, p.Rao, p.Ram, qint]), log)


# ---------------------------------------------------------------------------
def _arx_features(Ta_prev, Ta_prev2, log: BmsLog, k: int) -> np.ndarray:
    return np.array([Ta_prev, Ta_prev2, log.To[k - 1], log.Qsol[k - 1] / 1e4,
                     log.occ[k - 1], log.Qcool[k - 1] / 1e4, 1.0])


def fit_arx(log: BmsLog) -> np.ndarray:
    """Black-box ARX(2) fitted by one-step least squares."""
    X = np.array([_arx_features(log.Ta[k - 1], log.Ta[k - 2], log, k) for k in range(2, log.Ta.size)])
    y = log.Ta[2:]
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return w


def arx_predict(w: np.ndarray, log: BmsLog) -> np.ndarray:
    """Free-run (multi-step) simulation, like a controller would use it."""
    out = np.empty_like(log.Ta)
    out[:2] = log.Ta[:2]
    for k in range(2, log.Ta.size):
        out[k] = _arx_features(out[k - 1], out[k - 2], log, k) @ w
    return out


def rmse(a: np.ndarray, b: np.ndarray, warmup: int = STEPS_PER_DAY) -> float:
    """RMSE after a one-day warm-up, because the mass temperature of the
    building is not measured and both models start from a guess of it."""
    return float(np.sqrt(np.mean((a[warmup:] - b[warmup:]) ** 2)))
