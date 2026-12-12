"""Reproduce every number and figure in the README.

    python scripts/run_experiments.py            # full run (~6 min on a laptop)
    python scripts/run_experiments.py --quick    # smoke run (~30 s)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvac_safe_rl.building import STEPS_PER_DAY, comfort_band, make_day  # noqa: E402
from hvac_safe_rl.controllers import (  # noqa: E402
    COMFORT_WEIGHT, MPCController, QLearningController, RuleBasedController,
)
from hvac_safe_rl.env import BuildingEnv  # noqa: E402
from hvac_safe_rl import sysid  # noqa: E402

NAVY, GOLD, RED, GREY, BLUE = "#0c1c30", "#c8a84b", "#c0392b", "#8a94a3", "#2e6fbf"
COLORS = {"Rule-based BMS": GREY, "MPC (perfect forecast)": NAVY,
          "Plain Q-learning": RED, "Shielded Q-learning (safe RL)": GOLD}


def evaluate(env, ctrl, days, trace_day=None):
    rows, trace = [], None
    for i, day in enumerate(days):
        s = env.reset(day)
        tot = {"cost": 0.0, "chiller_kwh": 0.0, "comfort_kh": 0.0, "violations": 0}
        tr = []
        while not env.done:
            st, cmd = ctrl.act(env, s)
            s, info = env.step(st, cmd)
            for k in ("cost", "chiller_kwh", "comfort_kh"):
                tot[k] += info[k]
            tot["violations"] += sum(info["violations"].values())
            tr.append((info["Ta"], info["stage"], info["soc"], info["To"]))
        rows.append(tot)
        if trace_day is not None and i == trace_day:
            trace = np.array(tr)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    mean["objective"] = mean["cost"] + COMFORT_WEIGHT * mean["comfort_kh"]
    return mean, trace


def rolling(x, w=200):
    x = np.asarray(x, float)
    if x.size < w:
        w = max(1, x.size // 5)
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=30000)
    args = ap.parse_args()
    episodes = 300 if args.quick else args.episodes
    n_test = 5 if args.quick else 30

    out_res, out_fig = ROOT / "results", ROOT / "figures"
    out_res.mkdir(exist_ok=True); out_fig.mkdir(exist_ok=True)

    env = BuildingEnv()
    rng_train = np.random.default_rng(1)
    train_days = [make_day(rng_train) for _ in range(200)]
    rng_test = np.random.default_rng(999)
    test_days = [make_day(rng_test) for _ in range(n_test)]

    controllers = [RuleBasedController(), MPCController(),
                   QLearningController(shielded=False, seed=0),
                   QLearningController(shielded=True, seed=0)]
    results, traces, train_logs = {}, {}, {}
    for c in controllers:
        t0 = time.time()
        if isinstance(c, QLearningController):
            train_logs[c.name] = c.train(env, train_days, episodes)
        m, tr = evaluate(env, c, test_days, trace_day=0)
        m["train_violations_total"] = (sum(l["violations"] for l in train_logs[c.name])
                                       if c.name in train_logs else 0)
        results[c.name] = m
        traces[c.name] = tr
        print(f"{c.name:32s} cost ${m['cost']:.2f}/day  comfort {m['comfort_kh']:.2f} K*h  "
              f"violations {m['violations']:.2f}/day  ({time.time() - t0:.0f} s)")

    # ---- grey-box identification -----------------------------------------
    tr_log = sysid.generate_log(14, seed=11)
    va_same = sysid.generate_log(7, seed=22)
    va_hot = sysid.generate_log(7, seed=22, heat_wave=5.0, occupied_sp=(21.0, 23.0))
    p_fit, q_fit = sysid.fit_greybox(tr_log)
    w_arx = sysid.fit_arx(tr_log)
    true = sysid.ZoneParams()
    sid = {
        "params": {n: {"true": getattr(true, n), "fitted": getattr(p_fit, n),
                       "error_pct": 100 * (getattr(p_fit, n) / getattr(true, n) - 1)}
                   for n in ("Ca", "Cm", "Rao", "Ram")},
        "validation_rmse_K": {},
    }
    preds = {}
    for name, log in (("same_regime", va_same), ("heat_wave_new_setpoints", va_hot)):
        g, a = sysid.greybox_predict(p_fit, q_fit, log), sysid.arx_predict(w_arx, log)
        preds[name] = (log, g, a)
        sid["validation_rmse_K"][name] = {"grey_box_2R2C": sysid.rmse(g, log.Ta),
                                          "black_box_ARX": sysid.rmse(a, log.Ta)}
        print(f"{name:26s} grey-box RMSE {sid['validation_rmse_K'][name]['grey_box_2R2C']:.2f} K"
              f" | ARX RMSE {sid['validation_rmse_K'][name]['black_box_ARX']:.2f} K")

    json.dump({"episodes": episodes, "test_days": n_test, "comfort_weight_usd_per_Kh": COMFORT_WEIGHT,
               "controllers": results, "system_identification": sid},
              open(out_res / "metrics.json", "w"), indent=2)

    # ---- figure 1: headline comparison -----------------------------------
    names = list(results)
    short = ["Rule-based\nBMS", "MPC\n(perfect forecast)", "Plain\nQ-learning", "Shielded\nQ-learning"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    panels = [("objective", "Cost + comfort penalty [$/day]"),
              ("comfort_kh", "Comfort violation [K*h/day]"),
              ("violations", "Equipment-limit violations [per day]")]
    for a, (k, title) in zip(ax, panels):
        vals = [results[n][k] for n in names]
        bars = a.bar(short, vals, color=[COLORS[n] for n in names])
        a.set_title(title, fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(axis="x", labelsize=8.5)
        for b_, v in zip(bars, vals):
            a.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"Mean over {n_test} unseen summer days", fontsize=12)
    fig.tight_layout(); fig.savefig(out_fig / "comparison.png", dpi=150); plt.close(fig)

    # ---- figure 2: safety during training --------------------------------
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for n, logs in train_logs.items():
        ax.plot(rolling([l["violations"] for l in logs]), color=COLORS[n], label=n, lw=1.8)
    ax.set_xlabel("Training episode (1 episode = 1 day)")
    ax.set_ylabel("Equipment-limit violations per day")
    ax.set_title("Safety while learning: the shield keeps violations at zero from the first episode")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out_fig / "training_safety.png", dpi=150); plt.close(fig)

    # ---- figure 3: one test day -------------------------------------------
    hours = np.arange(STEPS_PER_DAY) / 4 + 0.25
    lo = np.array([comfort_band(bool(o))[0] for o in test_days[0].occupied])
    hi = np.array([comfort_band(bool(o))[1] for o in test_days[0].occupied])
    fig, ax = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    ax[0].fill_between(hours, lo, hi, color=GOLD, alpha=0.12, step="pre", label="Comfort band")
    for n in names:
        ax[0].plot(hours, traces[n][:, 0], color=COLORS[n], lw=1.6, label=n)
        ax[1].step(hours, traces[n][:, 1], color=COLORS[n], lw=1.4, where="pre")
        ax[2].plot(hours, 100 * traces[n][:, 2], color=COLORS[n], lw=1.6)
    ax[0].set_ylabel("Zone temp [C]"); ax[0].set_ylim(17, 30)
    ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax[1].set_ylabel("Chiller stage"); ax[1].set_yticks([0, 1, 2, 3])
    ax[2].set_ylabel("Battery SOC [%]"); ax[2].set_xlabel("Hour of day")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.axvspan(12, 18, color=RED, alpha=0.05)
    ax[0].set_title("One unseen test day (shaded: on-peak tariff 12:00-18:00)")
    fig.tight_layout(); fig.savefig(out_fig / "test_day.png", dpi=150); plt.close(fig)

    # ---- figure 4: system identification ---------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    titles = {"same_regime": "Same operating regime as the training log",
              "heat_wave_new_setpoints": "New regime: +5 C heat wave and 21-23 C occupied setpoints"}
    for a, (name, (log, g, ar)) in zip(ax, preds.items()):
        t = np.arange(log.Ta.size) / 4
        r = sid["validation_rmse_K"][name]
        a.plot(t, log.Ta, color=GREY, lw=0.8, label="BMS log (measured)")
        a.plot(t, g, color=GOLD, lw=1.5, label=f"Grey-box 2R2C, RMSE {r['grey_box_2R2C']:.2f} K")
        a.plot(t, ar, color=BLUE, lw=1.1, ls="--", label=f"Black-box ARX, RMSE {r['black_box_ARX']:.2f} K")
        a.axvspan(0, 24, color=GREY, alpha=0.08)
        a.set_title(titles[name], fontsize=10.5); a.set_ylabel("Zone temp [C]")
        a.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
        a.spines[["top", "right"]].set_visible(False)
    ax[1].set_xlabel("Hour (7 validation days, free-run simulation; first day shaded = warm-up)")
    fig.tight_layout(); fig.savefig(out_fig / "system_identification.png", dpi=150); plt.close(fig)
    print("saved results/ and figures/")


if __name__ == "__main__":
    main()
