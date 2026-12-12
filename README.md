<div align="center">

# Safe Reinforcement Learning for Building HVAC

**A learning controller for a chiller and a battery that never breaks an equipment limit, not even while it is learning**

![tests](https://github.com/farrukhhussai/safe-rl-building-hvac/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-c8a84b)

by **[Farrukh Hussain](https://farrukhhussai.github.io/)** · Electrical Engineer (10+ years in PLC/SCADA, BMS and power distribution) · MEng Electrical & Computer Engineering, University of Windsor

</div>

---

Reinforcement learning (RL) can cut building energy cost, but a plain RL agent learns by trial and error. On a real plant, that error means short-cycling compressors, jumping chiller stages and draining batteries past their limits. Field engineers will not let such a controller near a live chiller.

This project builds a physics-based office-zone model with **real equipment limits** (compressor minimum run and off timers, one-stage-at-a-time chiller staging, battery state-of-charge limits) and compares four controllers on it. The proposed **shielded Q-learning** agent puts a model-based safety shield between the agent and the plant.

![Comparison of the four controllers](figures/comparison.png)

## Results (30 unseen summer days)

| Controller | Energy cost [$/day] | Comfort violation [K·h/day] | Cost + comfort penalty [$/day] | Equipment-limit violations [per day] | Violations during training |
|---|---:|---:|---:|---:|---:|
| Rule-based BMS (thermostat + TOU battery schedule) | 36.66 | 3.56 | 54.45 | 0 | n/a |
| MPC with a perfect weather forecast (benchmark) | 36.33 | 0.00 | 36.33 | 0 | n/a |
| Plain Q-learning | 40.55 | 4.23 | 61.70 | **3.60** | **266,726** |
| **Shielded Q-learning (this work)** | 42.40 | **0.20** | **43.41** | **0** | **0** |

Comfort is priced at $5 per K·h outside the band (22 to 25 °C occupied, 18 to 28 °C unoccupied). All numbers come from `results/metrics.json`, written by `scripts/run_experiments.py`.

**What the numbers show**

- **Safety:** the shielded agent broke **zero** equipment limits in 30,000 training days and on every test day. The plain agent broke them 266,726 times while learning and still 3.6 times a day after training.
- **Comfort:** the shielded agent cut comfort violations by 94% compared with the rule-based BMS (3.56 to 0.20 K·h a day).
- **Overall:** on cost plus comfort, the shielded agent is **20% better than the rule-based BMS**. It is still 19% behind MPC with a perfect forecast, which is the best case and needs a weather forecast and a model at run time.
- **Honest trade-off:** the shielded agent spends $5.74 a day more on energy than the rule-based BMS. It buys comfort with that money, and its battery use is not yet good (see Limitations).

![Safety during training](figures/training_safety.png)

## The plant model

A two-resistance, two-capacitance (2R2C) grey-box model of a ~600 m² open-plan office zone, discretised exactly (zero-order hold) at 15-minute steps:

$$C_a\,\dot T_a = \frac{T_o - T_a}{R_{ao}} + \frac{T_m - T_a}{R_{am}} + f\,Q_{sol} + Q_{int} - Q_{cool}$$

$$C_m\,\dot T_m = \frac{T_a - T_m}{R_{am}} + (1-f)\,Q_{sol}$$

| Part | Model |
|---|---|
| Zone | $C_a$ = 6 MJ/K, $C_m$ = 60 MJ/K, $UA_{envelope}$ = 450 W/K, $h_{air-mass}A$ = 2,500 W/K |
| Chiller | 3 stages × 22 kW cooling; air-cooled COP falling from 4.6 at 25 °C outdoor; **30-minute minimum run and off time; one stage change per 15 minutes** |
| Battery | 60 kWh, ±20 kW, 95% one-way efficiency, **SOC kept between 10% and 90%**, no export to grid |
| Weather | Synthetic summer days: daily mean 26 to 32 °C, 3.5 to 6.5 K swing, random cloud cover |
| Tariff | Time of use: $0.08 off-peak, $0.13 mid-peak, $0.26 on-peak (12:00 to 18:00) |
| Loads | 13 to 18 kW internal gains when occupied (08:00 to 18:00), 12 kW plug and lighting load |

The environment applies every action it receives, the way a plant would without interlocks, and **counts** each broken limit. That is what makes safety measurable.

## The safety shield

The shield (`src/hvac_safe_rl/shield.py`) checks every action before it reaches the plant:

1. **Hard limits, always enforced:** compressor timers, staging, battery SOC. If the request breaks one, the shield picks the closest action that does not.
2. **Comfort look-ahead using the physics model:** if the requested stage would push the zone out of the comfort band at the next step, the shield picks the feasible stage closest to the request that keeps it inside.

The shield changes the action as little as possible, so the agent still makes every decision that is safe. During learning, the agent updates both the action it proposed and the action actually applied (as in Alshiekh et al., *Safe Reinforcement Learning via Shielding*, AAAI 2018). Without that, actions the shield always overrides keep their initial Q-value and the greedy policy keeps choosing them.

## Controllers compared

| Controller | How it decides |
|---|---|
| Rule-based BMS | A typical sequence of operation: a dead-band thermostat (24 °C occupied, 27 °C setback), one stage per step, built-in anti-short-cycle timers; the battery charges off-peak and discharges on-peak |
| MPC | Beam search over chiller stage sequences 3 hours ahead with a **perfect** forecast of weather and loads; equipment limits enforced inside the search |
| Plain Q-learning | Tabular Q-learning; state = zone temperature, time-of-day period, stage, timer status, SOC; action = stage down/hold/up × battery discharge/idle/charge; limits only as a reward penalty |
| Shielded Q-learning | The same agent behind the safety shield |

![One test day](figures/test_day.png)

## Physics-informed model from BMS data

Before a model-based shield or MPC can run on a real building, the model has to come from data. `src/hvac_safe_rl/sysid.py` fits the four physical parameters of the 2R2C model to a two-week BMS-style log: zone temperature with sensor noise, outdoor temperature, solar signal, chiller stage, occupancy schedule, and setpoint steps every two hours. The mass temperature is not measured and the internal gains are not known. The fitted model is compared with a black-box ARX model fitted to the same log.

| Free-run prediction RMSE | Grey-box 2R2C | Black-box ARX |
|---|---:|---:|
| Same operating regime as the training log | 0.48 K | **0.37 K** |
| New regime: +5 °C heat wave and 21 to 23 °C occupied setpoints | **0.32 K** | 1.17 K |

The black-box model fits the regime it was trained on, but in a heat wave with new setpoints its error triples (0.37 to 1.17 K), while the physics-based model stays accurate. That matters for RL: a learning controller drives the building into regimes the historical log never saw. The fit recovers the air capacitance within 3% and both resistances within 15%; the mass capacitance is only weakly identifiable from two weeks of air-temperature data.

![System identification](figures/system_identification.png)

## Limitations and next steps

- **Battery use:** the shielded agent does not yet learn the charge-off-peak, discharge-on-peak pattern that the rule and MPC follow, and it sometimes runs the chiller at night when it is not needed. A tabular agent with a coarse time state sees the delayed value of stored energy poorly. Next: function approximation (DQN or SAC) with price and weather forecasts in the state.
- **Synthetic data:** weather and loads are synthetic. Next: real weather files and a public building benchmark (BOPTEST, CityLearn or Sinergym), and fitting the model to a real BMS dataset.
- **One zone, one chiller:** next is a multi-zone building with chiller staging across two machines.
- **Toward hardware:** the shield logic is simple enough to run in a PLC or BMS controller. The planned path is simulation, then hardware in the loop, then a supervised field trial.

## Reproduce

```bash
git clone https://github.com/farrukhhussai/safe-rl-building-hvac.git
cd safe-rl-building-hvac
pip install -r requirements.txt
pytest -q                                  # 10 tests
python scripts/run_experiments.py          # full run, about 6 minutes on a laptop
python scripts/run_experiments.py --quick  # 30-second smoke run
```

## Repository layout

```
src/hvac_safe_rl/
  building.py      2R2C zone (exact discretisation), chiller, battery, weather, tariff
  env.py           episode loop; applies actions and counts broken limits
  shield.py        hard-limit projection + model-based comfort look-ahead
  controllers.py   rule-based BMS, MPC, Q-learning (plain / shielded)
  sysid.py         grey-box fitting from BMS-style logs, ARX baseline
scripts/run_experiments.py   produces results/metrics.json and figures/
tests/                       physics, constraint accounting, shield, identification
```

## Author

**Farrukh Hussain**, MEng. Electrical engineer with 10+ years on PLC/SCADA, BMS interfaces, chiller and HVAC electrical design, and power distribution, now working on safe, data-driven control for building energy systems.

[Portfolio](https://farrukhhussai.github.io/) · [LinkedIn](https://www.linkedin.com/in/farrukh-hussain-14415647/) · [Kaggle](https://www.kaggle.com/farrukhhussai) · [More Electrical × AI projects](https://github.com/farrukhhussai/electrical-ai-projects)

If you use this code, please cite it with the details in `CITATION.cff`. MIT licence.
