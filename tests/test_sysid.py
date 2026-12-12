from hvac_safe_rl import sysid


def _fit():
    log = sysid.generate_log(14, seed=11)
    return log, sysid.fit_greybox(log)


def test_greybox_recovers_physical_parameters():
    # Air capacitance and the two resistances are well identified from zone
    # temperature alone. The mass capacitance is only weakly identifiable
    # from two weeks of air temperature, so it is not asserted here.
    _, (p, _) = _fit()
    true = sysid.ZoneParams()
    assert abs(p.Ca / true.Ca - 1) < 0.15
    assert abs(p.Ram / true.Ram - 1) < 0.20
    assert abs(p.Rao / true.Rao - 1) < 0.20


def test_greybox_extrapolates_better_than_black_box():
    tr, (p, q) = _fit()
    w = sysid.fit_arx(tr)
    hot = sysid.generate_log(7, seed=22, heat_wave=5.0, occupied_sp=(21.0, 23.0))
    assert sysid.rmse(sysid.greybox_predict(p, q, hot), hot.Ta) < 0.6 * sysid.rmse(sysid.arx_predict(w, hot), hot.Ta)
