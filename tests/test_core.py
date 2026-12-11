"""Core numerical checks. Run: pytest -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gfrp import arrhenius as ar
from gfrp import degradation as dg
from gfrp import mechanical as mech

DATA = Path(__file__).parents[1] / "data" / "example_impact_flat.csv"


def test_af_matches_hand_calculation():
    # Ea 46 kJ/mol, 23.71 C service, 60 C chamber -> AF = 7.616
    assert ar.acceleration_factor(46, 23.707256, 60) == pytest.approx(7.6162, rel=1e-4)
    assert ar.acceleration_factor(46, 60, 60) == pytest.approx(1.0)


def test_effective_temperature_constant_and_convex():
    assert ar.effective_temperature([25.0] * 10, 46) == pytest.approx(25.0, abs=1e-9)
    t = 20 + 8 * np.sin(np.linspace(0, 2 * np.pi, 8760))
    te = ar.effective_temperature(t, 46)
    assert te > np.mean(t)
    # MKT definition: mean of exp(-Ea/RT) equals exp(-Ea/RTeff)
    ea = 46e3
    lhs = np.mean(np.exp(-ea / (ar.R_GAS * (t + 273.15))))
    rhs = np.exp(-ea / (ar.R_GAS * (te + 273.15)))
    assert lhs == pytest.approx(rhs, rel=1e-10)


def test_time_shift_not_k_over_af_for_sqrt_model():
    m = dg.MODELS["fickian"]
    k, af, thr = 0.05, 7.6, 0.5
    t_c = m.life_kh(thr, np.array([k]))[0]
    # service retention R_s(t) = 1 - k sqrt(t / AF) -> life = AF * t_c
    t_s = ((1 - thr) / (k / np.sqrt(af))) ** 2
    assert t_s == pytest.approx(af * t_c)


@pytest.mark.parametrize("key", ["linear", "exponential", "fickian"])
def test_fit_recovers_known_rate(key):
    m = dg.MODELS[key]
    t = np.repeat([0, 2000, 3000, 4000], 3).astype(float)
    y = 9000 * m.f(t / 1000, 0.03)
    pts = pd.DataFrame({"t_h": t, "y": y, "group": 0, "energy_pct": 0, "specimen": "s"})
    f = dg.fit(pts, key, "free")
    assert f.k == pytest.approx(0.03, rel=1e-6)
    assert f.intercepts[0] == pytest.approx(9000, rel=1e-6)


needs_data = pytest.mark.skipif(not DATA.exists(), reason="example data not in this copy")


@needs_data
def test_levels_without_ageing_do_not_change_rate():
    d = dg.normalise(dg.derive_impact_properties(pd.read_csv(DATA)), "peak_force_N")
    dc = d[d.coating == "UC"]
    p_all, mode, _ = dg.points_for(dc, [25, 50, 75, 100], "free")
    p_aged, _, _ = dg.points_for(dc, [75, 100], "free")
    assert dg.fit(p_all, "linear", mode).k == pytest.approx(dg.fit(p_aged, "linear", mode).k,
                                                             rel=1e-6)


def test_ilss_and_flexural_formulas():
    assert mech.ilss(3000, 10, 5) == pytest.approx(45.0)
    assert mech.flexural_strength(1000, 160, 13, 5) == pytest.approx(3 * 1000 * 160 / (2 * 13 * 25))
    assert mech.outer_strain(1.0, 160, 5) == pytest.approx(6 * 5 / 160 ** 2)
