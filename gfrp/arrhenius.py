"""Arrhenius time-shift factors and effective service temperature.

Conventions
-----------
* Temperatures are in deg C at the API boundary and converted to kelvin inside.
* Ea is in kJ/mol at the API boundary.
* The acceleration factor AF is defined so that
      service time = chamber time x AF
  i.e. AF = k_chamber / k_service = exp[(Ea/R) (1/T_service - 1/T_chamber)].
  AF > 1 whenever the service temperature is below the chamber temperature.

The time-shift approach (Bank & Gentry 1995; Chen, Davalos & Ray 2006) shifts the
whole retention curve along the time axis, so it is valid for any curve shape
(linear, exponential, sqrt-t, saturating). Dividing a fitted rate constant by AF
("k/AF") is only equivalent for models that are linear in t; for a sqrt-t model it
over-predicts life by a factor AF. This module therefore only ever multiplies
chamber TIME by AF.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_GAS = 8.314462618  # J/(mol K), CODATA 2018
HOURS_PER_YEAR = 8766.0  # 365.25 d x 24 h
ZERO_C = 273.15


@dataclass(frozen=True)
class EaSource:
    label: str
    ea_kj: float
    basis: str
    citation: str
    verified: str


# Literature basis for activation energy. Values are deliberately kept editable in
# the app; this list documents where the defaults come from and how sure we are.
EA_LIBRARY: list[EaSource] = [
    EaSource(
        "Low (conservative)", 14.0,
        "Ea/R = 1682 K, glass/vinyl-ester GFRP, neutral water, t > 150 d",
        "Hota G., Barker W., Manalo A. (2020) Degradation mechanism of glass fiber/"
        "vinylester-based composite materials under accelerated and natural aging. "
        "Constr. Build. Mater. 256:119462. doi:10.1016/j.conbuildmat.2020.119462",
        "Converted from Ea/R x R. Check against the table in the paper.",
    ),
    EaSource(
        "Central", 46.0,
        "Ea/R = 5527 K, same material system, neutral water, 0-150 d, ILSS",
        "Hota, Barker & Manalo (2020), as above",
        "Converted from Ea/R x R. Check against the table in the paper.",
    ),
    EaSource(
        "High (optimistic sensitivity)", 70.0,
        "Upper sensitivity bound inside the 36-91 kJ/mol range reported for GFRP "
        "in concrete environments",
        "Range summarised in Tu J., Xie H., Gao K. (2020) Materials 13(10):2341, "
        "citing Robert & Benmokrane (2013), Davalos, Chen & Ray (2012), Dejke (2001)",
        "Range verified in Tu et al. (2020); 70 itself is a chosen point, not a measured value.",
    ),
    EaSource(
        "Alkaline-solution range (reference only)", 26.9,
        "Unstressed GFRP (epoxy) bars in simulated pore solution, 23-60 C; "
        "literature range for alkaline exposure 12-41 kJ/mol",
        "Tu, Xie & Gao (2020) Materials 13:2341; Chen, Davalos & Ray (2006) "
        "J. Compos. Constr. 10(4):279-286",
        "Verified in Tu et al. (2020) text. Epoxy matrix and alkaline medium: not "
        "directly transferable to vinyl-ester in humid air.",
    ),
]


def c_to_k(t_c):
    return np.asarray(t_c, dtype=float) + ZERO_C


def acceleration_factor(ea_kj: float, t_service_c, t_chamber_c: float = 60.0):
    """AF = exp[(Ea/R)(1/Ts - 1/Tc)]. Vectorised over t_service_c."""
    ea = ea_kj * 1000.0
    return np.exp(ea / R_GAS * (1.0 / c_to_k(t_service_c) - 1.0 / c_to_k(t_chamber_c)))


def effective_temperature(temps_c, ea_kj: float, weights=None) -> float:
    """Arrhenius-weighted (mean kinetic) temperature of a temperature history, deg C.

    T_eff = (Ea/R) / ( -ln( mean( exp(-Ea/(R T_i)) ) ) )

    This is the single constant temperature that produces the same total
    degradation as the real fluctuating history. It is always >= the arithmetic
    mean because the Arrhenius rate is convex in T.
    """
    t = c_to_k(np.asarray(temps_c, dtype=float))
    ok = np.isfinite(t)
    t = t[ok]
    if t.size == 0:
        raise ValueError("No valid temperatures supplied")
    w = None if weights is None else np.asarray(weights, dtype=float)[ok]
    ea = ea_kj * 1000.0
    # Work relative to the mean to avoid underflow of exp(-Ea/RT).
    t_ref = float(np.mean(t))
    rel = np.exp(-ea / R_GAS * (1.0 / t - 1.0 / t_ref))
    mean_rel = float(np.average(rel, weights=w))
    inv_teff = 1.0 / t_ref - np.log(mean_rel) * R_GAS / ea
    return float(1.0 / inv_teff - ZERO_C)


def history_acceleration_factor(temps_c, ea_kj: float, t_chamber_c: float = 60.0) -> float:
    """AF for a whole temperature history = AF at the effective temperature."""
    return float(acceleration_factor(ea_kj, effective_temperature(temps_c, ea_kj), t_chamber_c))


def humidity_factor(rh_chamber: float, rh_service: float, n: float) -> float:
    """Peck-type humidity factor (RH_chamber / RH_service)^n. n = 0 switches it off.

    Exploratory only. Arrhenius alone (n = 0) is the conservative choice for
    wet / submerged service because it assumes the service moisture is as severe
    as the 98 %RH chamber.
    """
    if n == 0:
        return 1.0
    rh_service = max(float(rh_service), 1.0)
    return float((rh_chamber / rh_service) ** n)


def chamber_hours_to_years(hours, af: float, knockdown: float = 1.0):
    """Service years = chamber hours x AF / 8766 / knock-down factor."""
    return np.asarray(hours, dtype=float) * af / HOURS_PER_YEAR / knockdown


def ea_for_target_life(chamber_h: float, target_years: float, t_service_c: float,
                       t_chamber_c: float = 60.0) -> float:
    """Ea (kJ/mol) needed for the chamber life to equal target_years in service."""
    af_needed = target_years * HOURS_PER_YEAR / chamber_h
    if af_needed <= 0:
        return float("nan")
    dinv = 1.0 / c_to_k(t_service_c) - 1.0 / c_to_k(t_chamber_c)
    return float(np.log(af_needed) * R_GAS / dinv / 1000.0)
