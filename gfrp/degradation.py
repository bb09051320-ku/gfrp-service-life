"""Property-retention models, fitting, service-life extrapolation and uncertainty.

Design decisions (see AUDIT.md for why):

1. Fits are done on the individual specimens, never on averages, so replicates
   (CHS / SHS / RHS later) are used properly and n is honest.
2. The unaged value is NOT forced to retention = 1. Either
     * 'free'  : each energy level gets its own fitted intercept a_E
                 y = a_E * f(t; k)   (uncertainty of the single 0 h coupon is carried), or
     * 'curve' : the unaged energy curve y0(E) = A E^b is fitted on all 0 h coupons,
                 every specimen (0 h included) is divided by y0(E), and R = f(t; k)
                 is fitted with the 0 h points kept as data (their scatter counts).
3. One shared degradation constant k per fit. 25 % and 50 % levels that only have
   0 h data add one intercept each and one data point each: they carry NO
   information on k. The pooled rate is therefore set by the aged 75 / 100 % data.
4. Service life = chamber hours to threshold x AF (time shift), never k / AF.
5. When the one-sided 95 % confidence bound on k includes zero, the data do not
   demonstrate degradation, and the upper life bound is reported as unbounded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .arrhenius import HOURS_PER_YEAR

KH = 1000.0  # internal time unit: thousands of chamber hours (better conditioning)


# --------------------------------------------------------------------------- models
@dataclass(frozen=True)
class Model:
    key: str
    label: str
    equation: str
    n_shape: int  # number of shape parameters (k, and R_inf for saturating)

    def f(self, t_kh, k, rinf=None):
        t_kh = np.asarray(t_kh, dtype=float)
        if self.key == "linear":
            return 1.0 - k * t_kh
        if self.key == "exponential":
            return np.exp(-k * t_kh)
        if self.key == "fickian":
            return 1.0 - k * np.sqrt(t_kh)
        if self.key == "saturating":
            return rinf + (1.0 - rinf) * np.exp(-k * t_kh)
        raise KeyError(self.key)

    def life_kh(self, thr, k, rinf=None):
        """Chamber time (kh) to reach retention thr. inf if never reached."""
        k = np.asarray(k, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.key == "linear":
                out = (1.0 - thr) / k
            elif self.key == "exponential":
                out = -np.log(thr) / k
            elif self.key == "fickian":
                out = ((1.0 - thr) / k) ** 2
            elif self.key == "saturating":
                if rinf is None or thr <= rinf:
                    return np.full_like(k, np.inf, dtype=float)
                out = -np.log((thr - rinf) / (1.0 - rinf)) / k
            else:
                raise KeyError(self.key)
        out = np.where(k > 0, out, np.inf)
        return out


MODELS: dict[str, Model] = {
    "linear": Model("linear", "Linear (zero-order)", "R = 1 - k t", 1),
    "exponential": Model("exponential", "Exponential (first-order)", "R = exp(-k t)", 1),
    "fickian": Model("fickian", "Diffusion (sqrt-t)", "R = 1 - k sqrt(t)", 1),
    "saturating": Model("saturating", "Saturating (Phani-Bose type)",
                        "R = R_inf + (1 - R_inf) exp(-k t)", 2),
}


# --------------------------------------------------------------------------- fitting
@dataclass
class FitResult:
    model: Model
    mode: str
    groups: list
    intercepts: dict
    k: float
    se_k: float
    rinf: float | None
    n: int
    p: int
    dof: int
    rss: float
    s: float
    aicc: float
    r2: float
    data: pd.DataFrame = field(repr=False)

    # k is per 1000 chamber hours internally
    @property
    def k_per_1000h(self):
        return self.k

    def t_crit(self, conf=0.95, one_sided=True):
        if self.dof <= 0 or not np.isfinite(self.se_k):
            return np.nan
        q = conf if one_sided else 0.5 + conf / 2
        return float(stats.t.ppf(q, self.dof))

    def k_bounds(self, conf=0.95):
        tc = self.t_crit(conf, one_sided=True)
        if not np.isfinite(tc):
            return np.nan, np.nan
        return self.k - tc * self.se_k, self.k + tc * self.se_k

    def p_degradation(self):
        """One-sided p-value for H0: k <= 0 (no degradation)."""
        if self.dof <= 0 or not np.isfinite(self.se_k) or self.se_k == 0:
            return np.nan
        return float(stats.t.sf(self.k / self.se_k, self.dof))

    def life_hours(self, thr):
        return float(self.model.life_kh(thr, np.array([self.k]), self.rinf)[0] * KH)

    def life_hours_bounds(self, thr, conf=0.95):
        """(lower, upper) one-sided bounds on chamber hours to threshold."""
        k_lo, k_hi = self.k_bounds(conf)
        if not np.isfinite(k_hi):
            return np.nan, np.nan
        lo = float(self.model.life_kh(thr, np.array([k_hi]), self.rinf)[0] * KH)
        hi = float(self.model.life_kh(thr, np.array([k_lo]), self.rinf)[0] * KH)
        return lo, hi

    def retention_points(self):
        return self.data

    def curve(self, t_h):
        return self.model.f(np.asarray(t_h) / KH, self.k, self.rinf)


def _aicc(n, p, rss):
    if rss <= 0:
        rss = 1e-300
    aic = n * np.log(rss / n) + 2 * p
    if n - p - 1 <= 0:
        return np.inf
    return float(aic + 2 * p * (p + 1) / (n - p - 1))


def fit(points: pd.DataFrame, model_key: str, mode: str = "free") -> FitResult:
    """Fit one degradation model.

    points: columns t_h, y and (mode 'free') group. In mode 'retention' y is already
    a retention (dimensionless) and the intercept is fixed at 1.
    """
    model = MODELS[model_key]
    d = points.dropna(subset=["t_h", "y"]).copy()
    t = d["t_h"].to_numpy(float) / KH
    y = d["y"].to_numpy(float)
    if mode == "free":
        groups = sorted(d["group"].unique().tolist(), key=lambda g: (str(type(g)), g))
        gidx = d["group"].map({g: i for i, g in enumerate(groups)}).to_numpy()
        a0 = []
        for g in groups:
            sub = d[d["group"] == g]
            a0.append(float(sub.loc[sub["t_h"] == sub["t_h"].min(), "y"].mean()))
        a0 = np.array(a0)
        ng = len(groups)
    else:
        groups, gidx, a0, ng = ["all"], np.zeros(len(d), int), np.array([]), 0

    k0 = 0.01
    x0 = list(a0) + [k0] + ([0.7] if model.n_shape == 2 else [])
    lb = [0.0] * ng + [-np.inf] + ([0.0] if model.n_shape == 2 else [])
    ub = [np.inf] * ng + [np.inf] + ([0.999] if model.n_shape == 2 else [])
    if model.key in ("exponential", "saturating"):
        lb[ng] = -5.0  # keep exp() finite

    def unpack(x):
        a = np.asarray(x[:ng]) if ng else np.array([1.0])
        k = x[ng]
        rinf = x[ng + 1] if model.n_shape == 2 else None
        return a, k, rinf

    def resid(x):
        a, k, rinf = unpack(x)
        scale = a[gidx] if ng else 1.0
        return scale * model.f(t, k, rinf) - y

    sol = optimize.least_squares(resid, x0, bounds=(lb, ub), method="trf",
                                 x_scale="jac", max_nfev=20000)
    a, k, rinf = unpack(sol.x)
    n, p = len(y), len(sol.x)
    rss = float(np.sum(sol.fun ** 2))
    dof = n - p
    s2 = rss / dof if dof > 0 else np.nan
    se_k = np.nan
    if dof > 0:
        J = sol.jac
        try:
            cov = np.linalg.pinv(J.T @ J) * s2
            se_k = float(np.sqrt(max(cov[ng, ng], 0.0)))
        except np.linalg.LinAlgError:
            pass
    scale = a[gidx] if ng else np.ones_like(y)
    d["retention"] = y / scale
    d["fitted_retention"] = model.f(t, k, rinf)
    ss_tot = float(np.sum((d["retention"] - d["retention"].mean()) ** 2))
    rss_r = float(np.sum((d["retention"] - d["fitted_retention"]) ** 2))
    r2 = 1 - rss_r / ss_tot if ss_tot > 0 else np.nan
    return FitResult(model, mode, groups, dict(zip(groups, a)) if ng else {"all": 1.0},
                     float(k), se_k, None if rinf is None else float(rinf), n, p, dof,
                     rss, float(np.sqrt(s2)) if np.isfinite(s2) else np.nan,
                     _aicc(n, p, rss), r2, d)


def select_model(points, mode, thr, candidates=("linear", "exponential", "fickian", "saturating"),
                 delta=2.0):
    """Fit all candidates; choose min AICc, then the most conservative (shortest
    life) among models within delta AICc of the best (Burnham & Anderson)."""
    fits = {}
    for m in candidates:
        try:
            fr = fit(points, m, mode)
        except Exception:  # noqa: BLE001 - a failed candidate is simply skipped
            continue
        if fr.dof < 1:
            continue
        fits[m] = fr
    valid = {m: f for m, f in fits.items() if np.isfinite(f.aicc)}
    if not valid:
        valid = fits
    if not valid:
        return None, fits
    best = min(valid.values(), key=lambda f: f.aicc)
    near = [f for f in valid.values() if f.aicc - best.aicc <= delta]
    chosen = min(near, key=lambda f: f.life_hours(thr))
    return chosen, fits


# --------------------------------------------------------------------------- data prep
PROPERTIES = {
    "peak_force_N": ("Peak force F_max", "N", True),
    "secant_stiffness_N_mm": ("Secant stiffness F_max / d(F_max)", "N/mm", True),
    "rebound_fraction": ("Rebound (elastic) energy fraction 1 - E_abs/E_i", "-", True),
    "absorbed_energy_J": ("Absorbed energy E_abs (damage, higher = worse)", "J", False),
}


def derive_impact_properties(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if {"peak_force_N", "disp_at_peak_mm"} <= set(d.columns):
        d["secant_stiffness_N_mm"] = d["peak_force_N"] / d["disp_at_peak_mm"]
    if {"absorbed_energy_J", "incident_energy_J"} <= set(d.columns):
        d["rebound_fraction"] = 1.0 - d["absorbed_energy_J"] / d["incident_energy_J"]
    return d


def normalise(df, prop, t_nom=5.2, thickness_exp=0.0, subtract_coating=True,
              energy_exp=0.0, ce_j_per_mm=6.7):
    """Optional thickness and incident-energy normalisation of one property.

    P* = P (t_nom / t_s)^n (E_nom / E_i)^m
    t_s = measured thickness - coating DFT (structural GFRP thickness) if requested.
    Defaults n = m = 0 (off): with n = 1 coupon per condition the exponent cannot be
    calibrated reliably from few coupons, and theory (n = 1.5 for
    plate bending) changes the answer by 4x, so it is a sensitivity, not a default.
    """
    d = df.copy()
    y = d[prop].astype(float)
    if thickness_exp and "thickness_mm" in d:
        ts = d["thickness_mm"].astype(float)
        if subtract_coating and "coating_dft_mm" in d:
            ts = ts - d["coating_dft_mm"].fillna(0).astype(float)
        y = y * (t_nom / ts) ** thickness_exp
    if energy_exp and "incident_energy_J" in d and "energy_pct" in d:
        e_nom = d["energy_pct"].astype(float) / 100.0 * ce_j_per_mm * t_nom
        y = y * (e_nom / d["incident_energy_J"].astype(float)) ** energy_exp
    d["y"] = y
    return d


def energy_curve(df0: pd.DataFrame, e_col="energy_pct"):
    """Power law y0 = A E^b on unaged specimens (log-log OLS). Returns (A, b, r2)."""
    d = df0[(df0[e_col] > 0) & (df0["y"] > 0)]
    if d[e_col].nunique() < 2:
        return None
    x, z = np.log(d[e_col].astype(float)), np.log(d["y"].astype(float))
    b, ln_a = np.polyfit(x, z, 1)
    pred = ln_a + b * x
    r2 = 1 - np.sum((z - pred) ** 2) / np.sum((z - z.mean()) ** 2)
    return float(np.exp(ln_a)), float(b), float(r2)


def points_for(d: pd.DataFrame, energies, baseline: str):
    """Build the points table for fit(). Returns (points, mode, curve_info)."""
    sub = d[d["energy_pct"].isin(energies)].copy()
    if baseline == "curve":
        ec = energy_curve(d[d["ageing_h"] == 0])
        if ec is None:
            raise ValueError("Energy-curve baseline needs 0 h data at >= 2 energy levels")
        a, b, _ = ec
        sub["y"] = sub["y"] / (a * sub["energy_pct"].astype(float) ** b)
        pts = sub.rename(columns={"ageing_h": "t_h"})[["t_h", "y", "energy_pct", "specimen"]]
        pts["group"] = "all"
        return pts, "retention", ec
    pts = sub.rename(columns={"ageing_h": "t_h"})[["t_h", "y", "energy_pct", "specimen"]].copy()
    pts["group"] = pts["energy_pct"]
    return pts, "free", None


# --------------------------------------------------------------------------- life + MC
def monte_carlo_life(fr: FitResult, thr: float, af_of_ea, ea_low, ea_mode, ea_high,
                     knockdown=1.0, n=5000, seed=12345):
    """Life distribution (years): k ~ k + se * t_dof, Ea ~ triangular(low, mode, high).

    af_of_ea: callable Ea[kJ/mol] -> AF (vectorised). Reproducible (fixed seed).
    """
    rng = np.random.default_rng(seed)
    if fr.dof > 0 and np.isfinite(fr.se_k):
        ks = fr.k + fr.se_k * rng.standard_t(fr.dof, size=n)
    else:
        ks = np.full(n, fr.k)
    if ea_high > ea_low:
        eas = rng.triangular(ea_low, min(max(ea_mode, ea_low), ea_high), ea_high, size=n)
    else:
        eas = np.full(n, ea_mode)
    life_kh = fr.model.life_kh(thr, ks, fr.rinf)
    yrs = life_kh * KH * af_of_ea(eas) / HOURS_PER_YEAR / knockdown
    return yrs


def pct(a, q):
    a = np.asarray(a, float)
    return float(np.percentile(np.where(np.isfinite(a), a, 1e12), q))


def interaction_test(d, energies_aged, model_key):
    """F-test: does the degradation rate differ between aged energy levels?

    Compares one shared k (free intercepts) against separate k per energy.
    """
    pts, mode, _ = points_for(d, energies_aged, "free")
    shared = fit(pts, model_key, mode)
    rss_sep, p_sep, n = 0.0, 0, 0
    ks = {}
    for e in energies_aged:
        fe = fit(pts[pts["energy_pct"] == e], model_key, mode)
        rss_sep += fe.rss
        p_sep += fe.p
        n += fe.n
        ks[e] = (fe.k, fe.se_k)
    df1, df2 = p_sep - shared.p, n - p_sep
    if df1 <= 0 or df2 <= 0 or rss_sep <= 0:
        return {"F": np.nan, "p": np.nan, "df": (df1, df2), "k_by_energy": ks}
    F = ((shared.rss - rss_sep) / df1) / (rss_sep / df2)
    return {"F": float(F), "p": float(stats.f.sf(F, df1, df2)), "df": (df1, df2),
            "k_by_energy": ks}


def compare_rates(f1: FitResult, f2: FitResult):
    """Welch-type t-test on k (coated vs uncoated)."""
    if not (np.isfinite(f1.se_k) and np.isfinite(f2.se_k)) or f1.dof <= 0 or f2.dof <= 0:
        return np.nan, np.nan
    v1, v2 = f1.se_k ** 2, f2.se_k ** 2
    se = np.sqrt(v1 + v2)
    dof = (v1 + v2) ** 2 / (v1 ** 2 / f1.dof + v2 ** 2 / f2.dof)
    tval = (f1.k - f2.k) / se
    return float(tval), float(2 * stats.t.sf(abs(tval), dof))


@dataclass
class LifeRow:
    coating: str
    basis: str
    status: str
    n_specimens: int
    n_aged: int
    model: str
    k_per_1000h: float
    se_k: float
    p_degradation: float
    chamber_h: float
    chamber_h_lower95: float
    years: float
    years_lower95: float
    mc_p5: float
    mc_p50: float
    mc_p95: float
    extrapolation_ratio: float
    note: str


def analyse_coating(d: pd.DataFrame, coating: str, *, model_key: str, baseline: str,
                    thr: float, af_central: float, af_of_ea, ea_low, ea_mode, ea_high,
                    knockdown: float = 1.0, all_levels=(25, 50, 75, 100),
                    speculative_energy_extrapolation: bool = False):
    """Service life per energy level and pooled, for one coating.

    Returns (rows: list[LifeRow], fits: dict[str, FitResult]).
    """
    dc = d[d["coating"] == coating]
    t_max = float(dc["ageing_h"].max())
    aged_levels = sorted(dc.loc[dc["ageing_h"] > 0, "energy_pct"].unique().tolist())
    present = sorted(dc["energy_pct"].unique().tolist())
    rows, fits = [], {}

    def row_from(fr, basis, status, note, n_spec, n_aged):
        ch = fr.life_hours(thr)
        lo, _ = fr.life_hours_bounds(thr)
        mc = monte_carlo_life(fr, thr, af_of_ea, ea_low, ea_mode, ea_high, knockdown)
        to_y = af_central / HOURS_PER_YEAR / knockdown
        return LifeRow(coating, basis, status, n_spec, n_aged, fr.model.label,
                       fr.k, fr.se_k, fr.p_degradation(), ch, lo, ch * to_y,
                       lo * to_y if np.isfinite(lo) else np.nan,
                       pct(mc, 5), pct(mc, 50), pct(mc, 95),
                       ch / t_max if t_max > 0 else np.nan, note)

    def do_fit(energies):
        pts, mode, _ = points_for(dc, energies, baseline)
        if model_key == "auto":
            fr, _ = select_model(pts, mode, thr)
        else:
            fr = fit(pts, model_key, mode)
        return fr, pts

    # 1. Measured series: every energy level that has aged data
    for e in aged_levels:
        fr, pts = do_fit([e])
        fits[f"{e:g}%"] = fr
        rows.append(row_from(fr, f"{e:g}%", "Measured",
                             "Rate fitted on this energy level only.",
                             len(pts), int((pts["t_h"] > 0).sum())))

    # 2. Pooled: all available data
    pooled = None
    if aged_levels:
        pooled, pts = do_fit(present)
        fits["Pooled"] = pooled
        n_rate = int((pts["t_h"] > 0).sum())
        note = (f"All {len(pts)} specimens used. Only the {n_rate} aged specimens "
                f"({', '.join(f'{e:g}%' for e in aged_levels)}) carry information on the rate; "
                "levels with 0 h data only fix their own baseline"
                + (" and the energy curve." if baseline == "curve" else "."))
        rows.append(row_from(pooled, "Pooled (all data)", "Measured (pooled)", note,
                             len(pts), n_rate))

    # 3. Levels without aged data: transferred (and optionally extrapolated)
    for e in all_levels:
        if e in aged_levels or pooled is None:
            continue
        has0 = e in present
        r = row_from(pooled, f"{e:g}%", "Inferred (transferred)",
                     ("No aged specimens at this energy. Life = pooled rate applied to this "
                      "level's own 0 h baseline. Valid only if the fractional degradation rate "
                      "does not depend on impact energy (check the energy x ageing test). "
                      + ("" if has0 else "No 0 h specimen at this level either.")),
                     int(has0), 0)
        rows.append(r)
        if speculative_energy_extrapolation and len(aged_levels) >= 2:
            ks = np.array([fits[f"{a:g}%"].k for a in aged_levels])
            es = np.array(aged_levels, float)
            slope, icpt = np.polyfit(es, ks, 1)
            k_e = max(icpt + slope * e, 0.0)
            ch = float(pooled.model.life_kh(thr, np.array([k_e]), pooled.rinf)[0] * KH)
            rows.append(LifeRow(coating, f"{e:g}%", "SPECULATIVE (rate extrapolated in energy)",
                                0, 0, pooled.model.label, k_e, np.nan, np.nan, ch, np.nan,
                                ch * af_central / HOURS_PER_YEAR / knockdown,
                                np.nan, np.nan, np.nan, np.nan,
                                ch / t_max if t_max > 0 else np.nan,
                                "Straight line through k(75 %) and k(100 %) extrapolated to this "
                                "energy, clipped at 0. Two single-coupon rates: sensitivity only."))
    return rows, fits


def rows_to_frame(rows):
    return pd.DataFrame([r.__dict__ for r in rows])
