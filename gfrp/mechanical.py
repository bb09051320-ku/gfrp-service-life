"""ILSS (ASTM D2344 short-beam) and flexural (ASTM D7264 / D790) calculations.

Both share one specimen table: specimen, coating, ageing_h, peak_load_N, five widths and
five thicknesses (any number >= 1 is accepted), span_mm and, for flexure, the
load-displacement curve for modulus.

ILSS (apparent short-beam strength):   F_sbs = 0.75 P_max / (b h)
Flexural, 3-point:                    sigma_f = 3 P L / (2 b h^2)
Flexural, 4-point (load span = L/2):  sigma_f = 3 P L / (4 b h^2)
Outer-fibre strain, 3-point:          eps = 6 delta h / L^2
Outer-fibre strain, 4-point (L/2):    eps = 4.36 delta h / L^2   (ASTM D7264 Proc. B)
Chord modulus (D7264):                E = d sigma / d eps between eps = 0.001 and 0.003
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .impact import infer_metadata


def ilss(peak_N, b_mm, h_mm):
    return 0.75 * np.asarray(peak_N, float) / (np.asarray(b_mm, float) * np.asarray(h_mm, float))


def flexural_strength(peak_N, span_mm, b_mm, h_mm, config="3-point"):
    P, L, b, h = (np.asarray(x, float) for x in (peak_N, span_mm, b_mm, h_mm))
    c = 3.0 / 2.0 if config == "3-point" else 3.0 / 4.0
    return c * P * L / (b * h ** 2)


def outer_strain(defl_mm, span_mm, h_mm, config="3-point"):
    c = 6.0 if config == "3-point" else 4.36
    return c * np.asarray(defl_mm, float) * h_mm / span_mm ** 2


def chord_modulus(curve: pd.DataFrame, span_mm, b_mm, h_mm, config="3-point",
                  eps_lo=0.001, eps_hi=0.003):
    """Chord modulus (MPa) from load (N) / displacement (mm) curve up to the peak."""
    c = curve.dropna()
    ip = int(np.argmax(c["load_N"].to_numpy()))
    c = c.iloc[: ip + 1]
    eps = outer_strain(c["disp_mm"].to_numpy(), span_mm, h_mm, config)
    sig = flexural_strength(c["load_N"].to_numpy(), span_mm, b_mm, h_mm, config)
    if eps.max() < eps_hi:
        return np.nan
    s1, s2 = np.interp([eps_lo, eps_hi], eps, sig)
    return float((s2 - s1) / (eps_hi - eps_lo))


def strain_at_break(peak_disp_mm, span_mm, h_mm, config="3-point"):
    return outer_strain(peak_disp_mm, span_mm, h_mm, config)


# --------------------------------------------------------------------------- parser
def read_instron_daq_workbook(file) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Parse the 'Peak Load Summary' workbook (Summary + one sheet per specimen).

    Returns (table, curves). Metadata (coating, ageing) is inferred from the source path.
    Width / thickness readings are taken from a '... Calculations' sheet if typed there.
    """
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    xl = pd.ExcelFile(io.BytesIO(raw), engine="openpyxl")
    summ, calc_info = None, None
    for sh in xl.sheet_names:
        df = xl.parse(sh, header=None)
        for i in range(min(15, len(df))):
            row = [str(x).strip().lower() for x in df.iloc[i].tolist()]
            if "specimen" in row and any(r.startswith("peak load") for r in row):
                hdr = [str(x).strip() for x in df.iloc[i]]
                body = df.iloc[i + 1:].copy()
                body.columns = hdr
                body = body[body["Specimen"].notna()]
                if sh.lower().startswith("summary"):
                    summ = body
                elif "calc" in sh.lower():
                    calc = body
                    widths = [c for c in hdr if re.match(r"width \d", c.lower())]
                    thick = [c for c in hdr if re.match(r"thickness \d", c.lower())]
                    calc_info = (calc, widths, thick)
                break
    if summ is None:
        raise ValueError("No Summary sheet with 'Specimen' and 'Peak load' columns found")
    pk = next(c for c in summ.columns if c.lower().startswith("peak load"))
    disp = next((c for c in summ.columns if c.lower().startswith("displacement at peak")), None)
    src = next((c for c in summ.columns if "source" in c.lower()), None)
    rows = []
    for _, r in summ.iterrows():
        meta = infer_metadata(str(r[src])) if src else {}
        rows.append({
            "specimen": str(r["Specimen"]),
            "coating": meta.get("coating") or "",
            "ageing_h": meta.get("ageing_h"),
            "peak_load_N": float(r[pk]),
            "disp_at_peak_mm": float(r[disp]) if disp else np.nan,
            "source": str(r[src]) if src else "",
        })
    tab = pd.DataFrame(rows)
    for i in range(1, 6):
        tab[f"width_{i}_mm"] = np.nan
        tab[f"thickness_{i}_mm"] = np.nan
    if calc_info is not None:
        calc, widths, thick = calc_info
        calc = calc.set_index(calc["Specimen"].astype(str))
        for i, c in enumerate(widths[:5], 1):
            tab[f"width_{i}_mm"] = pd.to_numeric(tab["specimen"].map(calc[c]), errors="coerce")
        for i, c in enumerate(thick[:5], 1):
            tab[f"thickness_{i}_mm"] = pd.to_numeric(tab["specimen"].map(calc[c]), errors="coerce")
    curves = {}
    for sh in xl.sheet_names:
        if sh in tab["specimen"].tolist():
            c = xl.parse(sh, usecols=[0, 1, 2])
            c.columns = ["disp_mm", "load_N", "time_s"]
            curves[sh] = c.apply(pd.to_numeric, errors="coerce").dropna()
    return tab, curves


def compute_table(tab: pd.DataFrame, test: str, span_mm=None, config="3-point",
                  curves=None) -> pd.DataFrame:
    """Add mean dimensions and the strength (and modulus for flexure) per specimen."""
    t = tab.copy()
    wcols = [c for c in t.columns if re.match(r"width_\d+_mm", c)]
    hcols = [c for c in t.columns if re.match(r"thickness_\d+_mm", c)]
    t["width_mm"] = t[wcols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    t["thickness_mm"] = t[hcols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    t["dims_complete"] = t[wcols + hcols].notna().all(axis=1)
    if test == "ILSS":
        t["strength_MPa"] = ilss(t["peak_load_N"], t["width_mm"], t["thickness_mm"])
        t["span_to_thickness"] = (span_mm / t["thickness_mm"]) if span_mm else np.nan
    else:
        L = t["span_mm"] if "span_mm" in t and t["span_mm"].notna().any() else span_mm
        t["span_used_mm"] = L
        t["strength_MPa"] = flexural_strength(t["peak_load_N"], L, t["width_mm"],
                                              t["thickness_mm"], config)
        t["strain_at_peak"] = strain_at_break(t["disp_at_peak_mm"], L, t["thickness_mm"], config)
        if curves:
            mods = []
            for _, r in t.iterrows():
                c = curves.get(r["specimen"])
                ok = c is not None and np.isfinite(r["width_mm"]) and np.isfinite(r["thickness_mm"])
                mods.append(chord_modulus(c, r["span_used_mm"], r["width_mm"],
                                          r["thickness_mm"], config) / 1000.0 if ok else np.nan)
            t["chord_modulus_GPa"] = mods
    return t


def group_stats(t: pd.DataFrame, value: str) -> pd.DataFrame:
    g = (t.dropna(subset=[value]).groupby(["coating", "ageing_h"])[value]
         .agg(n="count", mean="mean", sd="std").reset_index())
    g["cv_pct"] = 100 * g["sd"] / g["mean"]
    base = g[g["ageing_h"] == 0].set_index("coating")["mean"]
    g["retention_pct"] = 100 * g["mean"] / g["coating"].map(base)
    return g
