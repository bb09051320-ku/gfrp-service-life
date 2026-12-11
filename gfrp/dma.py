"""DMA (TA Instruments TRIOS text export) parsing, cleaning and Tg determination.

Tg definitions reported (ASTM D7028 / ISO 6721-11 conventions):
  * E' onset  - intersection of the tangent to the glassy plateau with the tangent at
                the inflection point (steepest fall) of E'.
  * E'' peak  - temperature of the loss-modulus maximum.
  * tan d peak - temperature of the tan delta maximum.
These usually rank E' onset < E'' peak < tan d peak; always state which one you quote.

Cleaning:
  1. Rows with E'' <= 0 or tan d <= 0 are removed. A negative phase angle is physically
     impossible for a passive material; it comes from clamp seating / thermal lag /
     phase calibration at the start of the ramp. E' in those rows is also unreliable.
  2. Hampel filter (rolling median +/- k * 1.4826 MAD) flags spikes; flagged points are
     removed, not replaced, so no data are invented.
  3. Savitzky-Golay smoothing is used only to locate peaks / tangents. Raw points are
     always shown alongside.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

COLMAP = {
    "storage modulus": "E_storage",
    "loss modulus": "E_loss",
    "tan(delta)": "tan_delta",
    "temperature": "temp_c",
    "angular frequency": "omega_rad_s",
    "oscillation force": "force_N",
    "step time": "time_s",
    "raw phase": "phase_deg",
    "oscillation displacement": "disp_um",
}


def read_trios_txt(file) -> tuple[pd.DataFrame, dict]:
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig", errors="replace")
    lines = raw.splitlines()
    meta, hdr = {}, None
    for i, ln in enumerate(lines):
        parts = ln.split("\t")
        if parts and parts[0].strip().lower() == "storage modulus":
            hdr = i
            break
        if len(parts) >= 2 and parts[0].strip():
            meta[parts[0].strip()] = parts[1].strip()
    if hdr is None:
        raise ValueError("Could not find the 'Storage modulus' header row")
    names = [p.strip() for p in lines[hdr].split("\t")]
    units = [p.strip() for p in lines[hdr + 1].split("\t")]
    body = "\n".join(lines[hdr + 2:])
    df = pd.read_csv(io.StringIO(body), sep="\t", header=None, names=names,
                     engine="python", on_bad_lines="skip")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    df = df.rename(columns={c: COLMAP.get(c.lower(), c) for c in df.columns})
    scale = {"Pa": 1e-6, "kPa": 1e-3, "MPa": 1.0, "GPa": 1e3}
    for name, unit in zip(names, units):
        col = COLMAP.get(name.lower())
        if col in ("E_storage", "E_loss") and unit in scale:
            df[col] = df[col] * scale[unit]  # -> MPa
    meta["units_converted_to"] = "MPa"
    return df.dropna(subset=["temp_c"]).reset_index(drop=True), meta


def hampel_mask(x, window=7, n_sigma=3.0):
    s = pd.Series(np.asarray(x, float))
    med = s.rolling(window, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=1).median() * 1.4826
    return ((s - med).abs() > n_sigma * mad.replace(0, np.nan)).fillna(False).to_numpy()


def clean(df: pd.DataFrame, window=7, n_sigma=3.0):
    d = df.sort_values("temp_c").reset_index(drop=True).copy()
    neg = (d["E_loss"] <= 0) | (d["tan_delta"] <= 0)
    spikes = np.zeros(len(d), bool)
    good = d[~neg]
    for col in ("E_storage", "E_loss", "tan_delta"):
        m = hampel_mask(good[col], window, n_sigma)
        spikes[good.index[m]] = True
    d["flag"] = np.where(neg, "negative E''/tan d", np.where(spikes, "spike", "ok"))
    report = {
        "n_total": len(d), "n_negative": int(neg.sum()), "n_spikes": int(spikes.sum()),
        "negative_range_c": (float(d.loc[neg, "temp_c"].min()), float(d.loc[neg, "temp_c"].max()))
        if neg.any() else None,
    }
    return d, report


def _smooth(y, frac=0.06, poly=2):
    n = len(y)
    w = max(poly + 3, int(n * frac) | 1)
    if w >= n:
        w = n - 1 if (n - 1) % 2 == 1 else n - 2
    return savgol_filter(y, w, poly) if w > poly else np.asarray(y)


def tg_analysis(d: pd.DataFrame, search=(None, None), glassy=None, smooth_frac=0.06):
    """Return dict with Tg values and the construction lines for plotting."""
    ok = d[d["flag"] == "ok"].reset_index(drop=True)
    lo = search[0] if search[0] is not None else ok["temp_c"].min()
    hi = search[1] if search[1] is not None else ok["temp_c"].max()
    w = ok[(ok["temp_c"] >= lo) & (ok["temp_c"] <= hi)].reset_index(drop=True)
    T = w["temp_c"].to_numpy()
    e1 = _smooth(w["E_storage"].to_numpy(), smooth_frac)
    e2 = _smooth(w["E_loss"].to_numpy(), smooth_frac)
    td = _smooth(w["tan_delta"].to_numpy(), smooth_frac)
    res = {"T": T, "E_storage_s": e1, "E_loss_s": e2, "tan_delta_s": td}

    i2, itd = int(np.argmax(e2)), int(np.argmax(td))
    res["tg_loss_peak"] = float(T[i2])
    res["tg_tan_peak"] = float(T[itd])
    res["tan_delta_max"] = float(td[itd])
    # Secondary relaxations: other prominent peaks in tan delta
    pk, props = find_peaks(td, prominence=0.1 * (td.max() - td.min()))
    res["tan_delta_peaks"] = [(float(T[p]), float(td[p])) for p in pk]
    pk2, _ = find_peaks(e2, prominence=0.1 * (e2.max() - e2.min()))
    res["loss_peaks"] = [(float(T[p]), float(e2[p])) for p in pk2]

    # E' onset: tangent at steepest descent (searched below the tan d peak) vs glassy tangent
    dE = np.gradient(e1, T)
    mask = T <= T[itd]
    j = int(np.argmin(np.where(mask, dE, np.inf)))
    t_inf, e_inf, s_inf = T[j], e1[j], dE[j]
    if glassy is None:
        glassy = (max(T.min(), t_inf - 60.0), t_inf - 25.0)
    g = (T >= glassy[0]) & (T <= glassy[1])
    if g.sum() >= 3 and s_inf < 0:
        sg, ig = np.polyfit(T[g], w["E_storage"].to_numpy()[g], 1)
        tg_on = (e_inf - s_inf * t_inf - ig) / (sg - s_inf)
        res["tg_storage_onset"] = float(tg_on)
        res["glassy_line"] = (sg, ig, glassy)
        res["inflection"] = (float(t_inf), float(e_inf), float(s_inf))
    else:
        res["tg_storage_onset"] = np.nan
    return res


def modulus_at(d: pd.DataFrame, temps=(30, 40, 60)):
    ok = d[d["flag"] == "ok"].sort_values("temp_c")
    return {t: float(np.interp(t, ok["temp_c"], ok["E_storage"])) for t in temps
            if ok["temp_c"].min() <= t <= ok["temp_c"].max()}
