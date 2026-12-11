"""Low-velocity impact (ASTM D7136) processing: force-time traces and strain gauges."""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

CE_J_PER_MM = 6.7  # ASTM D7136 ratio of impact energy to specimen thickness


def astm_d7136_energy(thickness_mm: float, ce: float = CE_J_PER_MM,
                      levels=(25, 50, 75, 100)) -> pd.DataFrame:
    e100 = ce * thickness_mm
    return pd.DataFrame({"energy_pct": list(levels),
                         "energy_J": [round(e100 * p / 100.0, 3) for p in levels]})


# --------------------------------------------------------------------------- metadata
def infer_metadata(name: str) -> dict:
    """Guess coating / ageing / energy level from a file name or path.

    Handles e.g. '75 percent Impact Energy 2000h Coated.csv', '3000 hr C-75%.csv',
    '.../ILSS TEST/2000hr Uncoated/Sample 1.txt', '0 hr UC-25 percent.XLS'.
    """
    s = name.replace("\\", "/")
    out = {"coating": None, "ageing_h": None, "energy_pct": None}
    low = s.lower()
    if re.search(r"\buncoated\b|\bunoated\b|(?<![a-z])uc(?![a-z])", low):
        out["coating"] = "UC"
    elif re.search(r"\bcoated\b|(?<![a-z])c(?=[-_ ]?\d)", low):
        out["coating"] = "C"
    m = re.search(r"(\d{1,5})\s*-?\s*(?:h|hr|hrs|hour|hours)\b", low)
    if m:
        out["ageing_h"] = float(m.group(1))
    elif "control" in low or "controled" in low or "controlled" in low:
        out["ageing_h"] = 0.0
    m = re.search(r"(\d{2,3})\s*(?:%|percent|pct)", low)
    if m:
        out["energy_pct"] = float(m.group(1))
    return out


# --------------------------------------------------------------------------- force trace
def read_force_csv(file) -> pd.DataFrame:
    """Instron 9440 / Bluehill Impact raw export: header row + units row."""
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig", errors="replace")
    df = pd.read_csv(io.StringIO(raw), skiprows=[1], index_col=False)
    df.columns = [c.strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        lc = c.lower()
        if lc.startswith("time"):
            rename[c] = "time_ms"
        elif lc.startswith("force"):
            rename[c] = "force_N"
        elif "velocity" in lc:
            rename[c] = "velocity_m_s"
        elif "displacement" in lc:
            rename[c] = "disp_mm"
        elif "energy" in lc:
            rename[c] = "energy_J"
    df = df.rename(columns=rename)
    keep = [c for c in ["time_ms", "force_N", "velocity_m_s", "disp_mm", "energy_J"] if c in df]
    df = df[keep].apply(pd.to_numeric, errors="coerce")
    return df.dropna(subset=["time_ms", "force_N"]).reset_index(drop=True)


def impact_metrics(df: pd.DataFrame, end_frac: float = 0.01, end_abs_N: float = 20.0) -> dict:
    """Key quantities from one force trace.

    * Contact window = rows where the tester computed velocity (Bluehill starts the
      integration at contact). Falls back to force > threshold.
    * E_i  = maximum of the energy curve (energy delivered at maximum deflection).
    * E_abs = energy when the force first returns to ~0 after the peak (contact end).
      The value at the end of the record is also returned; they differ if the
      impactor rebounds onto the plate or the record is cut.
    """
    d = df.copy()
    if "disp_mm" in d and d["disp_mm"].notna().any():
        c = d[d["disp_mm"].notna()].copy()
    else:
        thr = max(end_abs_N, end_frac * d["force_N"].max())
        i0 = int(np.argmax(d["force_N"].to_numpy() > thr))
        c = d.iloc[i0:].copy()
    f = c["force_N"].to_numpy()
    ip = int(np.argmax(f))
    fmax = float(f[ip])
    thr = max(end_abs_N, end_frac * fmax)
    after = np.where(f[ip:] <= thr)[0]
    iend = ip + int(after[0]) if after.size else len(f) - 1
    out = {
        "peak_force_N": fmax,
        "time_at_peak_ms": float(c["time_ms"].iloc[ip]),
        "contact_duration_ms": float(c["time_ms"].iloc[iend] - c["time_ms"].iloc[0]),
    }
    if "disp_mm" in c:
        dsp = c["disp_mm"].to_numpy()
        out["disp_at_peak_mm"] = float(dsp[ip])
        out["max_disp_mm"] = float(np.nanmax(dsp[: iend + 1]))
        out["disp_contact_end_mm"] = float(dsp[iend])
    if "energy_J" in c:
        e = c["energy_J"].to_numpy()
        out["incident_energy_J"] = float(np.nanmax(e))
        out["absorbed_energy_J"] = float(e[iend])
        out["energy_record_end_J"] = float(e[~np.isnan(e)][-1])
        out["absorption_ratio"] = out["absorbed_energy_J"] / out["incident_energy_J"]
    if "velocity_m_s" in c:
        out["impact_velocity_m_s"] = float(c["velocity_m_s"].iloc[0])
    # Damage-initiation estimate: first load drop > 5 % F_max before F_max, after a
    # 0.15 ms median filter, ignoring the inertial contact peak (force < 30 % F_max).
    if ip > 10:
        dt_ms = float(np.median(np.diff(c["time_ms"].to_numpy()))) or 1e-3
        win = max(5, int(round(0.15 / dt_ms)) | 1)
        fs = pd.Series(f[: ip + 1]).rolling(win, center=True, min_periods=1).median().to_numpy()
        run_max = np.maximum.accumulate(fs)
        drop = (run_max - fs) / fmax
        j = np.where((drop > 0.05) & (run_max > 0.3 * fmax))[0]
        out["first_load_drop_N"] = float(run_max[j[0]]) if j.size else np.nan
    out["contact_end_index"] = int(c.index[iend])
    return out


# --------------------------------------------------------------------------- strain gauges
STRAIN_INVALID = -999999.0  # catman writes -1 000 000 for overrange / invalid samples


def read_catman(file) -> tuple[pd.DataFrame, dict]:
    """HBM catman export (xls/xlsx, often saved with .XLS extension but xlsx inside).

    Returns (data, meta). data columns: time_s plus one column per strain channel.
    """
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    bio = io.BytesIO(raw)
    try:
        sheet = pd.read_excel(bio, header=None, engine="openpyxl")
    except Exception:  # noqa: BLE001 - genuine legacy BIFF .xls
        bio.seek(0)
        sheet = pd.read_excel(bio, header=None, engine="xlrd")
    names_row = None
    for i in range(min(10, len(sheet))):
        v = str(sheet.iat[i, 0])
        if v.strip().lower().startswith("time"):
            names_row = i
            break
    if names_row is None:
        raise ValueError("Could not find the channel-name row (starting with 'Time')")
    names = [str(x).strip() for x in sheet.iloc[names_row]]
    units = [str(x).strip() for x in sheet.iloc[names_row + 1]]
    rate = str(sheet.iat[names_row + 4, 0]) if len(sheet) > names_row + 4 else ""
    num = sheet.iloc[names_row + 2:].apply(pd.to_numeric, errors="coerce")
    first = num.iloc[:, 0].first_valid_index()
    num = num.loc[first:].dropna(subset=[num.columns[0]])
    data = pd.DataFrame({"time_s": num.iloc[:, 0].to_numpy()})
    meta = {"sample_rate": rate, "channels": []}
    for j in range(1, num.shape[1]):
        col = num.iloc[:, j].to_numpy(float)
        valid = col > STRAIN_INVALID
        if valid.sum() < 0.05 * len(col) or "m/m" not in units[j]:
            continue  # empty / unused / non-strain channel
        col = np.where(valid, col, np.nan)
        label = f"{names[j]} [{units[j]}]"
        data[label] = col
        meta["channels"].append({"name": label, "n_invalid": int((~valid).sum()),
                                 "first_invalid_s": float(data["time_s"][~valid].iloc[0])
                                 if (~valid).any() else None})
    m = re.search(r"\(([\d.]+)\s*Hz\)", rate)
    meta["fs_hz"] = float(m.group(1)) if m else (
        1.0 / np.median(np.diff(data["time_s"])) if len(data) > 2 else np.nan)
    return data, meta


def strain_summary(data: pd.DataFrame, fs_hz: float, pre_s: float = 1.0, post_s: float = 1.0):
    """Baseline-corrected peak and residual strain per channel.

    The impact event is located at the largest sample-to-sample jump across channels.
    Residual = mean of the last post_s seconds minus mean of the pre_s seconds before impact.
    """
    t = data["time_s"].to_numpy()
    ch = [c for c in data.columns if c != "time_s"]
    x = data[ch].to_numpy(float)
    jumps = np.nanmax(np.abs(np.diff(x, axis=0)), axis=1)
    i_imp = int(np.nanargmax(jumps)) + 1
    t_imp = t[i_imp]
    pre = (t >= t_imp - pre_s) & (t < t_imp - 1.5 / max(fs_hz, 1e-9))
    post = t >= t[-1] - post_s
    rows = []
    for j, c in enumerate(ch):
        base = np.nanmean(x[pre, j]) if pre.any() else 0.0
        y = x[:, j] - base
        win = (t >= t_imp - 0.05) & (t <= t_imp + 0.5)
        k = int(np.nanargmax(np.abs(np.where(win, y, 0))))
        rows.append({"channel": c, "baseline_ue": base, "peak_ue": y[k],
                     "time_of_peak_s": t[k],
                     "residual_ue": np.nanmean(y[post]) if np.isfinite(y[post]).any() else np.nan,
                     "lost_after_impact": bool(np.isnan(x[i_imp:, j]).mean() > 0.5)})
    return pd.DataFrame(rows), t_imp


def sampling_warning(fs_hz: float, contact_ms: float = 6.0) -> str | None:
    """Explain when the logger is too slow for the impact event."""
    if not np.isfinite(fs_hz):
        return None
    pts = fs_hz * contact_ms / 1000.0
    if pts < 50:
        return (f"Logger rate {fs_hz:g} Hz gives only {pts:.2f} samples during a "
                f"~{contact_ms:g} ms impact contact. Peak strains in this file are NOT the true "
                "dynamic peaks (aliased and filtered). Only the residual (post-impact) strain "
                "is reliable. For dynamic strain use >= 50-100 kHz with the low-pass filter "
                "off or set above ~5 kHz.")
    return None
