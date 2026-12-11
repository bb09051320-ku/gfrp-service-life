"""Robust loading of uploaded impact files: detects what a file is before parsing it."""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from . import impact

REQUIRED = ["coating", "ageing_h", "energy_pct"]
ALIASES = {
    "specimen": ["specimen", "specimen_id", "sample", "id", "specimen key", "name"],
    "coating": ["coating", "coat", "coating code", "condition"],
    "ageing_h": ["ageing_h", "ageing", "aging", "aging_h", "ageing (h)", "aging (h)", "time_h",
                 "exposure_h", "hours", "ageing time", "ageing\n(h)"],
    "energy_pct": ["energy_pct", "energy (%)", "energy %", "impact energy (%)", "energy level",
                   "impact\nenergy (%)", "energy"],
    "peak_force_N": ["peak_force_n", "peak force", "fmax", "f_max", "peak force (n)", "max force"],
    "disp_at_peak_mm": ["disp_at_peak_mm", "displacement at peak", "disp. at f_max (mm)"],
    "max_disp_mm": ["max_disp_mm", "max displacement", "true max disp. (mm)"],
    "incident_energy_J": ["incident_energy_j", "incident energy", "e_i", "peak energy"],
    "absorbed_energy_J": ["absorbed_energy_j", "absorbed energy", "e_abs", "e_a"],
    "thickness_mm": ["thickness_mm", "thickness", "t_mm", "measured thickness (mm)"],
    "coating_dft_mm": ["coating_dft_mm", "coating thickness", "dft_mm", "dft"],
}


class LoadError(ValueError):
    """Message is written for the user."""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lookup = {_norm(a): k for k, al in ALIASES.items() for a in al}
    df = df.rename(columns={c: lookup.get(_norm(c), c) for c in df.columns})
    if "coating" in df:
        c = df["coating"].astype(str).str.strip().str.lower()
        df["coating"] = c.map(lambda v: "UC" if v.startswith(("uc", "uncoat", "unco"))
                              else ("C" if v.startswith(("c", "coat")) else v.upper()))
    for col in df.columns:
        if col not in ("specimen", "coating", "source_file"):
            conv = pd.to_numeric(df[col], errors="coerce")
            if conv.notna().sum() >= max(1, 0.5 * df[col].notna().sum()):
                df[col] = conv
    if "specimen" not in df:
        df.insert(0, "specimen", [f"S{i + 1}" for i in range(len(df))])
    if "energy_pct" in df and df["energy_pct"].dropna().between(0, 1.0001).all():
        df["energy_pct"] = df["energy_pct"] * 100  # given as fraction
    return df


def sniff_kind(name: str, raw: bytes) -> str:
    """'force_trace' | 'catman' | 'table'."""
    ext = Path(name).suffix.lower()
    if ext in (".xls", ".xlsx"):
        try:
            head = pd.read_excel(io.BytesIO(raw), header=None, nrows=3, engine="openpyxl")
            if str(head.iat[0, 0]).lower().startswith("file comment") or \
                    str(head.iat[1, 0]).lower().startswith("time"):
                return "catman"
            if "peak load" in str(head.iat[0, 0]).lower() or "daq" in str(head.iat[0, 0]).lower():
                return "daq"
        except Exception:  # noqa: BLE001
            pass
        return "table"
    text = raw[:4000].decode("utf-8-sig", errors="replace").lower()
    first = text.splitlines()[0] if text else ""
    if "force" in first and "time" in first:
        return "force_trace"
    if "storage modulus" in text or "tan(delta)" in text:
        return "dma"
    return "table"


def read_table(name: str, raw: bytes) -> pd.DataFrame:
    ext = Path(name).suffix.lower()
    if ext in (".xls", ".xlsx"):
        df = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
    else:
        text = raw.decode("utf-8-sig", errors="replace")
        try:
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception as e:  # noqa: BLE001
            raise LoadError(f"{name}: could not read it as a table ({e}).") from e
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df = standardise_columns(df)
    missing = [c for c in REQUIRED + ["peak_force_N"] if c not in df]
    if missing:
        raise LoadError(f"{name}: missing column(s) {', '.join(missing)}. Found: "
                        f"{', '.join(map(str, list(df.columns)[:8]))}{' …' if df.shape[1] > 8 else ''}.")
    return df


def load_impact_uploads(files) -> tuple[pd.DataFrame | None, dict, list[str]]:
    """Returns (specimen table, raw traces by name, list of user messages)."""
    tables, recs, traces, msgs = [], [], {}, []
    for f in files:
        raw = f.getvalue() if hasattr(f, "getvalue") else f.read()
        kind = sniff_kind(f.name, raw)
        try:
            if kind == "catman":
                msgs.append(f"{f.name} is a strain-gauge (catman) file: upload it in the "
                            "Strain gauges section below.")
            elif kind == "daq":
                msgs.append(f"{f.name} looks like an ILSS / flexural Instron DAQ workbook: "
                            "upload it in the ILSS or Flexural tab.")
            elif kind == "dma":
                msgs.append(f"{f.name} is a DMA export: upload it in the DMA tab.")
            elif kind == "force_trace":
                tr = impact.read_force_csv(io.BytesIO(raw))
                m = impact.impact_metrics(tr)
                meta = impact.infer_metadata(f.name)
                traces[f.name] = tr
                recs.append({"specimen": Path(f.name).stem, **meta,
                             **{k: v for k, v in m.items() if k != "contact_end_index"},
                             "thickness_mm": None, "coating_dft_mm": 0.0, "source_file": f.name})
                if None in meta.values():
                    msgs.append(f"{f.name}: coating / ageing / energy could not all be read from "
                                "the file name. Fill them in the table.")
            else:
                tables.append(read_table(f.name, raw))
        except LoadError as e:
            msgs.append(str(e))
        except Exception as e:  # noqa: BLE001
            msgs.append(f"{f.name}: could not be read ({type(e).__name__}: {e}).")
    parts = tables + ([pd.DataFrame(recs)] if recs else [])
    df = pd.concat(parts, ignore_index=True) if parts else None
    return df, traces, msgs
