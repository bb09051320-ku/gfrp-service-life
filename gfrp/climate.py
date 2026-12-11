"""Location search and past-year temperature history (Open-Meteo, free, no API key).

* Geocoding: https://geocoding-api.open-meteo.com/v1/search
* Historical archive (ERA5 reanalysis based): https://archive-api.open-meteo.com/v1/archive

The archive lags real time by a few days, so the default window ends 7 days ago.
Air temperature at 2 m is NOT the laminate temperature: sun-exposed dark surfaces
can run 10-25 C hotter at midday and submerged members follow water temperature.
The app therefore offers a surface offset and a manual override.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import requests

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEOUT = 30


def search_locations(name: str, country_code: str = "AU", count: int = 10) -> list[dict]:
    if not name or len(name.strip()) < 2:
        return []
    params = {"name": name.strip(), "count": count, "language": "en", "format": "json"}
    if country_code:
        params["countryCode"] = country_code
    r = requests.get(GEOCODE_URL, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    out = []
    for item in r.json().get("results", []) or []:
        out.append({
            "name": item.get("name"),
            "admin1": item.get("admin1", ""),
            "country": item.get("country", ""),
            "latitude": item["latitude"],
            "longitude": item["longitude"],
            "elevation": item.get("elevation"),
            "label": ", ".join(x for x in [item.get("name"), item.get("admin1"),
                                           item.get("country_code")] if x),
        })
    return out


def default_window(years: int = 1, lag_days: int = 7) -> tuple[dt.date, dt.date]:
    end = dt.date.today() - dt.timedelta(days=lag_days)
    start = end - dt.timedelta(days=int(round(365.25 * years)) - 1)
    return start, end


def fetch_hourly(lat: float, lon: float, start: dt.date, end: dt.date,
                 timezone: str = "Australia/Sydney") -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": timezone,
    }
    r = requests.get(ARCHIVE_URL, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return parse_archive_json(r.json())


def parse_archive_json(js: dict) -> pd.DataFrame:
    h = js.get("hourly") or {}
    if "time" not in h:
        raise ValueError("Archive response has no hourly data")
    df = pd.DataFrame({
        "time": pd.to_datetime(h["time"]),
        "temperature_c": pd.to_numeric(h.get("temperature_2m"), errors="coerce"),
        "rh_pct": pd.to_numeric(h.get("relative_humidity_2m", [None] * len(h["time"])),
                                errors="coerce"),
    })
    return df.dropna(subset=["temperature_c"]).reset_index(drop=True)


def summarise(df: pd.DataFrame) -> dict:
    t = df["temperature_c"]
    monthly = df.set_index("time")["temperature_c"].resample("MS").mean()
    return {
        "n_hours": int(t.size),
        "start": df["time"].min(), "end": df["time"].max(),
        "mean_c": float(t.mean()), "min_c": float(t.min()), "max_c": float(t.max()),
        "p95_c": float(t.quantile(0.95)),
        "mean_rh": float(df["rh_pct"].mean()) if df["rh_pct"].notna().any() else float("nan"),
        "monthly": monthly,
    }
