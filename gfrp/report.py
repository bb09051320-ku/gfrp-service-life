"""Downloadable reports: one Excel workbook with every table, and a self-contained HTML."""
from __future__ import annotations

import datetime as dt
import html
import io

import pandas as pd


def excel_report(sheets: dict[str, pd.DataFrame], notes: dict[str, str] | None = None) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as xw:
        info = pd.DataFrame(
            [("Generated", dt.datetime.now().strftime("%Y-%m-%d %H:%M"))]
            + list((notes or {}).items()), columns=["Item", "Value"])
        info.to_excel(xw, sheet_name="README", index=False)
        xw.sheets["README"].set_column(0, 0, 38)
        xw.sheets["README"].set_column(1, 1, 120)
        for name, df in sheets.items():
            if df is None or len(df) == 0:
                continue
            safe = name[:31].replace("/", "-")
            df.to_excel(xw, sheet_name=safe, index=False)
            ws = xw.sheets[safe]
            for j, c in enumerate(df.columns):
                ws.set_column(j, j, max(10, min(45, len(str(c)) + 2)))
            ws.freeze_panes(1, 0)
    return bio.getvalue()


def html_report(title: str, sections: list[tuple[str, str, list]]) -> bytes:
    """sections: (heading, paragraph_html, [plotly figures or DataFrames])."""
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>",
             "<style>body{font-family:system-ui,Segoe UI,Arial;max-width:1100px;margin:auto;"
             "padding:24px;color:#191919}table{border-collapse:collapse;font-size:13px;margin:8px 0}"
             "td,th{border:1px solid #ddd;padding:4px 8px;text-align:right}th{background:#f6f6f6}"
             "h2{border-bottom:2px solid #257de0;padding-bottom:4px}.note{color:#666}</style>"
             "</head><body>",
             f"<h1>{html.escape(title)}</h1><p class='note'>Generated "
             f"{dt.datetime.now():%Y-%m-%d %H:%M}</p>"]
    first_fig = True
    for head, para, items in sections:
        parts.append(f"<h2>{html.escape(head)}</h2><p>{para}</p>")
        for it in items:
            if isinstance(it, pd.DataFrame):
                parts.append(it.to_html(index=False, float_format=lambda v: f"{v:.4g}",
                                        na_rep="-"))
            elif hasattr(it, "to_html"):
                parts.append(it.to_html(full_html=False,
                                        include_plotlyjs=True if first_fig else False))
                first_fig = False
    parts.append("</body></html>")
    return "\n".join(parts).encode("utf-8")
