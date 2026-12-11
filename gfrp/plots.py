"""Plotly figures. Colour follows the entity: Uncoated = blue, Coated = orange,
everywhere. Energy level is encoded by marker symbol, never by a second colour scale."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

COAT_COLOR = {"UC": "#257de0", "C": "#f47230"}
COAT_NAME = {"UC": "Uncoated", "C": "Coated"}
ENERGY_SYMBOL = {25: "circle", 50: "square", 75: "diamond", 100: "triangle-up", 0: "circle"}
GREY = "#666666"


def _layout(fig, title, x, y, **kw):
    fig.update_layout(title=title, template="plotly_white", hovermode="closest",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=80, b=60), title_font_size=15,
                      xaxis_title=x, yaxis_title=y, **kw)
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee")
    fig.update_yaxes(showgrid=True, gridcolor="#eeeeee")
    return fig


def retention_plot(fits_by_coat: dict, basis: str, thr: float, t_max_h: float,
                   af: float | None = None):
    """Measured retention (points) and fitted curve per coating for one basis."""
    fig = go.Figure()
    t = np.linspace(0, t_max_h, 300)
    for coat, fr in fits_by_coat.items():
        if fr is None:
            continue
        col = COAT_COLOR.get(coat, GREY)
        d = fr.data
        for e, sub in d.groupby("energy_pct"):
            fig.add_trace(go.Scatter(
                x=sub["t_h"], y=sub["retention"], mode="markers",
                marker=dict(color=col, size=10, symbol=ENERGY_SYMBOL.get(int(e), "circle"),
                            line=dict(color="white", width=2)),
                name=f"{COAT_NAME.get(coat, coat)} {e:g}% (measured)",
                customdata=sub[["specimen"]],
                hovertemplate="%{customdata[0]}<br>t = %{x:.0f} h<br>R = %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=t, y=fr.curve(t), mode="lines", line=dict(color=col, width=2),
                                 name=f"{COAT_NAME.get(coat, coat)} fit: {fr.model.label}",
                                 hovertemplate="t = %{x:.0f} h<br>R = %{y:.3f}<extra></extra>"))
    tested = max((fr.data["t_h"].max() for fr in fits_by_coat.values() if fr is not None),
                 default=0)
    fig.add_hline(y=thr, line=dict(color=GREY, dash="dash", width=1),
                  annotation_text=f"threshold {thr:.0%}", annotation_position="bottom left")
    fig.add_vrect(x0=tested, x1=t_max_h, fillcolor="#f2f2f2", line_width=0, layer="below",
                  annotation_text="extrapolation", annotation_position="top left")
    xt = "Chamber time at 60 °C / 98 %RH (h)"
    if af:
        xt += f"   [1000 h ≈ {1000 * af / 8766:.2f} service years]"
    return _layout(fig, f"Retention vs chamber time — {basis}", xt, "Retention R = P / P0")


def life_bar(df, value="years", lo="mc_p5", hi="mc_p95", cap=1000):
    fig = go.Figure()
    for coat in ["UC", "C"]:
        sub = df[df["coating"] == coat]
        if sub.empty:
            continue
        y = np.minimum(sub[value].to_numpy(float), cap)
        err_lo = np.clip(y - np.minimum(sub[lo].to_numpy(float), cap), 0, None)
        err_hi = np.clip(np.minimum(sub[hi].to_numpy(float), cap) - y, 0, None)
        fig.add_trace(go.Bar(
            x=sub["basis"] + "<br>" + sub["status"].str.split(" ").str[0], y=y,
            name=COAT_NAME[coat], marker_color=COAT_COLOR[coat],
            error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo,
                         color=GREY, thickness=1.5),
            hovertemplate="%{x}<br>%{y:.1f} years<extra>" + COAT_NAME[coat] + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    fig.update_yaxes(type="log", range=[0, np.log10(cap)])
    return _layout(fig, "Predicted service life — bars: central Ea; whiskers: Monte-Carlo 5–95 % "
                        f"(a whisker at {cap} yr means the upper bound is unbounded)", "",
                   "Service years (log scale)")


def temperature_plot(df, t_eff=None, label="Air temperature (2 m)"):
    fig = go.Figure(go.Scattergl(x=df["time"], y=df["temperature_c"], mode="lines",
                                 line=dict(color="#257de0", width=1), name=label))
    if t_eff is not None:
        fig.add_hline(y=t_eff, line=dict(color="#f47230", dash="dash"),
                      annotation_text=f"Arrhenius-effective {t_eff:.1f} °C")
    return _layout(fig, "Hourly temperature history", "", "°C")


def bar_stats(g, title, ylab):
    fig = go.Figure()
    for coat in ["UC", "C"]:
        sub = g[g["coating"] == coat]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(x=sub["ageing_h"].astype(int).astype(str) + " h", y=sub["mean"],
                             error_y=dict(type="data", array=sub["sd"].fillna(0), color=GREY),
                             name=COAT_NAME[coat], marker_color=COAT_COLOR[coat],
                             customdata=sub[["n", "retention_pct"]],
                             hovertemplate="%{x}: %{y:.2f}<br>n = %{customdata[0]}"
                                           "<br>retention %{customdata[1]:.1f} %<extra></extra>"))
    fig.update_layout(barmode="group")
    return _layout(fig, title, "Ageing time", ylab)


def force_trace(df, metrics=None, title="Force trace"):
    fig = go.Figure()
    c = df[df["disp_mm"].notna()] if "disp_mm" in df else df
    fig.add_trace(go.Scattergl(x=c["disp_mm"] if "disp_mm" in c else c["time_ms"],
                               y=c["force_N"], mode="lines", line=dict(color="#257de0", width=2),
                               name="Force"))
    return _layout(fig, title, "Displacement (mm)" if "disp_mm" in c else "Time (ms)", "Force (N)")
