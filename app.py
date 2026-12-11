"""GFRP durability and service-life web app (Streamlit).

Run:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gfrp import arrhenius as ar
from gfrp import climate, dma, impact, mechanical
from gfrp import degradation as dg
from gfrp import plots, report

APP_DIR = Path(__file__).parent
EXAMPLE = APP_DIR / "data" / "example_impact_flat.csv"
COAT = {"UC": "Uncoated", "C": "Coated"}

st.set_page_config(page_title="GFRP Service Life", layout="wide", page_icon="🧪")
ss = st.session_state


@st.cache_data(ttl=86400, show_spinner=False)
def cached_search(q):
    return climate.search_locations(q)


@st.cache_data(ttl=86400, show_spinner="Downloading hourly temperature…")
def cached_hourly(lat, lon, start, end):
    return climate.fetch_hourly(lat, lon, start, end)


def fmt_years(y):
    if y is None or not np.isfinite(y) or y > 1e4:
        return "not reached (no degradation shown)"
    return f"{y:,.1f}"


# =========================================================================== sidebar
with st.sidebar:
    st.header("Test programme")
    t_chamber = st.number_input("Chamber temperature (°C)", value=60.0, step=1.0)
    rh_chamber = st.number_input("Chamber RH (%)", value=98.0, step=1.0)
    t_nom = st.number_input("Nominal thickness t (mm)", value=5.2, step=0.1, format="%.2f")
    ce = st.number_input("ASTM D7136 C_E (J/mm)", value=6.7, step=0.1)
    e_tab = impact.astm_d7136_energy(t_nom, ce)
    st.caption(f"100 % energy = {ce:g} × {t_nom:g} = **{ce * t_nom:.2f} J**")
    st.dataframe(e_tab, hide_index=True, width="stretch")
    st.divider()
    st.caption("Specimen type")
    spec_type = st.selectbox("Geometry", ["Flat (cut from SHS)", "CHS", "SHS", "RHS"])

tabs = st.tabs(["Overview", "Impact data", "Service environment", "Service life",
                "ILSS", "Flexural", "DMA", "Report"])

# =========================================================================== overview
with tabs[0]:
    st.title("Durability-informed service life of coated and uncoated GFRP")
    st.markdown(f"""
**Workflow** (geometry: *{spec_type}*)

1. **Impact data**: load the specimen table or the raw Instron 9440 force exports
   (peak force, energies, displacements are recomputed from the trace).
2. **Service environment**: search any Australian location; the past year of hourly
   temperature is downloaded (Open-Meteo, ERA5) and converted to an
   **Arrhenius-effective temperature** for each activation energy.
3. **Service life**: retention vs chamber time is fitted per coating, per energy level
   and pooled; chamber hours are shifted to service years with
   **AF = exp[(Ea/R)(1/T_service − 1/T_chamber)]**; uncertainty is propagated by
   Monte Carlo over the fitted rate and Ea.
4. **ILSS / Flexural / DMA**: same table style, own formulas, retention vs ageing, Tg.
5. **Report**: one Excel workbook and one HTML report with every number and figure.

**What the data can and cannot tell you**

* Ageing at a single temperature cannot give Ea. Ea comes from the literature and every life
  is reported as a range over Ea.
* At 25 % and 50 % energy only 0 h coupons exist, so **no degradation rate can be measured there**.
  Lives at those levels are *inferred* by assuming the fractional loss per hour does not depend on
  impact energy. The app tests that assumption on the 75 / 100 % data and labels the result.
* A threshold crossing far beyond 4000 h is an extrapolation. The app shows the ratio and a
  one-sided 95 % lower bound; when the rate is not significantly above zero, the honest
  statement is "no degradation demonstrated", not a number of years.
""")

# =========================================================================== impact data
with tabs[1]:
    st.subheader("Impact specimen table")
    c1, c2 = st.columns([1, 1])
    with c1:
        if EXAMPLE.exists() and st.button("Load example data set"):
            ss["impact_df"] = pd.read_csv(EXAMPLE)
        up = st.file_uploader("…or upload a specimen table (CSV / XLSX)", type=["csv", "xlsx"],
                              key="imp_tab")
        if up is not None:
            ss["impact_df"] = (pd.read_csv(up) if up.name.lower().endswith(".csv")
                               else pd.read_excel(up))
        st.caption("Columns: specimen, coating (C/UC), ageing_h, energy_pct, peak_force_N, "
                   "disp_at_peak_mm, max_disp_mm, incident_energy_J, absorbed_energy_J, "
                   "thickness_mm, coating_dft_mm. Replicates: just add more rows.")
    with c2:
        raws = st.file_uploader("Raw Instron force exports (CSV, several at once)", type=["csv"],
                                accept_multiple_files=True, key="imp_raw")
        if raws:
            recs, traces = [], {}
            for f in raws:
                try:
                    tr = impact.read_force_csv(f)
                    m = impact.impact_metrics(tr)
                except Exception as e:  # noqa: BLE001
                    st.error(f"{f.name}: {e}")
                    continue
                meta = impact.infer_metadata(f.name)
                traces[f.name] = tr
                recs.append({"specimen": Path(f.name).stem, "coating": meta["coating"],
                             "ageing_h": meta["ageing_h"], "energy_pct": meta["energy_pct"],
                             **{k: v for k, v in m.items() if k != "contact_end_index"},
                             "thickness_mm": t_nom, "coating_dft_mm": 0.0,
                             "source_file": f.name})
            ss["raw_traces"] = traces
            if recs and st.button("Use these traces as the specimen table"):
                ss["impact_df"] = pd.DataFrame(recs)
            if recs:
                st.dataframe(pd.DataFrame(recs).round(3), hide_index=True)

    if "impact_df" in ss:
        st.markdown("**Edit metadata or values directly** (coating, ageing, energy are inferred "
                    "from file names where possible; check them).")
        ss["impact_df"] = st.data_editor(ss["impact_df"], num_rows="dynamic",
                                         width="stretch", key="imp_editor")
        d = ss["impact_df"]
        piv = d.pivot_table(index=["coating", "ageing_h"], columns="energy_pct",
                            values="specimen", aggfunc="count", fill_value=0)
        st.markdown("**Test matrix (number of specimens)**")
        st.dataframe(piv, width="stretch")
        if "peak_force_N" in d:
            fig = go.Figure()
            for coat, sub in d.groupby("coating"):
                fig.add_trace(go.Scatter(
                    x=sub["ageing_h"], y=sub["peak_force_N"], mode="markers",
                    marker=dict(color=plots.COAT_COLOR.get(coat, "#666"), size=11,
                                symbol=[plots.ENERGY_SYMBOL.get(int(e), "circle")
                                        for e in sub["energy_pct"]],
                                line=dict(color="white", width=2)),
                    name=COAT.get(coat, coat), customdata=sub[["specimen", "energy_pct"]],
                    hovertemplate="%{customdata[0]} (%{customdata[1]} %)<br>%{y:.0f} N<extra></extra>"))
            st.plotly_chart(plots._layout(fig, "Peak force vs ageing (symbol = energy level)",
                                          "Chamber hours", "F_max (N)"),
                            width="stretch")

    if ss.get("raw_traces"):
        name = st.selectbox("Inspect a force trace", list(ss["raw_traces"]))
        st.plotly_chart(plots.force_trace(ss["raw_traces"][name], title=name),
                        width="stretch")

    st.divider()
    st.subheader("Strain gauges (HBM catman export)")
    sg = st.file_uploader("catman .XLS/.XLSX file", type=["xls", "xlsx"], key="sg")
    if sg is not None:
        try:
            sdata, smeta = impact.read_catman(sg)
            chans = [c for c in sdata.columns if c != "time_s"]
            labels = ["Front longitudinal", "Front transverse", "Back longitudinal",
                      "Back transverse"]
            cols = st.columns(len(chans))
            mapping = {}
            for i, (c, col) in enumerate(zip(chans, cols)):
                mapping[c] = col.selectbox(c, labels + ["(ignore)"],
                                           index=i if i < 4 else 4, key=f"map{c}")
            warn = impact.sampling_warning(smeta["fs_hz"])
            if warn:
                st.warning(warn)
            for ch in smeta["channels"]:
                if ch["n_invalid"]:
                    st.info(f"{ch['name']} ({mapping[ch['name']]}): {ch['n_invalid']} invalid "
                            f"(overrange / open circuit) samples from t = {ch['first_invalid_s']:.2f} s. "
                            "The gauge most likely debonded or broke at impact.")
            summ, t_imp = impact.strain_summary(sdata, smeta["fs_hz"])
            summ.insert(1, "location", summ["channel"].map(mapping))
            ss["strain_summary"] = summ
            st.dataframe(summ.round(1), hide_index=True, width="stretch")
            fig = go.Figure()
            pal = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
            for i, c in enumerate(chans):
                if mapping[c] == "(ignore)":
                    continue
                fig.add_trace(go.Scattergl(x=sdata["time_s"], y=sdata[c], mode="lines",
                                           name=mapping[c], line=dict(width=2, color=pal[i % 4])))
            fig.add_vline(x=t_imp, line=dict(color="#666", dash="dot"))
            st.plotly_chart(plots._layout(fig, "Strain history", "Time (s)", "Strain (µm/m)"),
                            width="stretch")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the catman file: {e}")

# =========================================================================== environment
with tabs[2]:
    st.subheader("Activation energy (literature based, editable)")
    lib = pd.DataFrame([s.__dict__ for s in ar.EA_LIBRARY])
    with st.expander("Sources and how sure we are", expanded=False):
        st.dataframe(lib, hide_index=True, width="stretch")
    c1, c2, c3 = st.columns(3)
    ea_low = c1.number_input("Ea low (kJ/mol)", value=14.0, step=1.0)
    ea_mid = c2.number_input("Ea central (kJ/mol)", value=46.0, step=1.0)
    ea_high = c3.number_input("Ea high (kJ/mol)", value=70.0, step=1.0)
    ss["ea"] = (ea_low, ea_mid, ea_high)

    st.subheader("Service location and temperature")
    mode = st.radio("Temperature source", ["Search an Australian location (past-year weather)",
                                           "Constant temperature", "Upload hourly CSV"],
                    horizontal=True)
    temps = None
    if mode.startswith("Search"):
        c1, c2 = st.columns([2, 1])
        q = c1.text_input("Location", value=ss.get("loc_q", "Brisbane"))
        yrs = c2.selectbox("Years of history", [1, 2, 3, 5, 10], index=0)
        if q:
            try:
                loc_results = cached_search(q)
            except Exception as e:  # noqa: BLE001
                loc_results = []
                st.error(f"Location search failed ({e}). Check the internet connection or use "
                         "a constant temperature.")
            if loc_results:
                pick = st.selectbox("Pick the match", range(len(loc_results)),
                                    format_func=lambda i, r=loc_results: f"{r[i]['label']} "
                                    f"({r[i]['latitude']:.3f}, {r[i]['longitude']:.3f})")
                loc = loc_results[pick]
                start, end = climate.default_window(yrs)
                key = (loc["latitude"], loc["longitude"], start, end)
                if st.button("Fetch temperature history") or ss.get("wx_key") == key:
                    try:
                        if ss.get("wx_key") != key:
                            ss["wx"] = cached_hourly(loc["latitude"], loc["longitude"],
                                                     start, end)
                            ss["wx_key"] = key
                            ss["loc_label"] = loc["label"]
                        temps = ss["wx"]
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Weather download failed: {e}")
            elif q:
                st.info("No match. Try a nearby town or suburb name.")
    elif mode.startswith("Constant"):
        tc = st.number_input("Service temperature (°C)", value=25.0, step=0.5)
        temps = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=1, freq="h"),
                              "temperature_c": [tc], "rh_pct": [np.nan]})
        ss["loc_label"] = f"Constant {tc:g} °C"
    else:
        fu = st.file_uploader("CSV with columns time, temperature_c (and optional rh_pct)",
                              type=["csv"])
        if fu is not None:
            temps = pd.read_csv(fu, parse_dates=["time"])
            ss["loc_label"] = fu.name

    st.markdown("**Exposure corrections**")
    c1, c2, c3 = st.columns(3)
    dT = c1.number_input("Surface offset added to air temperature (°C)", value=0.0, step=1.0,
                         help="Sun-exposed members run hotter than 2 m air. 0 = air temperature.")
    peck_n = c2.number_input("Peck humidity exponent n (0 = off)", value=0.0, step=0.5,
                             help="Exploratory. 0 assumes service moisture as severe as the "
                                  "98 %RH chamber (conservative, right for wet/submerged members).")
    knock = c3.number_input("Extra knock-down on life (÷)", value=1.0, step=0.1, min_value=1.0,
                            help="UV, wet-dry cycling, abrasion, etc. not in the chamber.")

    if temps is not None and len(temps):
        tt = temps["temperature_c"] + dT
        rh_s = float(temps["rh_pct"].mean()) if temps["rh_pct"].notna().any() else rh_chamber
        hf = ar.humidity_factor(rh_chamber, rh_s, peck_n)
        rows = []
        for lab, ea in zip(["Low", "Central", "High"], ss["ea"]):
            te = ar.effective_temperature(tt, ea)
            af = float(ar.acceleration_factor(ea, te, t_chamber)) * hf
            rows.append({"Ea case": lab, "Ea (kJ/mol)": ea, "T_eff (°C)": te, "AF": af,
                         "Years per 1000 chamber h": 1000 * af / ar.HOURS_PER_YEAR / knock,
                         "4000 h test ≈ years": 4000 * af / ar.HOURS_PER_YEAR / knock})
        env = pd.DataFrame(rows)
        ss["env"] = env
        ss["env_settings"] = dict(temps=tt.to_numpy(), hf=hf, knock=knock, dT=dT,
                                  peck_n=peck_n, rh_s=rh_s)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Arithmetic mean", f"{tt.mean():.1f} °C")
        k2.metric("Effective T (central Ea)", f"{env.loc[1, 'T_eff (°C)']:.1f} °C")
        k3.metric("AF (central Ea)", f"{env.loc[1, 'AF']:.2f}")
        k4.metric("Mean RH", "-" if not np.isfinite(rh_s) else f"{rh_s:.0f} %")
        st.dataframe(env.round(3), hide_index=True, width="stretch")
        if len(temps) > 1:
            st.plotly_chart(plots.temperature_plot(temps.assign(temperature_c=tt),
                                                   env.loc[1, "T_eff (°C)"]),
                            width="stretch")
            mon = temps.set_index("time")["temperature_c"].resample("MS").mean() + dT
            ss["monthly"] = mon.rename("mean_temp_c").reset_index()
        st.caption("T_eff = (Ea/R) / −ln(mean exp(−Ea/RT_i)): the constant temperature that "
                   "causes the same Arrhenius damage as the real hourly history. It is above the "
                   "arithmetic mean and depends on Ea.")
    else:
        st.info("Choose a temperature source to compute the acceleration factor.")

# =========================================================================== service life
with tabs[3]:
    if "impact_df" not in ss or "env" not in ss:
        st.info("Load impact data (tab 2) and set the service environment (tab 3) first.")
    else:
        d = dg.derive_impact_properties(ss["impact_df"].copy())
        props = {k: v for k, v in dg.PROPERTIES.items() if k in d and v[2]}
        c1, c2, c3, c4 = st.columns(4)
        prop = c1.selectbox("Governing property", list(props), format_func=lambda k: props[k][0])
        model_key = c2.selectbox("Degradation model", ["linear", "exponential", "fickian",
                                                       "saturating", "auto"],
                                 format_func=lambda k: "Auto (AICc, conservative)" if k == "auto"
                                 else f"{dg.MODELS[k].label}: {dg.MODELS[k].equation}")
        baseline = c3.selectbox("Unaged baseline", ["free", "curve"],
                                format_func=lambda k: {"free": "Own 0 h coupon (fitted intercept)",
                                                       "curve": "Energy curve from all 0 h coupons"}[k])
        thr = c4.slider("Retention threshold", 0.50, 0.95, 0.80, 0.05)
        with st.expander("Normalisation (sensitivity; default off)"):
            n1, n2, n3 = st.columns(3)
            th_exp = n1.number_input("Thickness exponent n  (P × (t_nom/t)^n)", value=0.0,
                                     step=0.1, help="Theory for plate bending ~1.5 for force; "
                                     "Calibrate it from your own coupons before using it.")
            sub_coat = n2.checkbox("Subtract coating DFT from measured thickness", value=True)
            en_exp = n3.number_input("Energy exponent m  (P × (E_nom/E_i)^m)", value=0.0, step=0.1)
        spec = st.checkbox("Also show SPECULATIVE energy extrapolation of the rate to 25/50 %",
                           value=False)
        dn = dg.normalise(d, prop, t_nom=t_nom, thickness_exp=th_exp, subtract_coating=sub_coat,
                          energy_exp=en_exp, ce_j_per_mm=ce)
        env, es = ss["env"], ss["env_settings"]
        af_c = float(env.loc[1, "AF"])

        def af_of_ea(ea, _t=es["temps"], _hf=es["hf"]):
            ea = np.atleast_1d(ea)
            # T_eff depends on Ea; evaluate on a grid and interpolate for speed
            grid = np.linspace(ea.min(), ea.max(), 25) if ea.max() > ea.min() else ea[:1]
            afg = np.array([ar.history_acceleration_factor(_t, g, t_chamber) for g in grid])
            return np.interp(ea, grid, afg) * _hf

        all_rows, all_fits = [], {}
        for coat in [c for c in ["UC", "C"] if c in set(dn["coating"])]:
            try:
                rows, fits = dg.analyse_coating(
                    dn, coat, model_key=model_key, baseline=baseline, thr=thr, af_central=af_c,
                    af_of_ea=af_of_ea, ea_low=ss["ea"][0], ea_mode=ss["ea"][1],
                    ea_high=ss["ea"][2], knockdown=es["knock"],
                    speculative_energy_extrapolation=spec)
                all_rows += rows
                all_fits[coat] = fits
            except Exception as e:  # noqa: BLE001
                st.error(f"{COAT[coat]}: {e}")
        res = dg.rows_to_frame(all_rows)
        ss["life_table"] = res
        ss["life_settings"] = dict(property=props[prop][0], model=model_key, baseline=baseline,
                                   threshold=thr, thickness_exp=th_exp, energy_exp=en_exp,
                                   location=ss.get("loc_label", ""), Ea=ss["ea"],
                                   AF_central=af_c, knockdown=es["knock"])

        st.markdown(f"### Service life to {thr:.0%} retention of {props[prop][0]}")
        st.caption(f"Location: {ss.get('loc_label', '-')} · AF (central Ea) = {af_c:.2f} · "
                   f"Ea = {ss['ea'][0]:g} / {ss['ea'][1]:g} / {ss['ea'][2]:g} kJ/mol")
        show = res.copy()
        show["coating"] = show["coating"].map(COAT)
        nice = show[["coating", "basis", "status", "n_specimens", "n_aged", "model",
                     "k_per_1000h", "se_k", "p_degradation", "chamber_h", "extrapolation_ratio",
                     "years", "years_lower95", "mc_p5", "mc_p50", "mc_p95", "note"]]
        nice = nice.rename(columns={
            "k_per_1000h": "k (per 1000 h)", "se_k": "SE(k)",
            "p_degradation": "p (no degradation)", "chamber_h": "Chamber h to threshold",
            "extrapolation_ratio": "× tested time", "years": "Years (central Ea)",
            "years_lower95": "Years, 95 % lower bound (rate)", "mc_p5": "MC 5 %",
            "mc_p50": "MC median", "mc_p95": "MC 95 %"})
        for c in ["Years (central Ea)", "Years, 95 % lower bound (rate)", "MC 5 %", "MC median",
                  "MC 95 %", "Chamber h to threshold", "× tested time"]:
            nice[c] = nice[c].where(nice[c] < 1e6, np.inf)
        st.dataframe(nice.style.format(precision=3, na_rep="-"), hide_index=True,
                     width="stretch")
        st.plotly_chart(plots.life_bar(res[res["status"].str.startswith(("Measured", "Inferred"))]),
                        width="stretch")

        # ---- plain-language findings
        st.markdown("#### What this says")
        msgs = []
        for coat in all_fits:
            pf = all_fits[coat].get("Pooled")
            if pf is None:
                continue
            p = pf.p_degradation()
            yrs = pf.life_hours(thr) * af_c / ar.HOURS_PER_YEAR / es["knock"]
            if np.isfinite(p) and p > 0.05:
                msgs.append(f"**{COAT[coat]}**: the loss of {props[prop][0]} over "
                            f"{int(dn['ageing_h'].max())} h is **not statistically significant** "
                            f"(one-sided p = {p:.2f}). The central estimate of {fmt_years(yrs)} years "
                            "is a projection of a trend the data cannot yet confirm; quote the "
                            "lower bound and say degradation was not demonstrated.")
            else:
                msgs.append(f"**{COAT[coat]}**: significant degradation (p = {p:.3f}); "
                            f"pooled life {fmt_years(yrs)} years at central Ea.")
            ratio = pf.life_hours(thr) / max(dn["ageing_h"].max(), 1)
            if np.isfinite(ratio) and ratio > 5:
                msgs.append(f"{COAT[coat]}: the threshold is reached at {ratio:.1f}× the longest "
                            "test time, so the shape of the model (linear vs sqrt-t vs saturating) "
                            "controls the answer. Treat as speculative.")
        if "UC" in all_fits and "C" in all_fits and all_fits["UC"].get("Pooled") and \
                all_fits["C"].get("Pooled"):
            tval, pv = dg.compare_rates(all_fits["C"]["Pooled"], all_fits["UC"]["Pooled"])
            msgs.append(f"Coated vs uncoated degradation rate: t = {tval:.2f}, p = {pv:.2f}. "
                        + ("The coating effect on the rate is **not significant**."
                           if pv > 0.05 else "The rates differ significantly."))
        for coat in all_fits:
            aged = sorted(dn.loc[(dn.coating == coat) & (dn.ageing_h > 0), "energy_pct"].unique())
            if len(aged) >= 2 and model_key != "auto":
                it = dg.interaction_test(dn[dn.coating == coat], aged, model_key)
                msgs.append(f"{COAT[coat]} energy × ageing test (is the rate the same at "
                            f"{', '.join(f'{a:g}' for a in aged)} %?): F = {it['F']:.2f}, "
                            f"p = {it['p']:.2f}. "
                            + ("No evidence that energy changes the rate, so transferring the "
                               "pooled rate to 25/50 % is not contradicted (but it is not tested "
                               "either)." if it["p"] > 0.05 else
                               "The rate depends on energy: do NOT transfer it to 25/50 %."))
        for m in msgs:
            st.markdown("- " + m)

        # ---- per-basis fit plots
        st.markdown("#### Fits")
        bases = sorted({b for f in all_fits.values() for b in f})
        b = st.selectbox("Basis", bases, index=bases.index("Pooled") if "Pooled" in bases else 0)
        horizon = st.slider("Plot horizon (chamber h)", 4000, 100000, 40000, 2000)
        st.plotly_chart(plots.retention_plot({c: f.get(b) for c, f in all_fits.items()}, b, thr,
                                             horizon, af_c), width="stretch")

        with st.expander("Model comparison (AICc) for the pooled fits"):
            comp = []
            for coat in all_fits:
                pts, md, _ = dg.points_for(dn[dn.coating == coat],
                                           sorted(dn.loc[dn.coating == coat, "energy_pct"].unique()),
                                           baseline)
                _, fs = dg.select_model(pts, md, thr)
                for k, f in fs.items():
                    comp.append({"coating": COAT[coat], "model": f.model.label,
                                 "equation": f.model.equation, "k": f.k, "SE(k)": f.se_k,
                                 "R_inf": f.rinf, "n": f.n, "params": f.p, "AICc": f.aicc,
                                 "R²": f.r2, "chamber h": f.life_hours(thr),
                                 "years (central)": f.life_hours(thr) * af_c / 8766 / es["knock"]})
            comp = pd.DataFrame(comp)
            ss["model_comp"] = comp
            st.dataframe(comp.style.format(precision=4, na_rep="-"), hide_index=True,
                         width="stretch")
            st.caption("With 3 ageing times and one coupon per condition, AICc differences are "
                       "small; 'Auto' then picks the most conservative of the near-equivalent "
                       "models. The saturating model needs more ageing times to be identifiable.")

        with st.expander("Sensitivity: how much do the modelling choices move the answer?"):
            sens = []
            for n_ in [0.0, 0.4, 1.5]:
                for base_ in ["free", "curve"]:
                    dd = dg.normalise(d, prop, t_nom=t_nom, thickness_exp=n_,
                                      subtract_coating=sub_coat, energy_exp=en_exp, ce_j_per_mm=ce)
                    r = {"thickness exponent n": n_, "baseline": base_}
                    for coat in ["UC", "C"]:
                        dc = dd[dd.coating == coat]
                        if dc.empty:
                            continue
                        pts, md, _ = dg.points_for(dc, sorted(dc["energy_pct"].unique()), base_)
                        f = dg.fit(pts, "linear" if model_key == "auto" else model_key, md)
                        r[f"{COAT[coat]} years"] = f.life_hours(thr) * af_c / 8766 / es["knock"]
                        r[f"{COAT[coat]} p"] = f.p_degradation()
                    sens.append(r)
            sens = pd.DataFrame(sens)
            ss["sensitivity"] = sens
            st.dataframe(sens.style.format(precision=3, na_rep="-"), hide_index=True,
                         width="stretch")
            st.caption("If coated-vs-uncoated ranking flips between rows, the data do not "
                       "support a claim that the coating extends life.")


# =========================================================================== ILSS / flexural
def mech_tab(test: str):
    st.subheader(f"{test} — " + ("ASTM D2344 short-beam: F = 0.75 P / (b h)" if test == "ILSS"
                                 else "ASTM D7264 / D790: σ = 3PL / (2bh²) (3-pt)"))
    up = st.file_uploader("Instron DAQ summary workbook (xlsx) or a specimen CSV", key=f"{test}_up",
                          type=["xlsx", "csv"])
    key = f"{test}_tab"
    if up is not None and ss.get(f"{key}_name") != up.name:
        if up.name.lower().endswith(".csv"):
            ss[key], ss[f"{test}_curves"] = pd.read_csv(up), {}
        else:
            ss[key], ss[f"{test}_curves"] = mechanical.read_instron_daq_workbook(up)
        ss[f"{key}_name"] = up.name
    if key not in ss:
        st.info("Upload a file. Columns: specimen, coating, ageing_h, peak_load_N, "
                "disp_at_peak_mm, width_1..5_mm, thickness_1..5_mm.")
        return
    c1, c2 = st.columns(2)
    span = c1.number_input("Support span L (mm)", value=20.8 if test == "ILSS" else 166.4,
                           step=0.1, key=f"{test}_span",
                           help="D2344: span = 4 h. D7264: span-to-thickness 32:1.")
    config = "3-point"
    if test == "Flexural":
        config = c2.selectbox("Loading", ["3-point", "4-point (load span L/2)"])
        config = "3-point" if config.startswith("3") else "4-point"
    st.caption("Type the five width and five thickness readings per specimen. Coating and "
               "ageing are read from the source path where possible.")
    ss[key] = st.data_editor(ss[key], num_rows="dynamic", width="stretch",
                             key=f"{test}_ed")
    t = mechanical.compute_table(ss[key], test, span, config, ss.get(f"{test}_curves"))
    ss[f"{test}_result"] = t
    incomplete = int((~t["dims_complete"]).sum())
    if incomplete:
        st.warning(f"{incomplete} specimen(s) without complete dimensions: strength left blank.")
    cols = ["specimen", "coating", "ageing_h", "peak_load_N", "width_mm", "thickness_mm",
            "strength_MPa"] + [c for c in ["strain_at_peak", "chord_modulus_GPa",
                                           "span_to_thickness"] if c in t]
    st.dataframe(t[cols].round(4), hide_index=True, width="stretch")
    if t["strength_MPa"].notna().any():
        g = mechanical.group_stats(t, "strength_MPa")
        ss[f"{test}_stats"] = g
        st.dataframe(g.round(3), hide_index=True, width="stretch")
        st.plotly_chart(plots.bar_stats(g, f"{test} strength by ageing (mean ± SD)", "MPa"),
                        width="stretch")
        if "env" in ss and t["ageing_h"].nunique() >= 3:
            st.markdown("**Service life from strength retention** (same engine as impact)")
            thr = st.slider("Threshold", 0.5, 0.95, 0.8, 0.05, key=f"{test}_thr")
            mk = st.selectbox("Model", list(dg.MODELS), key=f"{test}_mk")
            env = ss["env"]
            for coat in sorted(t["coating"].dropna().unique()):
                sub = t[(t.coating == coat) & t["strength_MPa"].notna()]
                pts = pd.DataFrame({"t_h": sub["ageing_h"], "y": sub["strength_MPa"],
                                    "group": 0, "energy_pct": 0, "specimen": sub["specimen"]})
                if pts["t_h"].nunique() < 2:
                    continue
                f = dg.fit(pts, mk, "free")
                yrs = [f.life_hours(thr) * a / 8766 / ss["env_settings"]["knock"]
                       for a in env["AF"]]
                st.write(f"{COAT.get(coat, coat)}: k = {f.k:.4f} ± {f.se_k:.4f} per 1000 h, "
                         f"p(no degradation) = {f.p_degradation():.3f}; years (Ea low/central/high)"
                         f" = {', '.join(fmt_years(y) for y in yrs)}")


with tabs[4]:
    mech_tab("ILSS")
with tabs[5]:
    mech_tab("Flexural")

# =========================================================================== DMA
with tabs[6]:
    st.subheader("DMA: storage / loss modulus, tan δ and Tg")
    files = st.file_uploader("TRIOS text exports (several at once to overlay)", type=["txt"],
                             accept_multiple_files=True, key="dma_up")
    c1, c2, c3, c4 = st.columns(4)
    win = c1.number_input("Spike filter window (points)", value=7, step=2, min_value=3)
    nsig = c2.number_input("Spike threshold (× MAD)", value=3.5, step=0.5)
    s_lo = c3.number_input("Tg search from (°C)", value=60.0, step=5.0)
    s_hi = c4.number_input("Tg search to (°C)", value=200.0, step=5.0)
    tg_rows = []
    if files:
        figs = {"E_storage": go.Figure(), "E_loss": go.Figure(), "tan_delta": go.Figure()}
        pal = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"]
        for i, f in enumerate(files):
            try:
                raw, meta = dma.read_trios_txt(f)
                cl, rep = dma.clean(raw, int(win), nsig)
                tg = dma.tg_analysis(cl, (s_lo, s_hi))
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")
                continue
            meta_i = impact.infer_metadata(f.name)
            tg_rows.append({"sample": meta.get("Sample name", f.name),
                            "coating": meta_i["coating"], "ageing_h": meta_i["ageing_h"],
                            "Tg E' onset (°C)": tg["tg_storage_onset"],
                            "Tg E'' peak (°C)": tg["tg_loss_peak"],
                            "Tg tan δ peak (°C)": tg["tg_tan_peak"],
                            "tan δ max": tg["tan_delta_max"],
                            "other tan δ peaks (°C)": ", ".join(f"{p[0]:.0f}"
                                                                for p in tg["tan_delta_peaks"]
                                                                if abs(p[0] - tg["tg_tan_peak"]) > 5),
                            "E' at 30/40/60 °C (MPa)": ", ".join(
                                f"{v:.0f}" for v in dma.modulus_at(cl).values()),
                            "removed: negative": rep["n_negative"],
                            "removed: spikes": rep["n_spikes"]})
            col = pal[i % len(pal)]
            ok = cl[cl.flag == "ok"]
            bad = cl[cl.flag != "ok"]
            for k, fg in figs.items():
                fg.add_trace(go.Scatter(x=ok["temp_c"], y=ok[k], mode="markers",
                                        marker=dict(size=5, color=col, opacity=0.5),
                                        name=f"{f.name} data", legendgroup=f.name))
                fg.add_trace(go.Scatter(x=bad["temp_c"], y=bad[k], mode="markers",
                                        marker=dict(size=7, color="#999", symbol="x"),
                                        name=f"{f.name} removed", legendgroup=f.name,
                                        customdata=bad[["flag"]],
                                        hovertemplate="%{x} °C: %{customdata[0]}<extra></extra>"))
                fg.add_trace(go.Scatter(x=tg["T"], y=tg[f"{k}_s"], mode="lines",
                                        line=dict(color=col, width=2),
                                        name=f"{f.name} smoothed", legendgroup=f.name))
            if "glassy_line" in tg:
                sg, ig, gw = tg["glassy_line"]
                ti, ei, si = tg["inflection"]
                xx = np.linspace(gw[0], tg["tg_storage_onset"] + 10, 50)
                figs["E_storage"].add_trace(go.Scatter(x=xx, y=sg * xx + ig, mode="lines",
                                                       line=dict(color=col, dash="dot"),
                                                       showlegend=False))
                xx = np.linspace(tg["tg_storage_onset"] - 10, ti + 15, 50)
                figs["E_storage"].add_trace(go.Scatter(x=xx, y=ei + si * (xx - ti), mode="lines",
                                                       line=dict(color=col, dash="dot"),
                                                       showlegend=False))
            if rep["negative_range_c"]:
                st.caption(f"{f.name}: {rep['n_negative']} points with negative E''/tan δ removed "
                           f"(at {rep['negative_range_c'][0]:.0f}-{rep['negative_range_c'][1]:.0f} °C); "
                           f"{rep['n_spikes']} spikes removed.")
        tgdf = pd.DataFrame(tg_rows)
        ss["dma_tg"] = tgdf
        st.dataframe(tgdf.round(2), hide_index=True, width="stretch")
        for k, lab in [("E_storage", "Storage modulus E' (MPa)"),
                       ("E_loss", "Loss modulus E'' (MPa)"), ("tan_delta", "tan δ")]:
            st.plotly_chart(plots._layout(figs[k], lab, "Temperature (°C)", lab),
                            width="stretch")
        st.caption("Quote which Tg definition you use. The 60 °C chamber is far below Tg, so the "
                   "Arrhenius (not WLF) time shift is appropriate. A Tg drop with ageing indicates "
                   "plasticisation; check it is recovered after drying.")

# =========================================================================== report
with tabs[7]:
    st.subheader("Downloads")
    sheets = {
        "Impact_data": ss.get("impact_df"),
        "Service_life": ss.get("life_table"),
        "Model_comparison": ss.get("model_comp"),
        "Sensitivity": ss.get("sensitivity"),
        "Environment": ss.get("env"),
        "Monthly_temperature": ss.get("monthly"),
        "Strain_gauges": ss.get("strain_summary"),
        "ILSS": ss.get("ILSS_result"), "ILSS_stats": ss.get("ILSS_stats"),
        "Flexural": ss.get("Flexural_result"), "Flexural_stats": ss.get("Flexural_stats"),
        "DMA_Tg": ss.get("dma_tg"),
        "Ea_sources": pd.DataFrame([s.__dict__ for s in ar.EA_LIBRARY]),
    }
    notes = {k: str(v) for k, v in (ss.get("life_settings") or {}).items()}
    notes["Method"] = ("Retention fitted on individual specimens; service years = chamber hours "
                       "to threshold × AF / 8766; AF = exp[(Ea/R)(1/T_eff − 1/T_chamber)]; "
                       "Monte Carlo over k (t-distributed) and Ea (triangular low/central/high).")
    st.download_button("Excel workbook (all tables)", report.excel_report(sheets, notes),
                       file_name=f"GFRP_service_life_{dt.date.today()}.xlsx")
    if ss.get("life_table") is not None:
        secs = [("Settings", "<br>".join(f"<b>{k}</b>: {v}" for k, v in notes.items()), []),
                ("Service life", "Central Ea with Monte-Carlo 5-95 % band. 'Inferred' rows are "
                 "not measured: no aged coupons exist at that energy.",
                 [plots.life_bar(ss["life_table"]), ss["life_table"].round(4)])]
        if ss.get("env") is not None:
            secs.append(("Service environment", f"Location: {ss.get('loc_label', '-')}",
                         [ss["env"].round(3)]))
        if ss.get("dma_tg") is not None:
            secs.append(("DMA", "", [ss["dma_tg"]]))
        for test in ["ILSS", "Flexural"]:
            if ss.get(f"{test}_stats") is not None:
                secs.append((test, "", [ss[f"{test}_stats"].round(3)]))
        st.download_button("HTML report (figures + tables)",
                           report.html_report("GFRP durability and service life", secs),
                           file_name=f"GFRP_report_{dt.date.today()}.html", mime="text/html")
    else:
        st.info("Run the Service life tab to include predictions in the HTML report.")
