# GFRP durability and service-life web app

Streamlit app for durability-informed service-life prediction of coated and uncoated pultruded GFRP
(Wagners CFT; flat coupons cut from SHS now, CHS / SHS / RHS later): hygrothermal ageing at
60 °C / 98 %RH, low-velocity impact (ASTM D7136, Instron 9440), ILSS, flexure and DMA.

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The browser opens at http://localhost:8501. Internet is needed only for the location search /
weather download (Open-Meteo, free, no key).

Tests: `pytest -q` (Arrhenius, MKT, time shift, model fitting, ILSS/flexural formulas).

## Tabs

| Tab | What it does |
|---|---|
| Impact data | Upload a specimen table or raw Instron force CSVs (metrics recomputed; coating / ageing / energy read from file names). Test matrix, peak force plot. Strain-gauge catman files: channel mapping (front/back × long./trans.), residual strain, sampling-rate check. |
| Service environment | Search any Australian location → hourly 2 m temperature and RH for the past 1–10 years → Arrhenius-effective temperature and AF for Ea low / central / high. Constant-temperature and CSV options; surface offset; optional Peck humidity term; knock-down factor. Ea sources table. |
| Service life | Per coating: 75 %, 100 % (measured), pooled (all data), 25 % / 50 % (inferred, labelled). Models: linear, exponential, √t, saturating, or Auto (AICc + conservative). Confidence bounds, Monte Carlo (rate × Ea), p-value for "no degradation", energy × ageing test, coated vs uncoated test, sensitivity table. |
| ILSS / Flexural | Same table: 5 widths + 5 thicknesses per specimen. ILSS = 0.75 P/(bh); flexural σ = 3PL/(2bh²) (3-pt) or 3PL/(4bh²) (4-pt), strain, chord modulus 0.1–0.3 %. Group stats, retention, optional life fit. Reads the Instron DAQ “Peak Load Summary” workbook directly. |
| DMA | TRIOS .txt: removes negative-tan δ rows and spikes (Hampel), smooths, reports Tg from E′ onset, E″ peak and tan δ peak with construction lines; overlays several files. |
| Report | Excel workbook with every table + HTML report with figures. |

## Code layout

```
app.py                 Streamlit UI only
gfrp/arrhenius.py      AF, effective temperature, Ea literature table
gfrp/climate.py        Open-Meteo geocoding + hourly archive
gfrp/degradation.py    retention models, fits, life, Monte Carlo, statistical tests
gfrp/impact.py         ASTM D7136 energies, force-trace metrics, catman strain parser
gfrp/mechanical.py     ILSS / flexural formulas and Instron DAQ workbook parser
gfrp/dma.py            TRIOS parser, cleaning, Tg
gfrp/plots.py          Plotly figures (Uncoated = blue, Coated = orange everywhere)
gfrp/report.py         Excel and HTML export
```

## Method in brief

Service years = (chamber hours to threshold) × AF / 8766 / knock-down,
AF = exp[(Ea/R)(1/T_eff − 1/T_chamber)], T_eff = (Ea/R)/(−ln mean exp(−Ea/RT_i)).
Fits use every specimen; each energy level has its own unaged intercept by default; one shared rate per fit.
Levels with only 0 h data cannot inform the rate and are reported as inferred.

## Use it in the browser (no install): Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub.
2. "Create app" → choose this repository, branch `main`, main file `app.py` → Deploy.
3. Share the `*.streamlit.app` link. Uploaded files stay in the visitor's session only.

## Data

The test data of the original study are not included in this repository. Upload your own
files in the app (formats: Instron 9440 force CSV, HBM catman strain export, TA TRIOS DMA text,
Instron DAQ peak-load workbook, or a specimen table CSV with the columns listed in the Impact tab).
Put files in `data/samples/` to run the parser tests locally.

## License

MIT, see [LICENSE](LICENSE). Predictions are research estimates, not design values.
