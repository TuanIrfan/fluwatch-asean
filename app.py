"""FluWatch ASEAN: influenza outbreak early warning dashboard (BIT34503, SDG 3).

Reads the raw WHO FluNet + Open-Meteo files in data/raw/, rebuilds the cleaned weekly
dataset (same rules as notebooks 02-04), trains the Random Forest on 2010-2019 and shows
2-week-ahead outbreak risk with Green / Amber / Red prescriptive alerts.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score, precision_score, roc_auc_score

st.set_page_config(page_title="FluWatch ASEAN", page_icon="🦠", layout="wide")

NAMES = {"MY": "Malaysia", "SG": "Singapore", "TH": "Thailand", "ID": "Indonesia", "PH": "Philippines"}
K, HORIZON, MIN_SPECIMENS, MAX_GAP = 1.0, 2, 10, 2
GREEN, AMBER, RED = "#2E7D32", "#F9A825", "#C62828"


# ---------------------------------------------------------------- data pipeline
def fill_short_gaps(s, limit):
    isna = s.isna()
    gap_len = isna.groupby((~isna).cumsum()).transform("sum")
    return s.where(~(isna & (gap_len <= limit)), s.interpolate(limit_area="inside"))


def iqr_cap(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return s.clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))


@st.cache_data(show_spinner="Building weekly dataset...")
def build_master():
    raw = pd.read_csv("data/raw/flunet_asean_raw.csv")
    # FluNet stores zero positives as a blank INF_ALL (INF_A / INF_B are 0 in those rows)
    blank = raw["INF_ALL"].isna() & (raw["SPEC_PROCESSED_NB"] > 0) & (raw["INF_A"].notna() | raw["INF_B"].notna())
    raw.loc[blank, "INF_ALL"] = raw.loc[blank, "INF_A"].fillna(0) + raw.loc[blank, "INF_B"].fillna(0)
    flu = (raw.groupby(["ISO2", "ISO_YEAR", "ISO_WEEK"], as_index=False)
              .agg(specimens=("SPEC_PROCESSED_NB", lambda x: x.sum(min_count=1)),
                   inf_all=("INF_ALL", lambda x: x.sum(min_count=1))))

    w = pd.read_csv("data/raw/weather_daily_raw.csv", parse_dates=["date"])
    iso = w["date"].dt.isocalendar()
    w["ISO_YEAR"], w["ISO_WEEK"] = iso["year"].astype(int), iso["week"].astype(int)
    ww = (w.groupby(["ISO2", "ISO_YEAR", "ISO_WEEK"], as_index=False)
           .agg(temp=("temp_mean_c", "mean"), humidity=("humidity_mean_pct", "mean"),
                rain=("rain_mm", "sum"), days=("date", "count")))
    ww = ww[ww["days"] == 7].drop(columns="days")

    mondays = pd.date_range("2009-11-01", "2025-12-31", freq="W-MON")
    cal = pd.DataFrame({"week_start": mondays})
    c = cal["week_start"].dt.isocalendar()
    cal["ISO_YEAR"], cal["ISO_WEEK"] = c["year"].astype(int), c["week"].astype(int)
    m = pd.concat([cal.assign(ISO2=k) for k in NAMES], ignore_index=True)
    m = m.merge(flu, on=["ISO2", "ISO_YEAR", "ISO_WEEK"], how="left").merge(ww, on=["ISO2", "ISO_YEAR", "ISO_WEEK"], how="left")
    m["country"] = m["ISO2"].map(NAMES)
    m = m.sort_values(["country", "week_start"]).reset_index(drop=True)

    m["positivity"] = (m["inf_all"] / m["specimens"]).clip(0, 1)
    m.loc[m["specimens"].notna() & (m["specimens"] < MIN_SPECIMENS), "positivity"] = np.nan
    g = m.groupby("country")
    m["positivity"] = g["positivity"].transform(lambda s: fill_short_gaps(s, MAX_GAP))
    for col in ["temp", "humidity", "rain"]:
        m[col] = g[col].transform(lambda s: s.interpolate(limit_area="inside"))
        m[col] = g[col].transform(iqr_cap)
    m["rain_log"] = np.log1p(m["rain"])
    m["covid"] = m["ISO_YEAR"].isin([2020, 2021])
    return m


@st.cache_resource(show_spinner="Training outbreak model...")
def train_model():
    m = build_master().copy()
    base = m[m["ISO_YEAR"].between(2010, 2019)]
    thr = base.groupby("country")["positivity"].agg(["mean", "std"])
    thr["threshold"] = thr["mean"] + K * thr["std"]
    m["threshold"] = m["country"].map(thr["threshold"])
    m["baseline"] = m["country"].map(thr["mean"])

    g = m.groupby("country")
    fut = g["positivity"].shift(-HORIZON)
    m["target"] = np.where(fut.isna(), np.nan, (fut > m["threshold"]).astype(float))
    m["target_year"] = g["ISO_YEAR"].shift(-HORIZON)
    for L in [1, 2]:
        m[f"pos_lag{L}"] = g["positivity"].shift(L)
    m["pos_roll4"] = g["positivity"].transform(lambda s: s.rolling(4, min_periods=3).mean())
    m["pos_change"] = m["positivity"] - m["pos_lag1"]
    m["pos_vs_threshold"] = m["positivity"] - m["threshold"]
    for v in ["humidity", "rain_log"]:
        for L in [0, 1, 2]:
            m[f"{v}_lag{L}"] = g[v].shift(L)
    for L in [0, 1]:
        m[f"temp_lag{L}"] = g["temp"].shift(L)
    m["week_sin"] = np.sin(2 * np.pi * m["ISO_WEEK"] / 52.18)
    m["week_cos"] = np.cos(2 * np.pi * m["ISO_WEEK"] / 52.18)
    dummies = pd.get_dummies(m["country"], prefix="c", dtype=float)
    m = pd.concat([m, dummies], axis=1)

    feats = (["positivity", "pos_lag1", "pos_lag2", "pos_roll4", "pos_change", "pos_vs_threshold"]
             + [f"humidity_lag{L}" for L in [0, 1, 2]] + [f"rain_log_lag{L}" for L in [0, 1, 2]]
             + ["temp_lag0", "temp_lag1", "week_sin", "week_cos"] + list(dummies.columns))
    study = m[m["ISO_YEAR"].between(2010, 2025)]
    usable = study.dropna(subset=feats + ["target"])
    usable = usable[~usable["ISO_YEAR"].isin([2020, 2021]) & ~usable["target_year"].isin([2020, 2021])]
    train = usable[usable["target_year"] <= 2019]
    test = usable[usable["target_year"] >= 2022]

    # Trained on 2010-2019 only, so every 2022-2025 prediction shown is out-of-sample
    model = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=20,
                                   class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(train[feats], train["target"].astype(int))
    p = model.predict_proba(test[feats])[:, 1]
    perf = {"auc": roc_auc_score(test["target"], p),
            "recall": recall_score(test["target"], p >= 0.5),
            "precision": precision_score(test["target"], p >= 0.5),
            "cm": confusion_matrix(test["target"], p >= 0.5)}

    pred = study.dropna(subset=feats).copy()
    pred["prob"] = model.predict_proba(pred[feats])[:, 1]
    out = study.merge(pred[["country", "week_start", "prob"]], on=["country", "week_start"], how="left")
    return out, thr, perf


def zone(p, amber, red):
    if pd.isna(p):
        return "No data"
    return "Red" if p >= red else "Amber" if p >= amber else "Green"


ACTIONS = {
    "Green": ("Normal risk", ["Continue routine weekly surveillance", "Keep standard vaccination messaging"]),
    "Amber": ("Moderate risk: prepare", ["Alert hospitals and clinics in the affected country",
                                          "Prepare staff rosters and check antiviral (oseltamivir) stock",
                                          "Push vaccination for high-risk groups (elderly, children, chronic illness)"]),
    "Red": ("Critical risk: act now", ["Activate hospital bed and ICU surge plans",
                                        "Issue a public health advisory (masks, hygiene, stay home when sick)",
                                        "Increase sentinel testing to track the outbreak"]),
}

# ---------------------------------------------------------------- UI
df, thr, perf = train_model()

st.title("🦠 FluWatch ASEAN")
st.caption("Influenza outbreak early warning · WHO FluNet + Open-Meteo · 2-week-ahead Random Forest forecast · UN SDG 3")

with st.sidebar:
    st.header("Filters")
    country = st.selectbox("Country", list(NAMES.values()), index=0)
    cdf = df[df["country"] == country].sort_values("week_start")
    valid_weeks = cdf.dropna(subset=["prob"])["week_start"].dt.date.tolist()
    asof = st.select_slider("Forecast as of week", options=valid_weeks, value=valid_weeks[-1],
                            help="Pick any week to see what the system would have predicted then.")
    years = st.slider("Chart period", 2010, 2025, (2018, 2025))
    st.subheader("Alert sensitivity")
    amber_cut = st.slider("Amber from probability", 0.10, 0.90, 0.40, 0.05)
    red_cut = st.slider("Red from probability", 0.15, 0.95, 0.70, 0.05)
    if red_cut <= amber_cut:
        st.warning("Red cut-off must be above Amber; using Amber + 0.05.")
        red_cut = min(amber_cut + 0.05, 0.99)

row = cdf[cdf["week_start"].dt.date == asof].iloc[0]
prob = row["prob"]
z = zone(prob, amber_cut, red_cut)
zcol = {"Green": GREEN, "Amber": AMBER, "Red": RED}.get(z, "grey")
target_week = pd.Timestamp(asof) + pd.Timedelta(weeks=HORIZON)

# KPI cards
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active country", country)
k2.metric("Positivity this week", f"{row['positivity']*100:.1f}%" if pd.notna(row["positivity"]) else "n/a")
k3.metric("Historical baseline", f"{thr.loc[country, 'mean']*100:.1f}%", help="Mean positivity 2010–2019")
k4.metric("Epidemic threshold", f"{thr.loc[country, 'threshold']*100:.1f}%", help="Baseline mean + 1.0 SD")
k5.metric(f"Outbreak risk (wk of {target_week:%d %b %Y})", f"{prob*100:.0f}%")
k5.markdown(f"<span style='background:{zcol};color:white;padding:2px 10px;border-radius:10px;font-weight:600'>{z}</span>", unsafe_allow_html=True)

# Gauge + prescriptive block
g1, g2 = st.columns([1, 1.3])
with g1:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%"},
        title={"text": f"Early warning risk gauge<br><span style='font-size:0.8em'>probability of outbreak in 2 weeks</span>"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#263238", "thickness": 0.25},
               "steps": [{"range": [0, amber_cut * 100], "color": "#A5D6A7"},
                         {"range": [amber_cut * 100, red_cut * 100], "color": "#FFE082"},
                         {"range": [red_cut * 100, 100], "color": "#EF9A9A"}]}))
    fig.update_layout(height=300, margin=dict(l=30, r=30, t=70, b=10))
    st.plotly_chart(fig, width="stretch")
with g2:
    title, steps = ACTIONS.get(z, ("No forecast", []))
    items = "".join(f"<li>{s}</li>" for s in steps)
    st.markdown(f"""<div style="border-left:10px solid {zcol};background:{zcol}1A;padding:14px 18px;border-radius:6px;margin-top:20px">
<div style="font-size:1.4em;font-weight:700;color:{zcol}">{z.upper()} ALERT: {title}</div>
<div style="margin:4px 0 8px">{country} · forecast made week of {pd.Timestamp(asof):%d %b %Y} for week of {target_week:%d %b %Y}</div>
<b>Recommended actions</b><ul style="margin-top:4px">{items}</ul></div>""", unsafe_allow_html=True)
    if row["covid"]:
        st.info("2020–2021 is the COVID period: flu was suppressed and these years were excluded from model training.")

# Fever chart
st.subheader("Fever chart: observed positivity vs. epidemic threshold")
view = cdf[cdf["ISO_YEAR"].between(*years)]
fc = go.Figure()
fc.add_trace(go.Scatter(x=view["week_start"], y=view["positivity"] * 100, name="Observed positivity (%)",
                        line=dict(color="#1565C0", width=1.6)))
fc.add_trace(go.Scatter(x=view["week_start"], y=view["prob"] * 100, name="Predicted risk (t+2, %)",
                        line=dict(color="#8E24AA", width=1, dash="dot"), yaxis="y2", opacity=0.8))
fc.add_hline(y=thr.loc[country, "threshold"] * 100, line=dict(color=RED, dash="dash"),
             annotation_text=f"Epidemic threshold {thr.loc[country, 'threshold']*100:.1f}%")
above = view[view["positivity"] > thr.loc[country, "threshold"]]
fc.add_trace(go.Scatter(x=above["week_start"], y=above["positivity"] * 100, mode="markers", name="Outbreak week",
                        marker=dict(color=RED, size=5)))
fc.add_vline(x=pd.Timestamp(asof), line=dict(color="black", width=1))
fc.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08),
                 yaxis=dict(title="Positivity (%)"),
                 yaxis2=dict(title="Predicted risk (%)", overlaying="y", side="right", range=[0, 100], tickvals=[0, 20, 40, 60, 80, 100], showgrid=False))
st.plotly_chart(fc, width="stretch")

# Diagnostic panel
st.subheader("Diagnostic panel: why does flu rise?")
d1, d2 = st.columns(2)
with d1:
    s = cdf[cdf["ISO_YEAR"].between(2010, 2025)]
    lags = range(0, 7)
    lag_r = {v: [s["positivity"].corr(s[v].shift(L)) for L in lags] for v in ["humidity", "rain_log", "temp"]}
    lf = go.Figure()
    for v, lab in [("humidity", "Humidity"), ("rain_log", "Rain (log)"), ("temp", "Temperature")]:
        lf.add_trace(go.Scatter(x=list(lags), y=lag_r[v], mode="lines+markers", name=lab))
    lf.add_hline(y=0, line=dict(color="grey", width=1))
    lf.update_layout(title=f"Lagged climate correlation ({country})", xaxis_title="Weather lag (weeks before)",
                     yaxis_title="Correlation with positivity (r)", height=340, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(lf, width="stretch")
with d2:
    var = st.radio("Scatter variable", ["humidity", "rain_log", "temp"], horizontal=True,
                   format_func={"humidity": "Humidity (3-wk lag)", "rain_log": "Rain (3-wk lag)", "temp": "Temperature (3-wk lag)"}.get)
    sc = pd.DataFrame({"x": s[var].shift(3), "y": s["positivity"] * 100}).dropna()
    res = stats.linregress(sc["x"], sc["y"])
    xx = np.linspace(sc["x"].min(), sc["x"].max(), 50)
    sf = go.Figure([go.Scatter(x=sc["x"], y=sc["y"], mode="markers", marker=dict(size=4, opacity=0.35), name="Weeks"),
                    go.Scatter(x=xx, y=res.intercept + res.slope * xx, name="OLS trendline", line=dict(color="black"))])
    sf.update_layout(title=f"OLS: r = {res.rvalue:.2f}, p = {res.pvalue:.3g}", height=340,
                     xaxis_title=var, yaxis_title="Positivity (%)", margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
    st.plotly_chart(sf, width="stretch")

with st.expander("Model performance (unseen test years 2022–2025, all countries)"):
    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC", f"{perf['auc']:.2f}")
    c2.metric("Recall (outbreaks caught)", f"{perf['recall']*100:.0f}%")
    c3.metric("Precision", f"{perf['precision']*100:.0f}%")
    tn, fp, fn, tp = perf["cm"].ravel()
    st.write(f"Confusion matrix at 0.5: **{tp}** outbreaks caught, **{fn}** missed, **{fp}** false alarms, **{tn}** correct all-clear.")
    st.caption("Random Forest trained on 2010–2019; 2020–2021 (COVID) excluded. Climate features add little beyond recent flu "
               "trends (ablation in notebook 04), so the forecast is driven mainly by flu momentum.")

st.caption("Data: WHO FluNet (Global Influenza Surveillance and Response System) · Open-Meteo Historical Weather API. "
           "Group 8 · BIT34503 Data Science · UTHM")
