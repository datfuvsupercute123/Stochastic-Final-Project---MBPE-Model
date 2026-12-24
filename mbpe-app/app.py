"""MBPE web app. Run: streamlit run app.py

1. Estimate the growth m_n = lambda_n * q by maximum likelihood (Lotka-Nagaev)
   on the data the model is allowed to see. p is an input (an assumption).
2. Forecast lambda_n: the last growth drifts back towards 1 (factor PHI per
   period), then predict
   the held-out last 30 days: reported cases and the trend Tn, each with a 95%
   interval, and compare with what really happened.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mbpe.data import COUNTRIES, read_daily, to_periods
from mbpe.growth import damped_growth, fit_growth, lam_volatility
from mbpe.model import SCENARIOS, Tn, expected, scenario
from mbpe.simulate import predictive_bands, simulate

HOLDOUT = 3          # periods of 10 days the model does not see
PHI = 0.8            # growth m moves back towards 1 by this factor per period

st.set_page_config(page_title="MBPE epidemic model", layout="wide")
st.title("MBPE epidemic model")
st.caption("Group 4, Stochastic Processes. After Laha & Majumdar (2023).")


@st.cache_data
def run_fit(seen, p):
    return fit_growth(seen, p)


@st.cache_data(show_spinner="Running 200,000 simulations...")
def run_bands(lam_all, p_all, seen, lam_sd):
    return predictive_bands(lam_all, p_all, seen, 200_000, lam_sd=lam_sd)


@st.cache_data(show_spinner="Simulating 100,000 epidemics...")
def run_insample(x, p):
    """Fit on all periods, simulate, keep the epidemics that did not die out."""
    f = fit_growth(x, p)
    cases, _, alive = simulate(f.lam, f.p, paths=100_000, seed=1)
    lo, med, hi = np.percentile(cases[alive], [2.5, 50, 97.5], axis=0)
    return lo, med, hi, float(alive.mean())


@st.cache_data
def run_whatif(x, p, population):
    """Total reported cases when p changes and the fitted lambda_n stays."""
    f = fit_growth(x, p)
    rows = []
    for name, sc in [("As fitted", f.p)] + [(n, scenario(f.p, n)) for n in SCENARIOS[:4]]:
        total = float(expected(f.lam, sc)["cases"].sum())
        spreaders_end = float(np.prod(f.lam * (1 - sc[:, 0] - sc[:, 2])))
        if spreaders_end < 1:
            shown = "dies out"
        elif total > population:
            shown = "more than the population"
        else:
            shown = f"{total / 1e6:,.1f} M"
        rows.append((name, shown))
    return rows


POPULATION = {"United States": 331e6, "Russia": 146e6}
WHATIF_NAMES = {"As fitted": "As fitted",
                SCENARIOS[0]: "No contact tracing (p1 = 0)",
                SCENARIOS[1]: "Every detected case traced (p2 = 0)",
                SCENARIOS[2]: "All undetected spread (p3 = 0)",
                SCENARIOS[3]: "No undetected spreaders (p4 = 0)"}


def band(fig, x, b, color, name):
    fig.add_trace(go.Scatter(x=x, y=b[2], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=b[0], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=color, name=name))


with st.sidebar:
    upload = st.file_uploader("WHO daily data (CSV)", type="csv")
    st.markdown("[Download from WHO](https://data.who.int/dashboards/covid19/data)")
    country = st.selectbox("Country", list(COUNTRIES))
    st.markdown("**Assumed p** (the case counts cannot tell these apart)")
    p1 = st.number_input("p1: detected and traced", 0.0, 0.9, 0.10, 0.05)
    p2 = st.number_input("p2: detected, not traced", 0.0, 0.9, 0.10, 0.05)
    p3 = st.number_input("p3: undetected, not spreading", 0.0, 0.9, 0.20, 0.05)
    if p1 + p2 + p3 >= 0.95:
        st.error("p1 + p2 + p3 must stay below 0.95 (p4 is what is left).")
        st.stop()
    P = (p1, p2, p3)

if upload is None:
    st.info("Upload WHO-COVID-19-global-daily-data.csv to start.")
    st.stop()

try:
    upload.seek(0)
    daily = read_daily(upload, country)
    _, start, end = COUNTRIES[country]
    series = to_periods(daily, start, end)
except Exception as err:
    st.error(f"Could not load data: {err}")
    st.stop()

dates, x = series.index, series.values
seen, real = x[:-HOLDOUT], x[-HOLDOUT:]
past, future = dates[:-HOLDOUT], dates[-HOLDOUT:]

# 1. estimate lambda_n on the seen data only (p is assumed)
res = run_fit(seen, P)
lam_all = damped_growth(seen, res.lam, 1 - P[0] - P[2], HOLDOUT, PHI)
p_all = np.vstack([res.p, np.tile(P, (HOLDOUT, 1))])
pred = run_bands(lam_all, p_all, seen, lam_volatility(res.lam))
# point forecast = middle (median) of the simulated paths that follow the seen data
cases_f = pred["cases"][1][-HOLDOUT:]
tn_f = pred["tn"][1][-HOLDOUT:]
real_tn = real / np.concatenate([[seen[-1]], real[:-1]])
lo_c, hi_c = pred["cases"][0][-HOLDOUT:], pred["cases"][2][-HOLDOUT:]
lo_t, hi_t = pred["tn"][0][-HOLDOUT:], pred["tn"][2][-HOLDOUT:]

st.write(f"**{country}.** The model sees data up to {past[-1]:%d %b %Y} and "
         f"predicts the next 30 days ({future[0]:%d %b} to {future[-1]:%d %b %Y}), "
         "which it has never seen.")
with st.expander("How lambda is estimated and forecast"):
    st.markdown(
        "Given the cases of period k-1, the cases of period k are Poisson with mean "
        "m * (cases of k-1), where m = lambda * q and q = p2 + p4 = 1 - p1 - p3 is the "
        "chance that a new case keeps spreading. The likelihood is maximised by "
        "**m = (cases) / (cases one period earlier)**, pooled over 3 periods, then "
        "lambda_n = m / q.\n\n"
        "**Forecast.** m_next = 1 + 0.8 (m - 1). The 0.8 is the **damping factor**: each "
        "period, growth keeps 80% of its distance from 1, so the trend fades gradually. "
        "It is a choice, not an estimate: it gave the smallest errors on past cut-off dates.\n\n"
        "**95% CI.** 200,000 simulated paths, keep the 500 closest to the observed "
        "history, add small random changes to future lambda. Point forecast = median.\n\n"
        "**p is not fitted.** The case counts only fix lambda * q, so p is your "
        "assumption (see the sidebar and the tables below).")

# in-sample check
st.subheader("Check: does the fitted model follow the data?")
lo_f, med_f, hi_f, surv = run_insample(x, P)
ix = np.arange(6, len(x))
gap = float(np.median(np.abs(med_f[ix] - x[ix]) / x[ix]))
inside_f = float(((x[ix] >= lo_f[ix]) & (x[ix] <= hi_f[ix])).mean())
fig = go.Figure()
fig.add_trace(go.Scatter(x=dates[ix], y=hi_f[ix], mode="lines", line=dict(width=0),
                         showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=dates[ix], y=lo_f[ix], mode="lines", line=dict(width=0),
                         fill="tonexty", fillcolor="rgba(213,94,0,0.2)", name="95% band"))
fig.add_trace(go.Scatter(x=dates[ix], y=x[ix], name="WHO data", line=dict(color="black")))
fig.add_trace(go.Scatter(x=dates[ix], y=med_f[ix], name="model (median)",
                         line=dict(color="rgb(213,94,0)", dash="dash")))
fig.update_layout(title="Reported cases per 10 days: data vs 100,000 simulated epidemics",
                  height=380)
st.plotly_chart(fig, width="stretch")
st.caption(f"Fitted lambda_n on all {len(x)} periods, so this is a fit to seen data, not a "
           f"forecast. The median is within {gap:.0%} of the data (typical gap) and the data "
           f"stay inside the 95% band in {inside_f:.0%} of the periods. The band is wide "
           "because early luck scales the whole curve. Epidemics that die out early "
           f"({1 - surv:.0%} of simulations) are left out.")

a, b = st.columns(2)
a.metric("Predicted cases, next 30 days", f"{cases_f.sum():,.0f}",
         f"{cases_f.sum() / real.sum() - 1:+.0%} vs actual")
b.metric("Actual cases", f"{real.sum():,.0f}")

# 2a. cases
fig = go.Figure()
band(fig, future, pred["cases"][:, -HOLDOUT:], "rgba(44,160,44,0.25)", "predicted 95% CI")
fig.add_trace(go.Scatter(x=past[-12:], y=seen[-12:], name="seen by the model",
                         line=dict(color="black")))
fig.add_trace(go.Scatter(x=future, y=cases_f, name="predicted", mode="lines+markers",
                         line=dict(color="rgb(44,160,44)")))
fig.add_trace(go.Scatter(x=future, y=real, name="actual", mode="markers",
                         marker=dict(color="black", size=10)))
fig.update_layout(title="Reported cases per 10 days", height=400)
st.plotly_chart(fig, width="stretch")

# 2b. trend
fig = go.Figure()
band(fig, future, pred["tn"][:, -HOLDOUT:], "rgba(31,119,180,0.25)", "predicted 95% CI")
fig.add_trace(go.Scatter(x=future, y=tn_f, name="predicted Tn", mode="lines+markers",
                         line=dict(color="rgb(31,119,180)")))
fig.add_trace(go.Scatter(x=future, y=real_tn, name="actual Tn", mode="markers",
                         marker=dict(color="black", size=10)))
fig.add_hline(y=1, line_dash="dash")
fig.update_layout(title="Trend Tn = cases / cases of the period before (above 1 = growing)",
                  height=400)
st.plotly_chart(fig, width="stretch")

table = pd.DataFrame({"period end": future.date, "actual cases": real,
                      "predicted": cases_f.round(), "95% CI low": lo_c.round(),
                      "95% CI high": hi_c.round(), "actual Tn": real_tn.round(2),
                      "predicted Tn": tn_f.round(2), "Tn low": lo_t.round(2),
                      "Tn high": hi_t.round(2)})
st.dataframe(table, hide_index=True)
inside_c = int(((real >= lo_c) & (real <= hi_c)).sum())
inside_t = int(((real_tn >= lo_t) & (real_tn <= hi_t)).sum())
side = int(((tn_f > 1) == (real_tn > 1)).sum())
st.caption(f"Actual values inside the 95% CI: cases {inside_c} of {HOLDOUT}, Tn "
           f"{inside_t} of {HOLDOUT}. Tn on the right side of 1: {side} of {HOLDOUT}. "
           f"The CI comes from {pred['used']} simulated paths that follow the seen "
           "data, with a random lambda in the future. In earlier tests such a CI "
           "held the real value only about half to two thirds of the time.")

# what-if (as in the slides)
st.subheader("Simulating different disease scenarios")
wf = run_whatif(x, P, POPULATION[country])
st.dataframe(pd.DataFrame({"Total reported cases": [WHATIF_NAMES[n] for n, _ in wf],
                           country: [v for _, v in wf]}), hide_index=True)
st.caption("Fitted lambda_n on all periods stays fixed; p changes (the removed share goes "
           "equally to the other types). Only the comparison between scenarios matters: "
           "the assumed p is not realistic, and the model has no saturation, so a total "
           "above the population is not credible.")

# p sensitivity
rows = []
for pp in [(0.1, 0.1, 0.2), (0.2, 0.1, 0.2), (0.05, 0.05, 0.3), (0.2, 0.2, 0.1)]:
    r = run_fit(seen, pp)
    q, d = 1 - pp[0] - pp[2], pp[0] + pp[1]
    la = damped_growth(seen, r.lam, q, HOLDOUT, PHI)
    cf = seen[-1] * np.cumprod(la[-HOLDOUT:] * q)      # last count times growth
    rows.append({"p1": pp[0], "p2": pp[1], "p3": pp[2], "lambda (last period)": round(r.lam[-1], 2),
                 "unreported / reported": round((1 - d) / (d + pp[0] / q), 2),
                 "cases next 30 days (last count x growth)": round(cf.sum())})
st.subheader("What changes if p changes?")
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption("The data fix only lambda * q, so the predicted cases do not move with "
           "p. What p does change: lambda itself and how many unreported "
           "infections the model implies.")
