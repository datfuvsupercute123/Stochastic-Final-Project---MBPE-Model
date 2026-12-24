# Stochastic Modeling of Infectious Disease Epidemics with a Time-Varying Multi-Type Branching Process

Final project, Stochastic Processes, Fulbright University Vietnam (Group 4: Bui Quang Minh, Nguyen Trong Dat).
Based on Laha & Majumdar (2023), *Stoch Environ Res Risk Assess* 37:305-325, [doi:10.1007/s00477-022-02298-9](https://doi.org/10.1007/s00477-022-02298-9).

## What this is

A small web app that fits a branching-process epidemic model (MBPE) to WHO daily COVID-19 cases and uses it to:

- fit the data and show a 95% band from simulated epidemics,
- forecast the next 30 days of reported cases and the trend `T_n`, with a 95% interval,
- compare a few "what-if" scenarios (no contact tracing, every detected case traced, ...).

Countries: United States and Russia. Cases are summed into 10-day generations.

## The model in short

Each spreader of generation `n-1` has `Poisson(lambda_n)` children. Every child is one of four types:

| Type | Meaning | Spreads? |
|---|---|---|
| p1 | detected and traced (its contacts are quarantined) | no |
| p2 | detected, not traced | yes |
| p3 | undetected, non-spreader | no |
| p4 = 1 - p1 - p2 - p3 | undetected spreader | yes |

With `q = p2 + p4`, the expected number of spreaders is `E[S_n] = lambda_n q E[S_{n-1}]`, and the trend `T_n = E[X_{n+1,C}] / E[X_{n,C}]` equals `lambda q` when `lambda` and `p` are constant. So cases grow when `lambda q > 1`.

**Estimating lambda.** Given the cases of period `k-1`, the cases of period `k` are `Poisson(m x_{k-1})` with `m = lambda q`. The maximum-likelihood estimate over a 3-period window is `m = sum(x_k) / sum(x_{k-1})`, then `lambda_n = m / q`.

**Forecasting lambda.** The last growth drifts back towards 1: `m_next = 1 + 0.8 (m - 1)`. The 0.8 is a damping factor chosen on earlier cut-off dates, not estimated by the model.

**p is assumed, not fitted** (default `p1 = 0.1, p2 = 0.1, p3 = 0.2`). Case counts only identify `lambda q`, so they cannot separate `lambda` from `p`.

## Results

### Does the fitted model follow the data?

![In-sample fit](images/insample_fit.png)

`lambda_n` is fitted on all 55 periods, then 100,000 epidemics are simulated (epidemics that die out are dropped). The median stays within 18% of the data for the US and 4% for Russia, and the data stay inside the 95% band in every period. This is a fit to seen data, not a test; the band is wide because early randomness scales the whole curve.

### Forecast of the last 30 days (held out)

![Forecast of reported cases](images/forecast_cases.png)

The model sees data up to 24 June 2021 and predicts the next three periods.

| | Predicted (median) | Actual | Actual inside 95% band |
|---|---|---|---|
| United States | 236,128 | 939,898 | 0 of 3 periods |
| Russia | 885,984 | 713,774 | 2 of 3 periods |

Russia's forecast is reasonable. The US forecast misses: the model expects the decline to continue, and it cannot foresee the turning point of the next wave.

The same forecast for the trend `T_n` (cases of one period divided by the previous one; above 1 means growth):

![Forecast of the trend T_n](images/forecast_trend.png)

The US forecast says the epidemic keeps shrinking (`T_n` below 1) while it actually grew again, and all three actual values fall outside the band. For Russia, one of three falls inside.

### What-if scenarios

Total reported cases with the fitted `lambda_n` fixed and `p` changed (the removed share goes equally to the other types):

| Scenario | United States | Russia |
|---|---|---|
| As fitted | 29.0 M | 4.6 M |
| No contact tracing (p1 = 0) | 295.1 M | 68.8 M |
| Every detected case traced (p2 = 0) | 2.1 M | 0.3 M |
| All undetected spread (p3 = 0) | more than the population | more than the population |
| No undetected spreaders (p4 = 0) | dies out | dies out |

Only the comparison between scenarios is meaningful. The assumed `p` is not realistic, and the model has no saturation, so totals above the population are not credible.

## Run the app

```
cd mbpe-app
pip install -r requirements.txt
streamlit run app.py
```

In the sidebar, upload `data/WHO-COVID-19-global-daily-data.csv` (or download the latest file from the [WHO dashboard](https://data.who.int/dashboards/covid19/data)), pick a country and set `p`. The first run takes a little longer because it simulates 300,000 epidemics; results are cached afterwards.

## Repository layout

```
data/WHO-COVID-19-global-daily-data.csv   WHO daily cases
images/                                   figures used in this README (insample_fit, forecast_cases, forecast_trend)
mbpe-app/
  app.py                                  Streamlit app
  mbpe/data.py                            read WHO file, sum into 10-day periods
  mbpe/growth.py                          MLE of lambda, damped forecast
  mbpe/model.py                           expected cases, T_n, what-if scenarios
  mbpe/simulate.py                        simulation and 95% bands
```

## Limitations

- `p` is an assumption; the data cannot identify it.
- The 95% interval is too narrow in some cases (the US forecast misses all three periods).
- The damping factor 0.8 is a choice; its sensitivity was not tested.
- The branching process has no population saturation or reporting delay.
