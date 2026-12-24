# MBPE web app

    pip install -r requirements.txt
    streamlit run app.py

Upload WHO's daily CSV (https://data.who.int/dashboards/covid19/data), choose
United States or Russia. The model sees all data except the last 30 days.

1. Growth by maximum likelihood (mbpe/growth.py). Given the cases of period
   k-1, cases of period k are Poisson with mean m * (cases of k-1), m = lambda * q.
   Maximising the likelihood over a window of 3 periods gives
   m = sum(cases) / sum(cases one period earlier) (Lotka-Nagaev). Then
   lambda_n = m / q. p is NOT fitted: counts only fix lambda * q, so p is an
   input (sidebar) and a table shows what changes for other p.
2. lambda is forecast by letting the last growth m = x_n / x_(n-1) drift back
   towards 1: m_next = 1 + 0.8 (m - 1) (mbpe/growth.py). The next 30 days' reported cases and the
   trend Tn are predicted (middle of the simulated paths) with a 95% interval (200,000 simulated paths that
   follow the seen data, random lambda in the future) and compared with the
   actual values. 0.8 is the damping factor: each period, growth keeps 80% of its
   distance from 1. It is a choice (smallest errors on past cut-off dates), not an estimate.
3. In-sample check: 100,000 epidemics simulated with the lambda fitted on all periods;
   the page shows the median and the 95% band against the data.
4. What-if table: fitted lambda stays, p changes (no tracing, every detected case
   traced, all undetected spread, no undetected spreaders); totals of reported cases.

Caveat: the 95% interval is too narrow (in backtests it held the actual value
about 70-85% of the time), and the model cannot foresee turning points.
