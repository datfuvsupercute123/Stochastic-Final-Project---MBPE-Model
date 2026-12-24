"""Read WHO daily cases and sum them into 10-day generations."""
import pandas as pd

# country: (name in the WHO file, first day, last day)
COUNTRIES = {
    "United States": ("United States of America", "2020-01-21", "2021-07-24"),
    "Russia": ("Russian Federation", "2020-01-21", "2021-07-24"),
}


def read_daily(source, country):
    df = pd.read_csv(source)
    needed = {"Date_reported", "Country", "New_cases"}
    if not needed <= set(df.columns):
        raise ValueError("This is not the WHO daily file (missing columns).")
    df = df[df["Country"] == COUNTRIES[country][0]]
    if df.empty:
        raise ValueError(f"No rows for {country} in this file.")
    return pd.Series(df["New_cases"].to_numpy(float),
                     index=pd.to_datetime(df["Date_reported"])).sort_index()


def to_periods(daily, start, end, length=10):
    """Consecutive 10-day sums, the last one ending on `end`. Blank days = 0."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end > daily.index.max():
        raise ValueError(f"The file stops before {end.date()}.")
    n = ((end - start).days + 1) // length
    first = end - pd.Timedelta(days=n * length - 1)
    full = daily.reindex(pd.date_range(first, end)).fillna(0).clip(lower=0)
    values = full.to_numpy().reshape(n, length).sum(axis=1)
    dates = pd.date_range(first + pd.Timedelta(days=length - 1), end,
                          freq=f"{length}D")
    return pd.Series(values, index=dates)
