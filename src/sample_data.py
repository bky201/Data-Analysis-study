import pandas as pd
import numpy as np
from pathlib import Path

def generate_sample_data(sample_path: str, n_rows=100, seed=42):
    """Create a small synthetic CSV that mimics the real schema."""
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2020-01-01", periods=n_rows, freq="MS")  # monthly

    df = pd.DataFrame({
        # ✅ Fix 1: convert to integer timestamp (not .astype(float) on DatetimeIndex)
        "Time index": dates.astype("int64") // 10**9,  # Unix seconds

        # ✅ Fix 2: use string "YYYY-MM" (clean_data will parse to datetime)
        "MonthYear": dates.strftime("%Y-%m"),

        "Country": rng.choice(["US", "UK", "DE", "FR"], n_rows),
        "City": rng.choice(["NYC", "London", "Berlin", "Paris"], n_rows),
        "Dept. Name": rng.choice(["Electronics", "Clothing", "Food"], n_rows),
        "Opening hours": rng.choice(["Full", "Reduced", "Closed"], n_rows),
        "StoreID": rng.integers(50, 500, n_rows),
        "Dept_ID": rng.integers(50, 500, n_rows),
        "HoursOwn": rng.uniform(50, 500, n_rows),
        "HoursLease": rng.uniform(50, 500, n_rows),
        "Turnover": rng.uniform(50000, 500000, n_rows),
        "Area (m2)": rng.uniform(50, 500, n_rows),
        # ✅ Fix 3: use "Sales units" (matches the column name below)
        "Sales units": rng.poisson(50, n_rows).astype(float),
    })

    # ✅ Fix 3 (cont): use the ACTUAL column name (with space)
    df.loc[rng.choice(n_rows, 10, replace=False), "Sales units"] = np.nan
    df.loc[rng.choice(n_rows, 5, replace=False), "Country"] = np.nan

    Path(sample_path).mkdir(parents=True, exist_ok=True)
    out = Path(sample_path) / "sample_data.csv"
    df.to_csv(out, index=False)
    print(f"[sample] Generated {n_rows} rows → {out}")
    return df
