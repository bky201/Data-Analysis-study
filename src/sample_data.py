import pandas as pd
import numpy as np
from pathlib import Path

def generate_sample_data(sample_path: Path, n_rows=100, seed=42):
    """Create a small synthetic CSV that mimics the real schema."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "TimeIndex": pd.date_range("2020-01-01", periods=n_rows, freq="D"),
        "MonthYear": pd.date_range("2020-01-01", periods=n_rows, freq="D").to_period("M"),
        "Country": rng.choice(["US", "UK", "DE", "FR"], n_rows),
        "City": rng.choice(["NYC", "London", "Berlin", "Paris"], n_rows),
        "DeptName": rng.choice(["Electronics", "Clothing", "Food"], n_rows),
        "OpeningHours": rng.choice(["Full", "Reduced", "Closed"], n_rows),
        "TimeIndex": rng.uniform(50, 500, n_rows),
        "StoreID": rng.uniform(50, 500, n_rows),
        "DeptID": rng.uniform(50, 500, n_rows),
        "HoursOwn": rng.uniform(50, 500, n_rows),
        "HoursLease": rng.uniform(50, 500, n_rows),
        "Turnover": rng.uniform(50, 500, n_rows),
        "Area(m2)": rng.uniform(50, 500, n_rows),
        "Sales units": rng.poisson(50, n_rows).astype(float),
    })
    # Inject some missing values
    df.loc[rng.choice(n_rows, 10, replace=False), "SalesUnits"] = np.nan
    df.loc[rng.choice(n_rows, 5, replace=False), "Country"] = np.nan

    Path(sample_path).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(sample_path).joinpath("sample_data.csv"), index=False)
    print(f"[sample] Generated {n_rows} rows → {sample_path}")
    return df
