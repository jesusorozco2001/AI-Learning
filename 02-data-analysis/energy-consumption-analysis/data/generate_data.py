
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility: the same seed generates the same dataset.
rng = np.random.default_rng(42)

# Generate one year of daily observations.
dates = pd.date_range(
    start="2025-01-01",
    end="2025-12-31",
    freq="D"
)

n = len(dates)
day_of_year = dates.dayofyear.to_numpy()
day_of_week = dates.dayofweek.to_numpy()

# Production: lower on weekends, with random variation.
production = rng.normal(loc=1000, scale=100, size=n)
production *= np.where(day_of_week >= 5, 0.35, 1.0)
production = np.maximum(production, 0).round().astype(int)

# Seasonal effect: higher energy use during colder periods.
seasonal_effect = 120 * np.cos(
    2 * np.pi * (day_of_year - 15) / 365
)

# Energy consumption: fixed load + production-related load
# + seasonal effect + random variation.
energy_kwh = (
    2500
    + 7.5 * production
    + seasonal_effect
    + rng.normal(loc=0, scale=250, size=n)
)

# Add a few unusual consumption peaks for investigation.
anomaly_dates = [
    "2025-02-14",
    "2025-06-20",
    "2025-11-05",
]

for date in anomaly_dates:
    index = dates.get_loc(date)
    energy_kwh[index] += 2500

df = pd.DataFrame({
    "date": dates,
    "production_units": production,
    "energy_kwh": energy_kwh.round(2),
})

# Save the generated dataset in the same directory as this script.
output_path = Path(__file__).with_name("factory_energy_daily.csv")
df.to_csv(output_path, index=False)

print(f"Dataset created: {output_path}")
print(f"Rows: {len(df)}")
print(df.head())
