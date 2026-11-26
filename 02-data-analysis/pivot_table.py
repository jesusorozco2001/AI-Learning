
import pandas as pd

data = {
    "building": ["A", "B", "A", "B", "C", "C"],
    "zone": ["North", "South", "North", "South", "North", "North"],
    "month": ["January", "January", "February", "February", "January", "February"],
    "consumption_kWh": [1200, 1800, 1400, 1600, 900, 1100]
}

df_example = pd.DataFrame(data)

pivot = pd.pivot_table(
    df_example,
    values="consumption_kWh",
    index="zone",
    columns="month",
    aggfunc="mean"
)

print(pivot)

df["moving_average"] = (
    df["consumption_kWh"].rolling(window=3).mean()
)