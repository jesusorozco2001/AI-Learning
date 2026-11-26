import pandas as pd

df = pd.DataFrame({
    "fecha": [
        "2026-03-01 08:00",
        "2026-03-01 08:30",
        "2026-03-01 09:00",
        "2026-03-02 08:00",
        "2026-03-02 08:30",
    ],
    "consumo_kw": [100, 120, 140, 90, 110]
})

df["fecha"] = pd.to_datetime(df["fecha"])
df = df.set_index("fecha").sort_index()

energy_daily = df["energy"].resample("D").sum()
energy_monthly = df["energy"].resample("MS").sum()