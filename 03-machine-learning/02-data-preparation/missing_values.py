
import pandas as pd
import numpy as np

# 1. Crear un dataset de ejemplo
data = {
    "production_units": [500, 700, np.nan, 900, 600, 800],
    "temperature": [15.2, np.nan, 12.4, 18.1, 11.0, 16.5],
    "machine_type": ["A", "B", "A", np.nan, "B", "A"],
    "energy_kwh": [5800, 7200, 6100, 9100, 6200, 8100],
}

df = pd.DataFrame(data)

print("Dataset original:")
print(df)

# 2. Analizar valores ausentes
print("\nValores ausentes por columna:")
print(df.isna().sum())

print("\nPorcentaje de valores ausentes:")
print((df.isna().mean() * 100).round(2))

# 3. Identificar tipos de variables
print("\nTipos de datos:")
print(df.dtypes)

# 4. Tratar valores ausentes
df_clean = df.copy()

df_clean["production_units"] = (
    df_clean["production_units"].fillna(
        df_clean["production_units"].median()
    )
)

df_clean["temperature"] = (
    df_clean["temperature"].fillna(
        df_clean["temperature"].median()
    )
)

df_clean["machine_type"] = (
    df_clean["machine_type"].fillna(
        df_clean["machine_type"].mode()[0]
    )
)

print("\nDataset después del tratamiento:")
print(df_clean)

print("\nValores ausentes restantes:")
print(df_clean.isna().sum())

from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

encoded = encoder.fit_transform(
    df[["machine_type"]]
)

print(encoded)