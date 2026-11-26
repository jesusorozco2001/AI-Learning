
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1. Crear dataset de ejemplo
df = pd.DataFrame({
    "temperature": [10, 15, 20, 25, 30],
    "production_units": [300, 500, 700, 900, 1100],
    "energy_kwh": [4000, 5500, 7000, 8500, 10000]
})

# 2. Seleccionar variables numéricas
X = df[["temperature", "production_units"]]

# 3. Crear el escalador
scaler = StandardScaler()

# 4. Ajustar y transformar
X_scaled = scaler.fit_transform(X)

# 5. Convertir el resultado en DataFrame
X_scaled_df = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

# 6. Mostrar resultados
print("Datos originales:")
print(X)

print("\nDatos estandarizados:")
print(X_scaled_df.round(3))

print("\nMedias después del escalado:")
print(X_scaled_df.mean().round(3))

print("\nDesviaciones estándar después del escalado:")
print(X_scaled_df.std(ddof=0).round(3))
