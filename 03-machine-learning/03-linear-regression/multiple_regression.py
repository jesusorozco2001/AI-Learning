import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error
)

# Dataset industrial
data = {
    "production_units": [
        100, 150, 200, 250, 300,
        350, 400, 450, 500, 550,
        600, 650, 700, 750, 800
    ],
    "temperature": [
        10, 12, 15, 18, 20,
        22, 25, 27, 30, 28,
        24, 21, 17, 14, 11
    ],
    "operating_hours": [
        4, 5, 5, 6, 6,
        7, 7, 8, 8, 9,
        9, 10, 10, 11, 12
    ],
    "energy_kwh": [
        2100, 2850, 3400, 4250, 4900,
        5650, 6200, 7050, 7600, 8450,
        8900, 9750, 10300, 11150, 12000
    ]
}

df = pd.DataFrame(data)

# Separar X e y
X = df[
    ["production_units", "temperature", "operating_hours"]
]

y = df["energy_kwh"]

# Crear y entrenar el modelo
model = LinearRegression()
model.fit(X, y)

# Mostrar parámetros
print("Intercepto:", model.intercept_)

coefficients = pd.DataFrame({
    "variable": X.columns,
    "coefficient": model.coef_
})

print("\nCoeficientes:")
print(coefficients)

new_data = pd.DataFrame({
    "production_units": [300, 500, 700],
    "temperature": [20, 25, 15],
    "operating_hours": [6, 8, 10]
})

predictions = model.predict(new_data)

for i, prediction in enumerate(predictions):
    print(
        f"Escenario {i+1}: "
        f"{prediction:.2f} kWh"
    )

import matplotlib.pyplot as plt

# Matriz de correlación
correlation_matrix = df.corr(numeric_only=True)

print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

# Visualizar relaciones entre variables
pd.plotting.scatter_matrix(
    df,
    figsize=(10, 8),
    diagonal="hist"
)

plt.tight_layout()
# plt.show()

correlation_matrix = df.corr(numeric_only=True)

print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

from statsmodels.tools.tools import add_constant

# Seleccionar variables predictoras
X_vif = X.copy()

# Añadir intercepto
X_vif = add_constant(X_vif)

# Calcular VIF
vif_data = pd.DataFrame()

vif_data["variable"] = X_vif.columns

vif_data["VIF"] = [
    variance_inflation_factor(
        X_vif.values, i
    )
    for i in range(X_vif.shape[1])
]

print("\nVariance Inflation Factor:")
print(vif_data)

# Modelo original: tres variables
model_full = LinearRegression()
model_full.fit(X, y)

# Modelo reducido: eliminamos operating_hours
X_reduced = X.drop(columns=["operating_hours"])

model_reduced = LinearRegression()
model_reduced.fit(X_reduced, y)

# Comparar resultados
print("\nModelo completo:")
print("Intercept:", model_full.intercept_)
print("Coefficients:", model_full.coef_)

print("\nModelo reducido:")
print("Intercept:", model_reduced.intercept_)
print("Coefficients:", model_reduced.coef_)

# Comparar errores sobre los mismos datos
pred_full = model_full.predict(X)
pred_reduced = model_reduced.predict(X_reduced)

mae_full = mean_absolute_error(y, pred_full)
mae_reduced = mean_absolute_error(y, pred_reduced)

print("\nComparación MAE:")
print(f"Modelo completo: {mae_full:.2f}")
print(f"Modelo reducido: {mae_reduced:.2f}")