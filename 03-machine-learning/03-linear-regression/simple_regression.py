import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

# Datos de producción y consumo
data = {
    "production_units": [100, 200, 300, 400, 500],
    "energy_kwh": [1600, 2400, 3700, 4300, 5700]
}

df = pd.DataFrame(data)

# Separar variables predictoras y objetivo
X = df[["production_units"]]
y = df["energy_kwh"]

# Crear el modelo
model = LinearRegression()

# Entrenar el modelo
model.fit(X, y)

# Obtener parámetros
print("Intercepto:", model.intercept_)
print("Pendiente:", model.coef_[0])

# Representar los datos reales
plt.scatter(
    X["production_units"],
    y,
    label="Datos reales"
)

# Representar la recta de regresión
plt.plot(
    X["production_units"],
    model.predict(X),
    color="red",
    label="Regresión lineal"
)

plt.xlabel("Production units")
plt.ylabel("Energy consumption (kWh)")
plt.title("Simple Linear Regression")
plt.legend()
plt.grid()
plt.show()

# Obtener predicciones sobre los datos de entrenamiento
predictions = model.predict(X)

# Calcular residuos
residuals = y - predictions

# Calcular suma de errores cuadrados
sse = (residuals ** 2).sum()

# Mostrar resultados
results = pd.DataFrame({
    "actual": y,
    "predicted": predictions,
    "residual": residuals
})

print("\nComparación:")
print(results.round(2))

print(f"\nSSE: {sse:.2f}")