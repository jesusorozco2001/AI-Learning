
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# 1. Localizar el dataset del proyecto anterior
project_root = Path(__file__).resolve().parents[2]

data_path = (
    project_root
    / "02-data-analysis"
    / "energy-consumption-analysis"
    / "data"
    / "factory_energy_daily.csv"
)

# 2. Cargar los datos
df = pd.read_csv(data_path)

# 3. Preparar las variables temporales
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# 4. Definir features (X)
feature_columns = [
    "production_units",
    "month",
    "day_of_week",
    "is_weekend",
]

X = df[feature_columns]

# 5. Definir target (y)
y = df["energy_kwh"]

# 6. Inspeccionar los datos
print("Primeras filas de X:")
print(X.head())

print("\nPrimeros valores de y:")
print(y.head())

print("\nDimensiones:")
print("X:", X.shape)
print("y:", y.shape)

print("\nColumnas de X:")
print(X.columns.tolist())

print("\nValores ausentes:")
print("X:", X.isna().sum().sum())
print("y:", y.isna().sum())

# 7. Dividir los datos respetando el orden temporal
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 8. Comprobar las dimensiones
print("\nDimensiones de los conjuntos:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# 9. Comprobar la separación temporal
print("\nÚltimo registro de entrenamiento:")
print(df.iloc[split_index - 1]["date"])

print("\nPrimer registro de prueba:")
print(df.iloc[split_index]["date"])

# 10. Crear el modelo
model = LinearRegression()

# 11. Entrenar con los datos históricos
model.fit(X_train, y_train)

# 12. Predecir el consumo de los días de prueba
predictions = model.predict(X_test)

# 13. Evaluar las predicciones
mae = mean_absolute_error(y_test, predictions)

print("\nEvaluación del modelo:")
print(f"MAE: {mae:.2f} kWh")

# 14. Comparar algunos valores reales y predichos
comparison = pd.DataFrame({
    "actual_kwh": y_test,
    "predicted_kwh": predictions,
})

comparison["absolute_error_kwh"] = (
    comparison["actual_kwh"] - comparison["predicted_kwh"]
).abs()

print("\nPrimeras 10 predicciones:")
print(comparison.head(10).round(2))

# 15. Crear una predicción de referencia (baseline)
baseline_prediction = y_train.mean()

baseline_predictions = [baseline_prediction] * len(y_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

print("\nComparación con el baseline:")
print(f"Baseline MAE: {baseline_mae:.2f} kWh")
print(f"Linear Regression MAE: {mae:.2f} kWh")

improvement = (baseline_mae - mae) / baseline_mae * 100

print(f"Mejora respecto al baseline: {improvement:.2f}%")
