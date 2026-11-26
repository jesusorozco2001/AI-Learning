import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# 1. Crear dataset de ejemplo
df = pd.DataFrame({
    "production_units": [
        500, 700, 600, 900, 800,
        650, 750, 1000, 850, 950,
        550, 720, 880, 920, 680
    ],
    "temperature": [
        15.2, 18.1, None, 20.5, 19.0,
        16.5, 17.8, 22.0, 21.0, None,
        14.5, 18.5, 20.0, 21.5, 17.0
    ],
    "machine_type": [
        "A", "B", "A", "C", "B",
        "A", None, "C", "B", "C",
        "A", "B", "C", "C", "A"
    ],
    "energy_kwh": [
        5800, 7500, 6400, 9800, 8700,
        6900, 8100, 11200, 9300, 10500,
        6100, 7900, 9700, 10800, 7200
    ]
})


# 2. Separar X e y
X = df.drop(columns="energy_kwh")
y = df["energy_kwh"]


# 3. Separar variables numéricas y categóricas
numeric_features = [
    "production_units",
    "temperature"
]

categorical_features = [
    "machine_type"
]


# 4. Crear Pipeline numérico
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 5. Crear Pipeline categórico
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 6. Combinar transformaciones
preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# 7. Crear Pipeline completo
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])


# 8. Dividir datos
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 9. Entrenar y predecir
model.fit(X_train, y_train)

predictions = model.predict(X_test)


# 10. Evaluar
mae = mean_absolute_error(y_test, predictions)

print("Predicciones:", predictions.round(2))
print("Valores reales:", y_test.values)
print(f"MAE: {mae:.2f} kWh")


# 11. Comprobar el preprocesamiento
X_train_processed = model.named_steps[
    "preprocessor"
].transform(X_train)

print("\nDimensiones originales:", X_train.shape)
print("Dimensiones transformadas:", X_train_processed.shape)

# Inspeccionar el imputador numérico
numeric_imputer = (
    model.named_steps["preprocessor"]
    .named_transformers_["numeric"]
    .named_steps["imputer"]
)

print("\nMedianas aprendidas:")
print(numeric_imputer.statistics_)


# Inspeccionar el escalador
scaler = (
    model.named_steps["preprocessor"]
    .named_transformers_["numeric"]
    .named_steps["scaler"]
)

print("\nMedias aprendidas por StandardScaler:")
print(scaler.mean_)


# Inspeccionar las categorías aprendidas
encoder = (
    model.named_steps["preprocessor"]
    .named_transformers_["categorical"]
    .named_steps["encoder"]
)

print("\nCategorías aprendidas:")
print(encoder.categories_)