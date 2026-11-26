import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error


# Dataset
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

X = df[
    ["production_units", "temperature", "operating_hours"]
]

y = df["energy_kwh"]


# 1. Linear Regression
ols = LinearRegression()
ols.fit(X, y)


# 2. Ridge
ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=10))
])

ridge.fit(X, y)


# 3. Lasso
lasso = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(alpha=10, max_iter=10000))
])

lasso.fit(X, y)


# 4. Comparar coeficientes
results = pd.DataFrame({
    "variable": X.columns,
    "OLS": ols.coef_,
    "Ridge": ridge.named_steps["model"].coef_,
    "Lasso": lasso.named_steps["model"].coef_
})

print("\nCoefficients:")
print(results.round(3))


# 5. Comparar MAE
pred_ols = ols.predict(X)
pred_ridge = ridge.predict(X)
pred_lasso = lasso.predict(X)

print("\nMAE:")
print(f"OLS:   {mean_absolute_error(y, pred_ols):.2f}")
print(f"Ridge: {mean_absolute_error(y, pred_ridge):.2f}")
print(f"Lasso: {mean_absolute_error(y, pred_lasso):.2f}")

from sklearn.linear_model import Ridge

alphas = [0.001, 0.01, 0.1, 1, 10, 100]

print("\nRidge - comparison of alpha values:")

for alpha in alphas:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=alpha))
    ])

    model.fit(X, y)
    predictions = model.predict(X)
    mae = mean_absolute_error(y, predictions)

    print(f"Alpha: {alpha:<7} MAE: {mae:.2f}")