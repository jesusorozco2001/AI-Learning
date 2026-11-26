import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

# 1. Generate synthetic data
np.random.seed(42)

production = np.arange(100, 1100, 50)

energy = (
    1000
    + 5 * production
    + 0.02 * production**2
    + np.random.normal(0, 500, len(production))
)

X = pd.DataFrame({"production": production})
y = energy

# 2. Linear Regression
linear_model = LinearRegression()
linear_model.fit(X, y)

linear_predictions = linear_model.predict(X)
linear_mae = mean_absolute_error(y, linear_predictions)

# 3. Polynomial Regression (degree 2)
polynomial_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("linear", LinearRegression())
])

polynomial_model.fit(X, y)

polynomial_predictions = polynomial_model.predict(X)
polynomial_mae = mean_absolute_error(y, polynomial_predictions)

# 4. Results
print("Linear Regression")
print(f"MAE: {linear_mae:.2f}")
print(f"Intercept: {linear_model.intercept_:.2f}")
print(f"Coefficient: {linear_model.coef_[0]:.2f}")

print("\nPolynomial Regression")
print(f"MAE: {polynomial_mae:.2f}")

print("\nPolynomial coefficients:")
print(polynomial_model.named_steps["linear"].coef_)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

degrees = [1, 2, 3, 5, 10]

print("\nComparison of polynomial degrees:")

for degree in degrees:
    model = Pipeline([
        ("poly", PolynomialFeatures(
            degree=degree,
            include_bias=False
        )),
        ("linear", LinearRegression())
    ])

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_predictions)
    test_mae = mean_absolute_error(y_test, test_predictions)

    print(
        f"Degree {degree}: "
        f"Train MAE = {train_mae:.2f} | "
        f"Test MAE = {test_mae:.2f}"
    )

    from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("linear", LinearRegression())
])

kf = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(
    model,
    X,
    y,
    cv=kf,
    scoring="neg_mean_absolute_error"
)

mae_scores = -scores

print("MAE for each fold:", mae_scores.round(2))
print("Mean MAE:", mae_scores.mean().round(2))
print("Standard deviation:", mae_scores.std().round(2))