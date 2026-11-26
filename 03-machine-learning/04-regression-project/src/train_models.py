
from pathlib import Path
from pyexpat import model
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


# ==========================================
# 1. LOAD DATA
# ==========================================

project_root = Path(__file__).resolve().parents[2]

data_path = (
    project_root
    / "04-regression-project"
    / "data"
    / "raw"
    / "cleaned_data"
    / "Turbine_data_R80711_2013-2018_F95.csv"
)

df = pd.read_csv(data_path)

# Convert timestamps
df["Date_time"] = pd.to_datetime(df["Date_time"], utc=True)

# Sort chronologically
df = df.sort_values(by="Date_time")


# ==========================================
# 2. DATA CLEANING
# ==========================================

# Identify duplicated timestamps
duplicated_timestamps = df["Date_time"].duplicated(keep=False)

# Remove duplicated timestamps
df_clean = df[~duplicated_timestamps].copy()


# ==========================================
# 3. DEFINE FEATURES AND TARGET
# ==========================================

X = df_clean[["Ws_avg"]]
y = df_clean["P_avg"]


# ==========================================
# 4. SPLIT DATA
# ==========================================

# 70% train / 30% remaining
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.3,
    shuffle=False
)

# 15% validation / 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    shuffle=False
)


# ==========================================
# 5. TRAIN MODEL
# ==========================================

ols = LinearRegression()

ols.fit(X_train, y_train)


# ==========================================
# 6. VALIDATION PREDICTIONS
# ==========================================

y_val_pred = ols.predict(X_val)

# ==========================================
# 7. INSPECT DATA AND MODEL
# ==========================================
print("TRAIN:", X_train.shape)
print("VALIDATION:", X_val.shape)
print("TEST:", X_test.shape)

print("Intercept:", ols.intercept_)
print("Coefficient:", ols.coef_)

# ==========================================
# 8. MODEL EVALUATION
# ==========================================
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Calculate MAE
mae = mean_absolute_error(y_val, y_val_pred)

# Calculate RMSE
rmse = mean_squared_error(y_val, y_val_pred) ** 0.5

print("\nVALIDATION RESULTS")
print("MAE:", mae)
print("RMSE:", rmse)

# ==========================================
# 9. RESIDUAL ANALYSIS
# ==========================================
import matplotlib.pyplot as plt

# Calculate residuals
residuals = y_val - y_val_pred

# Create scatter plot
# plt.scatter(
#     X_val["Ws_avg"],
#     residuals,
#     s=1,
#     alpha=0.5
# )

# # Add horizontal reference line at zero
# plt.axhline(y=0, linestyle="--")

# plt.xlabel("Wind Speed (m/s)")
# plt.ylabel("Residuals (kW)")
# plt.title("Residuals vs Wind Speed")
# plt.show()

from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

# ==========================================
# 9. POLYNOMIAL REGRESSION (DEGREE 2)
# ==========================================

# Create polynomial model
polynomial_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("linear", LinearRegression())
])

# Train model
polynomial_model.fit(X_train, y_train)

# Predict validation data
y_val_poly_pred = polynomial_model.predict(X_val)


# ==========================================
# 10. POLYNOMIAL MODEL EVALUATION
# ==========================================

# Calculate MAE
mae_poly = mean_absolute_error(y_val, y_val_poly_pred)

# Calculate RMSE
rmse_poly = mean_squared_error(y_val, y_val_poly_pred) ** 0.5

print("\nPOLYNOMIAL REGRESSION RESULTS")
print("MAE:", mae_poly)
print("RMSE:", rmse_poly)


# ==========================================
# 11. MODEL COMPARISON
# ==========================================

print("\nMODEL COMPARISON")
print(f"Linear Regression MAE: {mae:.2f}")
print(f"Polynomial Regression MAE: {mae_poly:.2f}")

print(f"Linear Regression RMSE: {rmse:.2f}")
print(f"Polynomial Regression RMSE: {rmse_poly:.2f}")

# Create comparison DataFrame
df_comparison = pd.DataFrame({
    "Wind_speed": X_val["Ws_avg"].values,    # .values
    "Actual_power": y_val.values,
    "Linear_prediction": y_val_pred,
    "Polynomial_prediction": y_val_poly_pred
})


# Sort by wind speed
df_comparison = df_comparison.sort_values(by="Wind_speed")

# Actual observations
# plt.scatter(
#     df_comparison["Wind_speed"],
#     df_comparison["Actual_power"],
#     s=5,
#     alpha=0.5,
#     label="Actual power"
# )

# Linear regression
# plt.plot(
#     df_comparison["Wind_speed"],
#     df_comparison["Linear_prediction"],
#     label="Linear regression"
# )

# # Polynomial regression
# plt.plot(
#     df_comparison["Wind_speed"],
#     df_comparison["Polynomial_prediction"],
#     label="Polynomial regression"
# )

# plt.xlabel("Wind Speed (m/s)")
# plt.ylabel("Power (kW)")
# plt.title("Actual vs Predicted Power")
# plt.legend()
# plt.show()

# ==========================================
# 12. OTHER DEGREES OF POLYNOMIAL REGRESSION
# ==========================================

degrees = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

results = []

for degree in degrees:

    # 1. Create polynomial pipeline
    model = Pipeline([
        ("poly", PolynomialFeatures(
            degree=degree,
            include_bias=False
        )),
        ("linear", LinearRegression())
    ])

    # 2. Train model
    model.fit(X_train, y_train)

    # 3. Predict train and validation
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    # 4. Calculate MAE
    train_mae = mean_absolute_error(y_train, train_pred)
    val_mae = mean_absolute_error(y_val, val_pred)

    # 5. Store results
    results.append({
        "Degree": degree,
        "Train_MAE": train_mae,
        "Validation_MAE": val_mae
    })

df_results = pd.DataFrame(results)
print(df_results)

# ==========================================
# 13. WE CHOOSE DEGREE 5
# ==========================================

degree_5 = Pipeline([
        ("poly", PolynomialFeatures(
            degree=5,
            include_bias=False
        )),
        ("linear", LinearRegression())
    ])

# 2. Train model
degree_5.fit(X_train, y_train)

# 3. Predict train and validation
train_d5 = degree_5.predict(X_train)
val_d5 = degree_5.predict(X_val)

# 4. Calculate MAE
train_d5_mae = mean_absolute_error(y_train, train_d5)
val_d5_mae = mean_absolute_error(y_val, val_d5)
train_d5_rmse = mean_squared_error(y_train, train_d5) ** 0.5
val_d5_rmse = mean_squared_error(y_val, val_d5) ** 0.5
residuals_d5_val = y_val - val_d5

print(f"\nDEGREE 5 POLYNOMIAL REGRESSION RESULTS")
print(f"Train MAE: {train_d5_mae}")
print(f"Validation MAE: {val_d5_mae}")
print(f"Train RMSE: {train_d5_rmse}")
print(f"Validation RMSE: {val_d5_rmse}")

# plt.scatter(X_val["Ws_avg"], residuals_d5_val, s=5, alpha=0.5)
# plt.axhline(y=0, linestyle="--")
# plt.xlabel("Wind Speed (m/s)")
# plt.ylabel("Residuals (kW)")
# plt.title("Degree 5 - Residuals vs Wind Speed")
# plt.show()

# ==========================================
# 14. TESTING THE FINAL MODEL 
# ==========================================

test_d5 = degree_5.predict(X_test)

test_d5_mae = mean_absolute_error(y_test, test_d5)
test_d5_rmse = mean_squared_error(y_test, test_d5) ** 0.5
residuals_d5_test = y_test - test_d5

print(f"\nDEGREE 5 POLYNOMIAL REGRESSION TEST RESULTS")
print(f"Test MAE: {test_d5_mae}")
print(f"Test RMSE: {test_d5_rmse}")

# plt.scatter(X_val["Ws_avg"], residuals_d5_test, s=5, alpha=0.5)
# plt.axhline(y=0, linestyle="--")
# plt.xlabel("Wind Speed (m/s)")
# plt.ylabel("Residuals (kW)")
# plt.title("Degree 5 - Residuals vs Wind Speed")
# plt.show()

# ==========================================
# 15. MULTIVARIABLE
# ==========================================

correlation_matrix = df_clean[
["Ws_avg", "Ds_avg", "Yt_avg", "P_avg"]
].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix)

# ==========================================
# B EXPERIMENT -> Ws_avg + Ds_avg
# ==========================================

X_b = df_clean[["Ws_avg", "Ds_avg"]]

X_train_b, X_temp_b, y_train_b, y_temp_b = train_test_split(
    X_b, y,
    test_size=0.3,
    shuffle=False
)

X_val_b, X_test_b, y_val_b, y_test_b = train_test_split(
    X_temp_b, y_temp_b,
    test_size=0.5,
    shuffle=False
)

results_b = []

for degree_b in degrees:

    model_b = Pipeline([
        ("poly", PolynomialFeatures(
            degree=degree_b,
            include_bias=False
        )),
        ("linear", LinearRegression())
    ])

    # 2. Train model
    model_b.fit(X_train_b, y_train_b)

    # 3. Predict train and validation
    train_pred_b = model_b.predict(X_train_b)
    val_pred_b = model_b.predict(X_val_b)

    # 4. Calculate MAE
    train_mae_b = mean_absolute_error(y_train_b, train_pred_b)
    val_mae_b = mean_absolute_error(y_val_b, val_pred_b)

    # 5. Store results
    results_b.append({
        "Degree": degree_b,
        "Train_MAE": train_mae_b,
        "Validation_MAE": val_mae_b
    })

df_results_b = pd.DataFrame(results_b)
# print(df_results_b)

# ==========================================
# C EXPERIMENT -> Ws_avg + Yt_avg
# ==========================================

X_c = df_clean[["Ws_avg", "Yt_avg"]]

X_train_c, X_temp_c, y_train_c, y_temp_c = train_test_split(
    X_c, y,
    test_size=0.3,
    shuffle=False
)

X_val_c, X_test_c, y_val_c, y_test_c = train_test_split(
    X_temp_c, y_temp_c,
    test_size=0.5,
    shuffle=False
)

results_c = []

for degree_c in degrees:

    model_c = Pipeline([
        ("poly", PolynomialFeatures(
            degree=degree_c,
            include_bias=False
        )),
        ("linear", LinearRegression())
    ])

    # 2. Train model
    model_c.fit(X_train_c, y_train_c)

    # 3. Predict train and validation
    train_pred_c = model_c.predict(X_train_c)
    val_pred_c = model_c.predict(X_val_c)

    # 4. Calculate MAE
    train_mae_c = mean_absolute_error(y_train_c, train_pred_c)
    val_mae_c = mean_absolute_error(y_val_c, val_pred_c)

    # 5. Store results
    results_c.append({
        "Degree": degree_c,
        "Train_MAE": train_mae_c,
        "Validation_MAE": val_mae_c
    })

df_results_c = pd.DataFrame(results_c)
# print(df_results_c)

# ==========================================
# D EXPERIMENT -> Ds_avg + Yt_avg
# ==========================================

X_d = df_clean[["Ds_avg", "Yt_avg"]]

X_train_d, X_temp_d, y_train_d, y_temp_d = train_test_split(
    X_d, y,
    test_size=0.3,
    shuffle=False
)

X_val_d, X_test_d, y_val_d, y_test_d = train_test_split(
    X_temp_d, y_temp_d,
    test_size=0.5,
    shuffle=False
)

results_d = []

for degree_d in degrees:

    model_d = Pipeline([
        ("poly", PolynomialFeatures(
            degree=degree_d,
            include_bias=False
        )),
        ("linear", LinearRegression())
    ])

    # 2. Train model
    model_d.fit(X_train_d, y_train_d)

    # 3. Predict train and validation
    train_pred_d = model_d.predict(X_train_d)
    val_pred_d = model_d.predict(X_val_d)

    # 4. Calculate MAE
    train_mae_d = mean_absolute_error(y_train_d, train_pred_d)
    val_mae_d = mean_absolute_error(y_val_d, val_pred_d)

    # 5. Store results
    results_d.append({
        "Degree": degree_d,
        "Train_MAE": train_mae_d,
        "Validation_MAE": val_mae_d
    })

df_results_d = pd.DataFrame(results_d)
# print(df_results_d)

# ==========================================
# E EXPERIMENT -> Ws_avg + Ds_avg + Yt_avg
# ==========================================

X_e = df_clean[["Ws_avg", "Ds_avg", "Yt_avg"]]

X_train_e, X_temp_e, y_train_e, y_temp_e = train_test_split(
    X_e, y,
    test_size=0.3,
    shuffle=False
)

X_val_e, X_test_e, y_val_e, y_test_e = train_test_split(
    X_temp_e, y_temp_e,
    test_size=0.5,
    shuffle=False
)

# results_e = []

# for degree_e in degrees:

#     model_e = Pipeline([
#         ("poly", PolynomialFeatures(
#             degree=degree_e,
#             include_bias=False
#         )),
#         ("linear", LinearRegression())
#     ])

#     # 2. Train model
#     model_e.fit(X_train_e, y_train_e)

#     # 3. Predict train and validation
#     train_pred_e = model_e.predict(X_train_e)
#     val_pred_e = model_e.predict(X_val_e)

#     # 4. Calculate MAE
#     train_mae_e = mean_absolute_error(y_train_e, train_pred_e)
#     val_mae_e = mean_absolute_error(y_val_e, val_pred_e)

#     # 5. Store results
#     results_e.append({
#         "Degree": degree_e,
#         "Train_MAE": train_mae_e,
#         "Validation_MAE": val_mae_e
#     })

# df_results_e = pd.DataFrame(results_e)
# print(df_results_e)


degree_6_e = Pipeline([
        ("poly", PolynomialFeatures(
            degree=6,
            include_bias=False
        )),
        ("linear", LinearRegression())
    ])

# 2. Train model
degree_6_e.fit(X_train_e, y_train_e)

# 3. Predict train and validation
train_d6_e = degree_6_e.predict(X_train_e)
val_d6_e = degree_6_e.predict(X_val_e)

# 4. Calculate MAE
train_d6_e_mae = mean_absolute_error(y_train_e, train_d6_e)
val_d6_e_mae = mean_absolute_error(y_val_e, val_d6_e)
train_d6_e_rmse = mean_squared_error(y_train_e, train_d6_e) ** 0.5
val_d6_e_rmse = mean_squared_error(y_val_e, val_d6_e) ** 0.5
residuals_d6_e_val = y_val_e - val_d6_e

test_d6_e = degree_6_e.predict(X_test_e)

test_d6_e_mae = mean_absolute_error(y_test_e, test_d6_e)
test_d6_e_rmse = mean_squared_error(y_test_e, test_d6_e) ** 0.5
residuals_d6_e_test = y_test_e - test_d6_e


# print(f"\nDEGREE 6 POLYNOMIAL REGRESSION TRAIN RESULTS")
# print(f"Train MAE: {train_d6_e_mae}")
# print(f"Train RMSE: {train_d6_e_rmse}")
# print(f"\nDEGREE 6 POLYNOMIAL REGRESSION VALIDATION RESULTS")
# print(f"Validation MAE: {val_d6_e_mae}")
# print(f"Validation RMSE: {val_d6_e_rmse}")
# print(f"\nDEGREE 6 POLYNOMIAL REGRESSION TEST RESULTS")
# print(f"Test MAE: {test_d6_e_mae}")
# print(f"Test RMSE: {test_d6_e_rmse}")

# ==========================================
# REGULARIZATION - RIDGE
# ==========================================
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso

alphas = [0.001, 0.01, 0.1, 1, 10, 100]

results_ridge = []

for alpha in alphas:

    ridge_model = Pipeline([
        ("poly", PolynomialFeatures(
            degree=6,
            include_bias=False
        )),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha))
    ])

#     ridge_model.fit(X_train_e, y_train_e)

#     train_ridge_pred = ridge_model.predict(X_train_e)
#     val_ridge_pred = ridge_model.predict(X_val_e)

#     train_ridge_mae = mean_absolute_error(y_train_e, train_ridge_pred)
#     val_ridge_mae = mean_absolute_error(y_val_e, val_ridge_pred)
#     train_ridge_rmse = mean_squared_error(y_train_e, train_ridge_pred) ** 0.5
#     val_ridge_rmse = mean_squared_error(y_val_e, val_ridge_pred) ** 0.5
#     residuals_ridge_val = y_val_e - val_ridge_pred

#     results_ridge.append({
#             "Alpha": alpha,
#             "Train_MAE": train_ridge_mae,
#             "Validation_MAE": val_ridge_mae,
#             "Train_RMSE": train_ridge_rmse,
#             "Validation_RMSE": val_ridge_rmse
#         })
    
# df_results_ridge = pd.DataFrame(results_ridge)
# print(df_results_ridge)

# test_ridge_pred = ridge_model.predict(X_test_e)
# test_ridge_mae = mean_absolute_error(y_test_e, test_ridge_pred)
# test_ridge_rmse = mean_squared_error(y_test_e, test_ridge_pred) ** 0.5
# residuals_ridge_test = y_test_e - test_ridge_pred

# print(f"\nRIDGE TRAIN RESULTS")
# print(f"Train MAE: {train_ridge_mae}")
# print(f"Train RMSE: {train_ridge_rmse}")
# print(f"\nRIDGE VALIDATION RESULTS")
# print(f"Validation MAE: {val_ridge_mae}")
# print(f"Validation RMSE: {val_ridge_rmse}")
# print(f"\nRIDGE TEST RESULTS")
# print(f"Test MAE: {test_ridge_mae}")
# print(f"Test RMSE: {test_ridge_rmse}")

# # plt.scatter(X_val["Ws_avg"], residuals_ridge_test, s=5, alpha=0.5)
# plt.scatter(X_val["Ws_avg"], residuals_ridge_val, s=5, alpha=0.5)
# plt.axhline(y=0, linestyle="--")
# plt.xlabel("Wind Speed (m/s)")
# plt.ylabel("Residuals (kW)")
# plt.title("Ridge - Residuals vs Wind Speed")
# plt.show()

# pipeline_1 = Pipeline([
#         ("poly", PolynomialFeatures(
#             degree=6,
#             include_bias=False
#         )),
#         ("scaler", StandardScaler()),
#         ("ridge", Ridge(alpha=0.001))
#     ])

# pipeline_2 = Pipeline([
#         ("poly", PolynomialFeatures(
#             degree=6,
#             include_bias=False
#         )),
#         ("scaler", StandardScaler()),
#         ("linear", LinearRegression())
#     ])

# pipeline_1.fit(X_train_e, y_train_e)
# pipeline_2.fit(X_train_e, y_train_e)

# ridge_coefs = pipeline_1.named_steps["ridge"].coef_
# linear_coefs = pipeline_2.named_steps["linear"].coef_
# feature_names = pipeline_1.named_steps["poly"].get_feature_names_out()

# coefs = {
#     "Feature": feature_names,
#     "Ridge_Coefficients": ridge_coefs,
#     "Linear_Coefficients": linear_coefs
# }

# results_coefs = pd.DataFrame(coefs)
# print("\nCOEFFICIENTS COMPARISON")
# print(results_coefs)

# ==========================================
# REGULARIZATION - LASSO
# ==========================================

results_lasso = []

for alpha in alphas:

    lasso_model = Pipeline([
        ("poly", PolynomialFeatures(
            degree=6,
            include_bias=False
        )),
        ("scaler", StandardScaler()),
        ("lasso", Lasso(alpha=alpha, max_iter=100000, tol=1e-3, selection='cyclic'))
    ])

#     lasso_model.fit(X_train_e, y_train_e)

#     train_lasso_pred = lasso_model.predict(X_train_e)
#     val_lasso_pred = lasso_model.predict(X_val_e)

#     train_lasso_mae = mean_absolute_error(y_train_e, train_lasso_pred)
#     val_lasso_mae = mean_absolute_error(y_val_e, val_lasso_pred)
#     train_lasso_rmse = mean_squared_error(y_train_e, train_lasso_pred) ** 0.5
#     val_lasso_rmse = mean_squared_error(y_val_e, val_lasso_pred) ** 0.5
#     residuals_lasso_val = y_val_e - val_lasso_pred

#     results_lasso.append({
#             "Alpha": alpha,
#             "Train_MAE": train_lasso_mae,
#             "Validation_MAE": val_lasso_mae,
#             "Train_RMSE": train_lasso_rmse,
#             "Validation_RMSE": val_lasso_rmse
#         })
    
# df_results_lasso = pd.DataFrame(results_lasso)
# print(df_results_lasso)

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# # Crear el modelo
# model_dt = DecisionTreeRegressor(
#     max_depth=8,
#     random_state=42
# )

# # Entrenar
# model_dt.fit(X_train_e, y_train_e)

# # Predecir
# y_pred_tree = model_dt.predict(X_val_e)

# # Evaluar
# mae_tree = mean_absolute_error(y_val_e, y_pred_tree)
# rmse_tree = root_mean_squared_error(y_val_e, y_pred_tree)

# print(f"MAE decision tree: {mae_tree:.2f} kW")
# print(f"RMSE decision tree: {rmse_tree:.2f} kW")

# Trying with many depths

# depths = [1, 2, 3, 4, 5, 6, 8, 10, 15, None]

# results_tree = []

# for depth in depths:

#     model_tree = DecisionTreeRegressor(
#         max_depth=depth,
#         random_state=42
#     )

#     model_tree.fit(X_train_e, y_train_e)

#     pred_train_tree = model_tree.predict(X_train_e)
#     pred_val_tree = model_tree.predict(X_val_e)

#     mae_train_tree = mean_absolute_error(y_train_e, pred_train_tree)
#     mae_val_tree = mean_absolute_error(y_val_e, pred_val_tree)

#     results_tree.append({
#         "depth": depth,
#         "train_mae": mae_train_tree,
#         "val_mae": mae_val_tree
#     })

# results_tree = pd.DataFrame(results_tree)
# print("\nDECISION TREE RESULTS")
# print(results_tree)

# from sklearn.tree import plot_tree
# import matplotlib.pyplot as plt

# plt.figure(figsize=(24, 12))

# plot_tree(
#     model_dt,
#     feature_names=X_train_e.columns.tolist(),
#     filled=True,
#     rounded=True,
#     max_depth=3,
# )

# plt.show()

# importances = pd.DataFrame({
#     "Feature": X_train_e.columns,
#     "Importance": model_dt.feature_importances_
# })

# importances = importances.sort_values(
#     by="Importance",
#     ascending=False
# )

# print(importances)

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# # Crear el modelo
# model_rf = RandomForestRegressor(
#     n_estimators=100,
#     max_depth=8,
#     random_state=42,
#     n_jobs=-1    # permite utilizar todos los núcleos disponibles del procesador para acelerar el entrenamiento.        
# )

# # Entrenar
# model_rf.fit(X_train_e, y_train_e)

# # Predecir
# y_pred_rf = model_rf.predict(X_val_e)

# # Evaluar
# mae_rf = mean_absolute_error(y_val_e, y_pred_rf)
# rmse_rf = root_mean_squared_error(y_val_e, y_pred_rf)

# print(f"MAE: {mae_rf:.2f} kW")
# print(f"RMSE: {rmse_rf:.2f} kW")

# results_rf = []

# n_estimators_values = [10, 25, 50, 100, 200, 500]

# for n in n_estimators_values:

#     model = RandomForestRegressor(
#         n_estimators=n,
#         max_depth=8,
#         random_state=42,
#         n_jobs=-1
#     )

#     model.fit(X_train_e, y_train_e)

#     pred_train = model.predict(X_train_e)
#     pred_val = model.predict(X_val_e)

#     mae_train = mean_absolute_error(y_train_e, pred_train)
#     mae_val = mean_absolute_error(y_val_e, pred_val)

#     results_rf.append({
#         "n_estimators": n,
#         "train_mae": mae_train,
#         "val_mae": mae_val
#     })

# results_rf = pd.DataFrame(results_rf)
# print("\nDRANDOM FOREST RESULTS")
# print(results_rf)

# depths = [3, 5, 8, 10, 15, None]

# results_rf_depth = []

# for depth in depths:

#     model = RandomForestRegressor(
#         n_estimators=100,
#         max_depth=depth,
#         random_state=42,
#         n_jobs=-1
#     )

#     model.fit(X_train_e, y_train_e)

#     pred_train = model.predict(X_train_e)
#     pred_val = model.predict(X_val_e)

#     mae_train = mean_absolute_error(y_train_e, pred_train)
#     mae_val = mean_absolute_error(y_val_e, pred_val)

#     results_rf_depth.append({
#         "depth": depth,
#         "train_mae": mae_train,
#         "val_mae": mae_val
#     })

# results_rf_depth = pd.DataFrame(results_rf_depth)
# print("\nRANDOM FOREST RESULTS (by Depth)")
# print(results_rf_depth)

# max_features_values = [1, 2, 3, 1.0]

# results_rf_feature = []

# for feature in max_features_values:

#     model = RandomForestRegressor(
#         n_estimators=100,
#         max_depth=8,
#         max_features=feature,
#         random_state=42,
#         n_jobs=-1
#     )

#     model.fit(X_train_e, y_train_e)

#     pred_train = model.predict(X_train_e)
#     pred_val = model.predict(X_val_e)

#     mae_train = mean_absolute_error(y_train_e, pred_train)
#     mae_val = mean_absolute_error(y_val_e, pred_val)

#     results_rf_feature.append({
#         "max_features": feature,
#         "train_mae": mae_train,
#         "val_mae": mae_val
#     })

# results_rf_feature = pd.DataFrame(results_rf_feature)
# print("\nRANDOM FOREST RESULTS (by Max Features)")
# print(results_rf_feature)

# model_rf = RandomForestRegressor(
#     n_estimators=100,
#     max_depth=8,
#     max_features=2,
#     random_state=42,
#     n_jobs=-1
# )

# model_rf.fit(X_train_e, y_train_e)

# importances_rf = pd.DataFrame({
#     "Feature": X_train_e.columns,
#     "Importance": model_rf.feature_importances_
# })

# importances_rf = importances_rf.sort_values(
#     by="Importance",
#     ascending=False
# )

# print(importances_rf)

# import pandas as pd
# from sklearn.inspection import permutation_importance

# result = permutation_importance(
#     model_rf,
#     X_val_e,
#     y_val_e,
#     scoring="neg_mean_absolute_error",
#     n_repeats=5,
#     random_state=42,
#     n_jobs=-1
# )

# importance_df = pd.DataFrame({
#     "Feature": X_val_e.columns,
#     "Importance_MAE": result.importances_mean,
#     "Std": result.importances_std
# })

# importance_df = importance_df.sort_values(
#     by="Importance_MAE",
#     ascending=False
# )

# print(importance_df)

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# model_gb = GradientBoostingRegressor(
#     n_estimators=100,
#     learning_rate=0.1,
#     max_depth=3,
#     random_state=42
# )

# # Entrenar
# model_gb.fit(X_train_e, y_train_e)

# # Predecir en validación
# y_pred_gb = model_gb.predict(X_val_e)

# # Evaluar
# mae_gb = mean_absolute_error(y_val_e, y_pred_gb)
# rmse_gb = root_mean_squared_error(y_val_e, y_pred_gb)

# print(f"MAE: {mae_gb:.2f} kW")
# print(f"RMSE: {rmse_gb:.2f} kW")

# learning_rates = [0.01, 0.05, 0.1, 0.2, 0.3]
# n_estimators_values = [25, 50, 100, 200, 300, 500]
# depths = [1, 2, 3, 4, 5, 6]
# results_gb_lr = []

# for depth in depths:

#     model = GradientBoostingRegressor(
#         n_estimators=500,
#         learning_rate=0.1,
#         max_depth=depth,
#         random_state=42
#     )

#     model.fit(X_train_e, y_train_e)

#     pred_train = model.predict(X_train_e)
#     pred_val = model.predict(X_val_e)

#     mae_train = mean_absolute_error(y_train_e, pred_train)
#     mae_val = mean_absolute_error(y_val_e, pred_val)

#     results_gb_lr.append({
#         "max_depth": depth,
#         "train_mae": mae_train,
#         "val_mae": mae_val
#     })

# results_gb_lr = pd.DataFrame(results_gb_lr)
# print("\nGRADIENT BOOSTING RESULTS (by Max Depth)")
# print(results_gb_lr)

# subsample_values = [0.5, 0.7, 0.8, 0.9, 1.0]
# results_gb_subsample = []

# for subsample in subsample_values:
#     model_gb = GradientBoostingRegressor(
#         n_estimators=500,
#         learning_rate=0.1,
#         max_depth=6,
#         subsample=subsample,
#         random_state=42
#     )

#     model_gb.fit(X_train_e, y_train_e)

#     pred_train = model_gb.predict(X_train_e)
#     pred_val = model_gb.predict(X_val_e)

#     mae_train = mean_absolute_error(y_train_e, pred_train)
#     mae_val = mean_absolute_error(y_val_e, pred_val)

#     results_gb_subsample.append({
#         "subsample": subsample,
#         "train_mae": mae_train,
#         "val_mae": mae_val
#     })

# results_gb_subsample = pd.DataFrame(results_gb_subsample)
# print("\nGRADIENT BOOSTING RESULTS (by Subsample)")
# print(results_gb_subsample)


# ----------------------------------------------
#  XGBoost
from xgboost import XGBRegressor

# depths = [2, 3, 4, 5, 6, 8, 10]
# results_xgb_subsample = []
# lambda_values = [0, 0.1, 1, 5, 10, 50, 100]
# alpha_values = [0, 0.01, 0.1, 1, 5, 10, 50, 100]

# for alphas in alpha_values:
#     model_xgb = XGBRegressor(
#     n_estimators=500,
#     learning_rate=0.05,
#     max_depth=6,
#     subsample=0.9,
#     colsample_bytree=0.9,   # proporción de variables utilizadas por el árbol
#     reg_lambda=1,
#     reg_alpha=alphas,  
#     objective="reg:squarederror",  # función de pérdida que queremos optimizar
#     random_state=42,
#     n_jobs=-1   # núcleos del procesador utilizados
# )

#     model_xgb.fit(X_train_e, y_train_e)

#     pred_train = model_xgb.predict(X_train_e)
#     y_pred_xgb = model_xgb.predict(X_val_e)

#     mae_train = mean_absolute_error(y_train_e, pred_train)
#     mae_val = mean_absolute_error(y_val_e, y_pred_xgb)

#     results_xgb_subsample.append({
#         "reg_alpha": alphas,
#         "train_mae": mae_train,
#         "val_mae": mae_val
#     })

# results_xgb_subsample = pd.DataFrame(results_xgb_subsample)
# print("\nXGBOOST RESULTS")
# print(results_xgb_subsample)

#----------------------------------------------
# COMPARACIÓN DE MODELOS en TEST
from sklearn.metrics import r2_score

models = {
    "Ridge Polynomial": Pipeline([
        ("poly", PolynomialFeatures(degree=6, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=0.001))
    ]),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        max_features=2,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.9,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1,
        reg_alpha=0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}

results = []

for name, model in models.items():

    # Train the model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# # Create comparison DataFrame
# results_df = pd.DataFrame(results)

# # Sort by MAE
# results_df = results_df.sort_values("MAE")
# print("\nMODEL COMPARISON ON TEST SET")
# print(results_df.to_string(index=False))

# import matplotlib.pyplot as plt

# # MAE comparison
# plt.figure(figsize=(10, 5))

# plt.bar(results_df["Model"], results_df["MAE"])

# plt.title("Model comparison - Test MAE")
# plt.ylabel("MAE (kW)")
# plt.xlabel("Model")
# plt.xticks(rotation=25)
# plt.grid(axis="y", alpha=0.3)

# plt.tight_layout()
# plt.show()


# We investigate why the error is so high in the test set
# Temporal ranges
splits = {
    "Train": X_train,
    "Validation": X_val,
    "Test": X_test
}

for name, X in splits.items():
    print(f"\n{name}")
    print("Start:", X.index.min())
    print("End:", X.index.max())
    print("Number of observations:", len(X))

datasets = {
    "Train": (X_train, y_train),
    "Validation": (X_val, y_val),
    "Test": (X_test, y_test)
}

for name, (X, y) in datasets.items():

    print(f"\n{name}")

    data = X.copy()
    data["P_avg"] = y

    print(data.describe().round(2))

    # Train the selected Random Forest model
rf_model = models["Random Forest"]

# Predictions
y_val_pred = rf_model.predict(X_val)
y_test_pred = rf_model.predict(X_test)

# Create analysis DataFrames
val_errors = pd.DataFrame({
    "Ws_avg": X_val["Ws_avg"],
    "Actual": y_val,
    "Predicted": y_val_pred
})

test_errors = pd.DataFrame({
    "Ws_avg": X_test["Ws_avg"],
    "Actual": y_test,
    "Predicted": y_test_pred
})

# Calculate absolute errors
val_errors["Absolute_Error"] = abs(
    val_errors["Actual"] - val_errors["Predicted"]
)

test_errors["Absolute_Error"] = abs(
    test_errors["Actual"] - test_errors["Predicted"]
)

# Define wind speed intervals
bins = [0, 4, 6, 8, 10, 12, 15, 20]

val_errors["Wind_Range"] = pd.cut(
    val_errors["Ws_avg"], bins=bins
)

test_errors["Wind_Range"] = pd.cut(
    test_errors["Ws_avg"], bins=bins
)

# Calculate MAE for each wind speed interval
val_mae = val_errors.groupby(
    "Wind_Range", observed=False
)["Absolute_Error"].mean()

test_mae = test_errors.groupby(
    "Wind_Range", observed=False
)["Absolute_Error"].mean()

comparison = pd.DataFrame({
    "Validation_MAE": val_mae,
    "Test_MAE": test_mae
})

print(comparison.round(2))