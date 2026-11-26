
from sklearn.linear_model import LinearRegression
import pandas as pd

# Historical input data (features)
X = pd.DataFrame({
    "production_units": [300, 500, 700, 900, 1100]
})

# Known historical outcomes (target)
y = [4800, 6200, 7900, 9100, 10800]

# Create the model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Predict consumption for a new production level
X_new = pd.DataFrame({
    "production_units": [800]
})

prediction = model.predict(X_new)

print(f"Predicted consumption: {prediction[0]:.2f} kWh")
