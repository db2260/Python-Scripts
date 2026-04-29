import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv("temp_calibration.csv")

x = df["measured"].values
T = df["temp"].values
y = df["reference"].values

T0 = 25  # reference temperature

# Feature matrix: [x, (T - T0)]
X = np.column_stack((x, T - T0))

# Fit model
model = LinearRegression()
model.fit(X, y)

a, c = model.coef_
b = model.intercept_

print(f"Model: y = {a:.6f}*x + {b:.6f} + {c:.6f}*(T - {T0})")

# Apply correction
def compensate(x_meas, temp):
    return a*x_meas + b + c*(temp - T0)

# Example
x_test = 2.05
temp_test = 50
y_corrected = compensate(x_test, temp_test)

print(f"Corrected value: {y_corrected:.6f}")

# --- Visualization ---
y_pred = model.predict(X)

plt.figure()
plt.scatter(T, y - x, label="Raw Error")
plt.scatter(T, y - y_pred, label="Corrected Error")
plt.xlabel("Temperature (°C)")
plt.ylabel("Error")
plt.title("Temperature Drift Compensation")
plt.legend()
plt.grid()
plt.show()