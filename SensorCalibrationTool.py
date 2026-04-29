import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Load data
df = pd.read_csv("calibration_data.csv")
x = df["measured"].values
y = df["reference"].values

# --- Calibration model (linear) ---
def model(x, a, b):
    return a * x + b

# Fit model
params, _ = curve_fit(model, x, y)
a, b = params

print(f"Calibration: y = {a:.6f}x + {b:.6f}")

# Apply calibration
y_calibrated = model(x, a, b)

# --- Error metrics ---
error = y_calibrated - y
rmse = np.sqrt(np.mean(error**2))
max_error = np.max(np.abs(error))

print(f"RMSE: {rmse:.6f}")
print(f"Max Error: {max_error:.6f}")

# --- Plot ---
plt.figure()
plt.scatter(x, y, label="Raw Data")
plt.plot(x, y_calibrated, label="Calibrated Fit")
plt.xlabel("Measured")
plt.ylabel("Reference")
plt.title("Sensor Calibration")
plt.legend()
plt.grid()
plt.show()