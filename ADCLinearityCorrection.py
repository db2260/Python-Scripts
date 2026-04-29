import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# Load calibration data
df = pd.read_csv("adc_calibration.csv")

vin = df["input_voltage"].values
code = df["adc_code"].values

# --- Build correction function ---
# Map ADC code -> true voltage
correction_fn = interp1d(code, vin, kind='linear', fill_value="extrapolate")

# --- Apply correction to new data ---
raw_adc = np.array([100, 200, 300, 400])
corrected_voltage = correction_fn(raw_adc)

print("Raw ADC:", raw_adc)
print("Corrected Voltage:", corrected_voltage)

# --- Evaluate linearity ---
# Ideal fit
ideal_fit = np.polyfit(code, vin, 1)
ideal_line = np.polyval(ideal_fit, code)

# INL calculation
inl = vin - ideal_line

# Plot
plt.figure()
plt.plot(code, vin, 'o', label="Measured")
plt.plot(code, ideal_line, label="Ideal Fit")
plt.xlabel("ADC Code")
plt.ylabel("Input Voltage")
plt.title("ADC Transfer Curve")
plt.legend()
plt.grid()
plt.show()

plt.figure()
plt.plot(code, inl)
plt.xlabel("ADC Code")
plt.ylabel("INL (V)")
plt.title("Integral Nonlinearity")
plt.grid()
plt.show()