import pyvisa
import numpy as np
import matplotlib.pyplot as plt

# Connect to oscilloscope
rm = pyvisa.ResourceManager()
scope = rm.open_resource('USB0::0x0699::0x0363::C065089::INSTR')

# Identify instrument
print(scope.query("*IDN?"))

# Configure waveform transfer
scope.write("DATA:SOURCE CH1")        # Channel 1
scope.write("DATA:ENC RPB")           # Binary encoding
scope.write("DATA:WIDTH 1")           # 1 byte per sample
scope.write("DATA:START 1")
scope.write("DATA:STOP 1000")

# Get waveform preamble (scaling factors)
ymult = float(scope.query("WFMPRE:YMULT?"))
yzero = float(scope.query("WFMPRE:YZERO?"))
yoff  = float(scope.query("WFMPRE:YOFF?"))
xincr = float(scope.query("WFMPRE:XINCR?"))

# Read raw waveform data
scope.write("CURVE?")
raw = scope.read_raw()

# Remove header (Tektronix-style)
header_len = 2 + int(raw[1:2])
data = raw[header_len:-1]

# Convert to numpy array
waveform = np.frombuffer(data, dtype=np.uint8)

# Convert to voltage
voltage = (waveform - yoff) * ymult + yzero

# Create time axis
time = np.arange(len(voltage)) * xincr

# Plot waveform
plt.plot(time, voltage)
plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Oscilloscope Capture")
plt.grid()
plt.show()

# Save data
np.savetxt("waveform.csv", np.column_stack((time, voltage)), delimiter=",")

# Close connection
scope.close()