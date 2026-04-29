import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

# --- Simulated input (replace with oscilloscope data) ---
fs = 1e6  # Sampling frequency (1 MHz)
t = np.arange(0, 0.01, 1/fs)

# Signal + noise
signal = 0.1 * np.sin(2 * np.pi * 10000 * t)   # 10 kHz tone
noise = np.random.normal(0, 0.01, len(t))     # Gaussian noise
data = signal + noise

# --- FFT (basic) ---
fft_vals = np.fft.fft(data)
freqs = np.fft.fftfreq(len(data), 1/fs)

# Take only positive frequencies
mask = freqs > 0
freqs = freqs[mask]
fft_vals = fft_vals[mask]

# Convert to magnitude
fft_mag = np.abs(fft_vals) / len(data)

# --- Power Spectral Density using Welch (better for noise) ---
f_psd, psd = welch(data, fs, nperseg=1024)

# Convert to dB scale
psd_db = 10 * np.log10(psd)

# --- RMS Noise Calculation ---
noise_rms = np.sqrt(np.mean(data**2))

print(f"RMS Noise: {noise_rms:.6f} V")

# --- Plot ---
plt.figure()
plt.semilogx(f_psd, psd_db)
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (dB/Hz)")
plt.title("Noise Spectrum (Welch Method)")
plt.grid()
plt.show()