import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

## Variables
f = 2.4e9
fs = 1e6
fd = 1e4
N = 2000
Ne = 20
snr = 10
Ns = 3

## Constants
c = 3e8
wavelength = c / f
d = wavelength / 2

## Noise covariance measurement
snr_abs = 10 ** (-snr / 20) / np.sqrt(2)
noise = lambda: snr_abs * (np.random.randn(Ne, N) + 1j * np.random.randn(Ne, N))
s_n = noise()

phi = np.cov(s_n)
phi_diag = np.diag(phi)
noise_var = np.real(np.mean(phi_diag))
print(f"Noise variance: {noise_var}")

## Random directions
N_phase = np.random.rand(Ns,1) * 180 - 90
N_freq = np.random.rand(Ns,1) * fd

## Construct received signals
# Need signals from each entity to have different frequencies
# Otherwise signals will be correlated and reduce the rank of your signal subspace
# What happens if signals are identical chirps that arrive at different times...? Probably uncorrelated enough that it still works...?
x = noise().reshape(Ne, -1)

for i in range(Ns):
    s = np.exp(2j * np.pi * np.arange(N) / fs * N_freq[i])
    s = s.reshape(1, -1)
    randphase = np.random.rand(1) * np.pi * 2
    steering = np.exp(2j * np.pi * np.sin(N_phase[i] * np.pi / 180) * d / wavelength * np.arange(Ne))
    steering = steering.reshape(-1, 1)
    x += steering @ s

## Find number of signals
covar = np.cov(x)

eigenvalues, eigenvectors = np.linalg.eig(covar)
eigenvectors = np.transpose(eigenvectors)
noise_margin = 1.2
signal_eigvals = sum(eigenvalues > noise_margin * noise_var)

## Construct noise subspace list of eigenvectors
signal_eigvecs = []
for i in range(Ne):
    if np.real(eigenvalues[i]) < noise_margin * noise_var:
        signal_eigvecs.append(eigenvectors[i,:])
eigvec_covar = np.transpose(signal_eigvecs) @ np.conj(signal_eigvecs)
eigenvalues = np.real(eigenvalues)

## Set up MUSIC and evaluate
music_range = np.linspace(-90,90,36001)
music_value = []
for i in music_range:
    steering = np.exp(-2j * np.pi * np.sin(i * np.pi / 180) * np.arange(Ne) * d / wavelength)
    denom = np.transpose(steering) @ eigvec_covar @ np.conj(steering)
    music_value.append(10*np.log10(1 / np.real(denom)))
print(f"Estimated signals: {signal_eigvals}")
print(f"      Eigenvalues: {eigenvalues}")
print(f"   Actual signals: {Ns}")
print(f"    Actual angles: {np.transpose(N_phase)}")

## Find peaks
peak_range, _ = find_peaks(music_value)
peak_range = peak_range.tolist()
peak_value = []
for i in peak_range:
    peak_value.append(music_value[i].tolist())
peaks = list(zip(peak_value, peak_range))
peaks = sorted(peaks, key=lambda x: x[0], reverse=True)
peaks = peaks[0:signal_eigvals]
peak_value = [item[0] for item in peaks]
peak_range = [item[1] for item in peaks]

## Imagine if you will...
fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
ax.plot(music_range * np.pi / 180, music_value)
for i in range(np.min([signal_eigvals, len(peak_range)])):
    ax.plot(music_range[peak_range[i]] * np.pi/180, peak_value[i], 'ro')
ax.set_theta_zero_location('N')
ax.set_theta_direction(-1)
ax.set_rlabel_position(0)
ax.set_thetamin(-90)
ax.set_thetamax(90)

plt.show()