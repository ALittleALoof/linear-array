import numpy as np
import matplotlib.pyplot as plt

## Define constants
c = 3e8
f = 2.4e9
wavelength = c / f
d = wavelength / 2
f_s = 1e6 # Sample rate
f_d = 1e3 # LO offset
N = 1000
Nr = 9

aoa_degrees = np.random.randint(-90, 90)
aoa_rad = aoa_degrees / 180 * np.pi
snr = 10

## Set up incident signals

# Make base tone
def tone_generator():
    tx = np.exp(2j * np.pi * f_d / f_s * np.arange(N))
    return tx

tx = tone_generator()

plt.plot(np.asarray(tx))
plt.show()

# Steering vector
def steering(angle=aoa_rad):
    s = np.exp(2j * np.pi * d / wavelength * np.arange(Nr) * np.sin(angle))
    return s

s = steering()

# Steer the base tone
s  =  s.reshape(-1, 1)
tx = tx.reshape(1, -1)

X = s @ tx

for i in range(Nr):
    plt.plot(np.asarray(X[i,:]).squeeze())
plt.show()

# Add noise
def add_noise():
    noise = np.random.randn(Nr, N) + 1j * np.random.randn(Nr, N)
    snr_log_to_abs = 10 ** (-snr / 20) / np.sqrt(2)
    scaled_noise = snr_log_to_abs * noise
    Xn = X + scaled_noise
    return Xn

Xn = add_noise()

for i in range(Nr):
    plt.plot(np.asarray(Xn[i,:]).squeeze())
plt.show()

## Beamform to find max
theta_scan = np.linspace(-90, 90, 3601)
results = []
for i in theta_scan:
    i_rad = i / 180 * np.pi
    s = steering(i_rad)
    Xt = s.conj() @ Xn
    results.append(10 * np.log10(np.var(Xt)))

theta_max = theta_scan[np.argmax(results)]

fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
ax.plot(theta_scan / 180 * np.pi, results)
ax.plot([theta_max / 180 * np.pi], [np.max(results)],'ko')
ax.set_theta_zero_location('N')
ax.set_theta_direction(-1)
ax.set_rlabel_position(0)
ax.set_thetamin(-90)
ax.set_thetamax(90)
plt.show()

print(f"Found AOA: {theta_max}")
print(f"Actual AOA: {aoa_degrees}")