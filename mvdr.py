import numpy as np
import matplotlib.pyplot as plt
import numpy.random as rand
from numpy import pi


## Variables
f = 2.4e9
Na = 100
snr = 10
Nj = 2
snr_j = 10
fd = 1e3
fs = 1e6
N = 10000

## Constants
c = 3e8
wavelength = c / f
d = wavelength / 2

## Make noise-generating function
noise = lambda snr=snr: (10 ** (-snr / 20) / np.sqrt(2)) * (rand.randn(Na, N) + 1j * rand.randn(Na, N))
jammer_noise = lambda snr=snr: (10 ** (-snr / 20) / np.sqrt(2)) * (rand.randn(1, N) + 1j * rand.randn(1, N))

steering = lambda angle: np.exp(2j * pi * d / wavelength * np.arange(Na) * np.sin(angle))
basewave = lambda: np.exp(2j * pi * fd / fs * np.arange(N))

jammer_received = lambda snr=snr, angle=0: steering(angle).reshape(-1, 1) @ jammer_noise(snr).reshape(1, -1)

## Generate jammer(s)
jammer_angles = (rand.random(Nj) - 1/2) * pi

def generate_jammer():
    x = noise(snr)
    for i in range(Nj):
        random_angle = jammer_angles[i]
        x += jammer_received(snr_j, random_angle)
    return x

x = generate_jammer()

# for i in range(Na):
#     plt.plot(x[i,:])
# plt.show()

## Calculate environment covariance
jam_cov = np.cov(x)
jam_cov_inv = np.linalg.inv(jam_cov)

## Define weight finder
def weight_finder(angle):
    steer = steering(angle).reshape(-1, 1)
    numerator = jam_cov_inv @ steer
    denominator = np.transpose(np.conj(steer)) @ numerator
    return numerator / denominator

## Generate test signal
signal_angle = (rand.random(1) - 1/2) * pi
def generate_signal():
    x = generate_jammer()
    x += steering(-signal_angle).reshape(-1, 1) @ basewave().reshape(1, -1)
    return x

x = generate_signal()

## Define power in direction
angles = np.linspace(-90, 90, 3601)
power = []
for angle in angles:
    angle_rad = angle * pi / 180
    weights = weight_finder(angle_rad)
    x_temp = weights.reshape(1, -1) @ x
    power.append(10 * np.log10(np.real(np.cov(x_temp))))

print(f"Jammer angle: {jammer_angles * 180 / pi}")
print(f"Source angle: {signal_angle * 180 / pi}")
fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
ax.plot(angles / 180 * np.pi, power)
ax.set_theta_zero_location('N')
ax.set_theta_direction(-1)
ax.set_rlabel_position(0)
ax.set_thetamin(-90)
ax.set_thetamax(90)
plt.show()