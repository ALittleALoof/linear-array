import numpy as np
import matplotlib.pyplot as plt
import numpy.random as rand
from numpy import pi


## Variables
f = 2.4e9
Na = 10
snr = 10
Nj = 1
snr_j = 5
fd = 1e3
fs = 1e6
N = 10000

## Constants
c = 3e8
wavelength = c / f
d = wavelength / 2

## Make noise-generating function
noise = lambda: (10 ** (-snr / 20) / np.sqrt(2)) * (rand.randn(N, Na) + 1j * rand.randn(N, Na))

## Generate passive sense of environment
x = noise()
for i in range(Nj):
    rand_angle = (rand.random() - 1/2) * pi