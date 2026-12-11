"""
Example with a short correlation length (~1 degree).

C_l = 1 / ((1 + l(l+1)/1e4) (1 + l(l+1)/2e4))

i.e. the polynomial in l(l+1) has roots at -1e4 and -2e4, which are in the
conical regime (lambda = -1/2 + i tau, tau ~ 100 and ~141).
"""
from smerfs.utils import analytic_cov

import numpy as np
import matplotlib.pyplot as pl

# (1 + k/1e4)(1 + k/2e4) = 1 + 1.5e-4 k + 5e-9 k^2, for k = l(l+1)
coeffs = (1.0, 1.5e-4, 5e-9)

# Correlation function
theta = np.linspace(0, 5, 500) # degrees
correl = analytic_cov(coeffs, np.cos(np.radians(theta)))

pl.plot(theta, correl)
pl.xlabel(r'$\theta$ [degrees]')
pl.ylabel(r'$C(\cos \theta)$')
pl.xlim(0, 5)
pl.ylim(0, None)
pl.savefig('correl_short.png', dpi=100)
