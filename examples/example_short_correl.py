"""
Examples with a short correlation length (~1 degree).

M=2: C_l = 1 / ((1 + l(l+1)/1e4) (1 + l(l+1)/2e4))
M=3: C_l = 1 / ((1 + l(l+1)/1e4) (1 + l(l+1)/1.5e4) (1 + l(l+1)/2e4))

i.e. the polynomials in l(l+1) have roots at -1e4, (-1.5e4), -2e4, which are
in the conical regime (lambda = -1/2 + i tau, tau ~ 100, (~122), ~141).

M=2, 0.2 degrees: roots at -9e4, -1.8e5 (tau ~ 300, 424), needing a finer grid.
M=3, 0.2 degrees: roots at -9e4, -1.35e5, -1.8e5 (tau ~ 300, 367, 424).
"""
import sys
import numpy as np
import matplotlib.pyplot as pl
from numpy.polynomial import polynomial as P
from smerfs import build_filter
from smerfs.utils import analytic_cov

def coeffs_from_roots(roots):
    """ coeffs (c_0=1, c_1, ...) of prod_i (1 - k/root_i), for k = l(l+1) """
    c = P.polyfromroots(roots)
    return tuple(float(x) for x in c / c[0])

# (1 + k/1e4)(1 + k/2e4) = 1 + 1.5e-4 k + 5e-9 k^2
# (name, coeffs, nz, output file). nphi=2*nz so regular pixels at equator
examples = [('M=2', coeffs_from_roots([-1e4, -2e4]), 1024, 'res_short.png'),
            ('M=3', coeffs_from_roots([-1e4, -1.5e4, -2e4]), 1024, 'res_short_m3.png'),
            ('M=2, 0.2 deg', coeffs_from_roots([-9e4, -1.8e5]), 4096, 'res_short_02deg.png'),
            ('M=3, 0.2 deg', coeffs_from_roots([-9e4, -1.35e5, -1.8e5]), 4096, 'res_short_02deg_m3.png')]

# Correlation functions (normalised, C(1) differs a lot between examples)
theta = np.linspace(0, 3, 600) # degrees
for name, coeffs, _, _ in examples:
    C = analytic_cov(coeffs, np.cos(np.radians(theta)))
    pl.plot(theta, C / C[0], label=name + r', $C(1)=%.0f$' % C[0])
pl.xlabel(r'$\theta$ [degrees]')
pl.ylabel(r'$C(\cos \theta) / C(1)$')
pl.xlim(0, 3)
pl.ylim(0, None)
pl.legend(frameon=False)
pl.savefig('correl_short.png', dpi=100)

# Build the filters and make realisations
for name, coeffs, nz, fname in examples:
    print(name, 'coeffs', coeffs)
    # For M=3 the covariances of high m near the poles are too small to
    # decompose, so drop modes m >= nphi sin(theta)
    sf = build_filter(nz=nz, nphi=2*nz, coeffs=coeffs, dtype=np.float64, log=sys.stdout,
                      truncate_poles=(len(coeffs) > 3))
    res = sf.create_realisation() # shape (nz, nphi)

    pl.figure(figsize=(10, 5))
    pl.imshow(res, extent=(0, 360, 180, 0))
    pl.xlabel(r'$\phi$ [degrees]')
    pl.ylabel(r'$\theta$ [degrees]')
    pl.title(name)
    pl.colorbar()
    pl.savefig(fname, dpi=100)
