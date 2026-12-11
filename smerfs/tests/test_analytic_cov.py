""" testing analytic_cov (hypergeometric decomposition of the covariance) """
from __future__ import print_function, division, unicode_literals, absolute_import
import numpy as np
import pytest
from smerfs import partial_decomposition
from smerfs.utils import analytic_cov, analytic_cov_legendre

THETA = np.array([0, 1e-3, 0.01, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 90, 120, 179.99, 180.0]) # degrees
COS_THETA = np.cos(np.radians(THETA))

# Complex pair (example1), two conical roots (example_short_correl), three real roots
COEFFS = [(1.0, 0.0, 1e-4), (1.0, 1.5e-4, 5e-9), (1.0, 1e-2, 1e-5, 1e-9)]

def test_matches_legendre_sum():
    """ Against direct Legendre summation, where that has converged (C_l ~ l^-6) """
    coeffs = (1.0, 1e-2, 1e-5, 1e-9)
    c = analytic_cov(coeffs, COS_THETA)
    c_l = analytic_cov_legendre(coeffs, COS_THETA, lmax=30000)
    err = np.max(np.abs(c - c_l)) / c[0]
    print('max abs diff / C(1)', err)
    assert err < 1e-10

def test_limit_at_one():
    """ C(1) from the digamma limit is continuous with nearby points """
    for coeffs in COEFFS:
        c = analytic_cov(coeffs, np.cos(np.array([0.0, 1e-7])))
        print(coeffs, c)
        assert abs(c[1] - c[0]) < 1e-9 * abs(c[0])

def test_single_root():
    """ C_l = 1/(1 + k/100): C(1) diverges, elsewhere finite """
    c = analytic_cov((1.0, 1e-2), COS_THETA)
    assert c[0] == np.inf
    assert np.all(np.isfinite(c[1:]))

def test_mpmath():
    """ Against the same decomposition in high precision (skipped if mpmath unavailable) """
    mp = pytest.importorskip('mpmath')
    mp.mp.dps = 50
    for coeffs in COEFFS:
        try:
            roots = mp.polyroots([mp.mpf(v) for v in coeffs], maxsteps=200, extraprec=200, asc=True)
        except TypeError: # mpmath < 1.4 has no asc
            roots = mp.polyroots([mp.mpf(v) for v in reversed(coeffs)], maxsteps=200, extraprec=200)
        theta = THETA[1:] # exclude theta=0 (log divergence of each term)
        ref = []
        for t in theta:
            x = mp.cos(mp.radians(t) / 2)**2
            s = 0
            for k in roots:
                b = 1 / sum((n+1) * mp.mpf(c_n) * k**n for n, c_n in enumerate(coeffs[1:]))
                lam = -0.5 - mp.sqrt(0.25 + k)
                s -= b * mp.hyp2f1(-lam, lam + 1, 1, x) / (4 * mp.sin(mp.pi * lam))
            ref.append(float(mp.re(s)))
        ref = np.array(ref)
        c = analytic_cov(coeffs, np.cos(np.radians(theta)))
        err = np.max(np.abs(c - ref) / np.abs(ref))
        print(coeffs, 'max rel err vs mpmath', err)
        assert err < 1e-9
