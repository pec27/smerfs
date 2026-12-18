"""
Covariances and filters for short correlation lengths, i.e. real roots in
l(l+1) that are large and negative (conical, tau ~ 100)
"""
from __future__ import print_function, division, unicode_literals, absolute_import
import numpy as np
import pytest
from smerfs import cov_covar
from smerfs.condition import gm_walkz
from smerfs.utils import analytic_cov

COEFFS = (1.0, 1.5e-4, 5e-9) # example_short_correl, roots at -1e4, -2e4

def _zpts(nz):
    """ Same points as gm_walkz (just below the equator to the pole) """
    return np.cos((np.arange(nz//2+1)[::-1]+0.5) * (np.pi/nz))

def test_cov_symmetric_positive():
    """ Covariance matrices are symmetric and positive definite, all the way to the pole """
    cov, cross_cov = cov_covar(_zpts(256), 256, COEFFS)
    assert np.isfinite(cov).all() and np.isfinite(cross_cov).all()

    c00, c01, c10, c11 = cov[...,0,0], cov[...,0,1], cov[...,1,0], cov[...,1,1]
    assert (c00 > 0).all()
    assert (c00*c11 - c01*c10 > 0).all()
    asym = np.max(np.abs(c01 - c10) / np.sqrt(c00*c11))
    print('max asymmetry', asym)
    assert asym < 1e-7

def test_cross_cov_sums_to_analytic():
    """
    Summing the m-modes of the cross-covariance (at equal phi) gives the
    covariance function at the angle between the z-points
    """
    theta = np.radians([91, 90, 60, 59, 20, 19, 11.6, 10.2, 6, 5, 2, 1]) # degrees
    m_max = 2000
    cov, cross_cov = cov_covar(np.cos(theta), m_max, COEFFS)
    weight = np.full(m_max+1, 2.0) # +m and -m
    weight[0] = 1.0
    total = np.dot(weight, cross_cov[:,:,0,0])
    expected = analytic_cov(COEFFS, np.cos(np.diff(theta)))
    err = np.max(np.abs(total - expected)) / analytic_cov(COEFFS, np.array([1.0]))[0]
    print('max abs diff / C(1)', err)
    assert err < 1e-9

def test_cross_cov_02deg():
    """
    As test_cross_cov_sums_to_analytic for a 0.2 degree correlation length
    (tau ~ 300, 424, where cosh(pi tau) overflows, so needs the scaled H)
    """
    coeffs = tuple(np.poly([-9e4, -1.8e5])[::-1] / (9e4*1.8e5))
    theta = np.radians([90, 89.9, 5, 4.97, 0.5, 0.49])
    m_max = 12000
    cov, cross_cov = cov_covar(np.cos(theta), m_max, coeffs)
    weight = np.full(m_max+1, 2.0) # +m and -m
    weight[0] = 1.0
    total = np.dot(weight, cross_cov[:,:,0,0])
    expected = analytic_cov(coeffs, np.cos(np.diff(theta)))
    err = np.max(np.abs(total - expected)) / analytic_cov(coeffs, np.array([1.0]))[0]
    print('max abs diff / C(1)', err)
    assert err < 1e-9

def test_filter_builds():
    """ State space decomposition succeeds (checks for non-finite values itself) """
    for nz in (16, 64, 256, 1024):
        gm_walkz(nz, 129, COEFFS)

def test_overflow_raises():
    """
    Too short a correlation length raises rather than returns garbage. With H
    scaled this is tau >~ 450, from F ~ exp(pi tau/2) at the equator (tau ~ 632 here)
    """
    k = 2e5 # roots at -k, -2k
    with pytest.raises(Exception, match='hypergeometric'):
        cov_covar(_zpts(512), 2, (1.0, 1.5/k, 0.5/k**2))

def test_truncate_poles():
    """
    Third order process (three conical roots) fails the Cholesky near the
    poles at high m, but succeeds when modes m >= nphi sin(theta) are dropped
    """
    roots = (-1e4, -1.5e4, -2e4)
    coeffs = tuple(np.poly(roots)[::-1] / np.prod(-np.array(roots)))
    nz, msize = 1024, 1025
    with pytest.raises(np.linalg.LinAlgError):
        gm_walkz(nz, msize, coeffs)
    trans, innovs = gm_walkz(nz, msize, coeffs, truncate_poles=True)
    # Mode m walked only while m < nphi sin(theta), zero after
    sin_t = np.sin((np.arange(nz//2+1)[::-1]+0.5) * (np.pi/nz))
    for m in (0, 300, 1024):
        n = (sin_t * (2*msize-2) > m).sum()
        assert (innovs[m, :n, 0, 0] > 0).all()
        assert not innovs[m, n:].any() and not trans[m, n-1:].any()
