""" testing the conical (lam = -1/2 + i tau) hypergeometric function """
from __future__ import print_function, division, unicode_literals, absolute_import
import numpy as np
import pytest
from smerfs import chyp_c, hyp2f1_conical

# smerfs uses z = (1 -+ cos theta)/2 in [0,1]. Points either side of the
# switch to the psi-expansion (z >= 0.75)
ZPTS = np.array([0.0, 0.1, 0.4, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999])
CASES = [(tau, m) for tau in (0.0, 0.3, 1.0, 5.0, 10.0) for m in (0, 1, 3, 10, 25)]

def test_conical_real_dtype():
    """ Output is real, same shape as z """
    f = hyp2f1_conical(2.0, 3, ZPTS)
    assert f.dtype == np.float64
    assert f.shape == ZPTS.shape

def test_conical_matches_chyp_c():
    """ Same as the real part of the general function at lam(lam+1) = -(1/4+tau^2) """
    for tau, m in CASES:
        f = hyp2f1_conical(tau, m, ZPTS)
        g = chyp_c(complex(-(0.25 + tau*tau), 0.0), m, ZPTS).real
        err = np.max(np.abs(f - g) / np.abs(g))
        print('tau=%.2f m=%d max rel err vs chyp_c %.2e' % (tau, m, err))
        # Different switch points between direct series and psi expansion
        # (hyp2f1_conical: z >= 0.75 and tau^2 (1-z) <= CONICAL_PSI_MAX); chyp_c
        # (EPS = 1e-13, direct series up to z = 0.99) is the less accurate, ~2e-12
        assert err < 1e-11

def test_conical_domain():
    """ z outside [0,1) (or NaN), or overflow, raise rather than hang or return garbage """
    for z in (-1.0, -0.5, -1e-300, 1.0, 1.5, np.nan, np.inf):
        with pytest.raises(Exception):
            hyp2f1_conical(2.0, 0, np.array([0.5, z]))
    with pytest.raises(Exception):
        hyp2f1_conical(400.0, 0, np.array([0.99])) # F ~ 1e510

def test_conical_symmetric_in_tau():
    """ F(1/2-i tau, 1/2+i tau; 1+m; z) is even in tau """
    for tau, m in CASES:
        assert np.array_equal(hyp2f1_conical(tau, m, ZPTS), hyp2f1_conical(-tau, m, ZPTS))

def test_conical_small_z():
    """ Leading terms of the series, F = 1 + ab z/c + O(z^2), ab = 1/4 + tau^2 """
    z = np.array([0.0, 1e-12, 1e-10])
    for tau, m in CASES:
        f = hyp2f1_conical(tau, m, z)
        expected = 1.0 + (0.25 + tau*tau) * z / (1.0 + m)
        assert np.max(np.abs(f - expected)) < 1e-14

def test_conical_contiguous():
    """
    Gauss contiguous relation in c (DLMF 15.5.18) with a+b=1, c=1+m:
    c(c-1)(z-1) F(c-1) + c(c-1-(2c-2)z) F(c) + (c^2 - c + ab) z F(c+1) = 0
    """
    ab = lambda tau: 0.25 + tau*tau
    for tau, m in CASES:
        if m == 0:
            continue
        c = 1.0 + m
        Fm, F0, Fp = [hyp2f1_conical(tau, k, ZPTS) for k in (m-1, m, m+1)]
        t1 = c*(c-1)*(ZPTS-1)*Fm
        t2 = c*(c-1-(2*c-2)*ZPTS)*F0
        t3 = (c*c - c + ab(tau))*ZPTS*Fp
        scale = np.abs(t1) + np.abs(t2) + np.abs(t3)
        err = np.max(np.abs(t1 + t2 + t3) / scale)
        print('tau=%.2f m=%d contiguous residual %.2e' % (tau, m, err))
        assert err < 1e-11

def test_conical_mpmath():
    """ Against mpmath's arbitrary precision hyp2f1 (skipped if mpmath unavailable) """
    mp = pytest.importorskip('mpmath')
    for tau, m in CASES:
        f = hyp2f1_conical(tau, m, ZPTS)
        ref = np.array([float(mp.re(mp.hyp2f1(0.5 - 1j*tau, 0.5 + 1j*tau, 1 + m, z))) for z in ZPTS])
        err = np.max(np.abs(f - ref) / np.abs(ref))
        print('tau=%.2f m=%d max rel err vs mpmath %.2e' % (tau, m, err))
        assert err < 1e-13 # worst ~1e-14 (small m, tau ~ 10)

# Large tau (short correlation lengths), supported for tau < 150. F grows like ~exp(2 tau sqrt(z)),
# reaching ~1e130 at tau=100
TAU_LARGE = 100.0
M_LARGE = (0, 1, 3, 10, 25, 50, 100, 200)

def _mpmath_conical(mp, tau, m, zpts):
    return np.array([float(mp.re(mp.hyp2f1(0.5 - 1j*tau, 0.5 + 1j*tau, 1 + m, z))) for z in zpts])

def test_conical_tau100_series():
    """ tau=100 against mpmath for z < 0.75, where the direct series is always used """
    mp = pytest.importorskip('mpmath')
    zpts = np.array([0.0, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.74])
    for m in M_LARGE:
        f = hyp2f1_conical(TAU_LARGE, m, zpts)
        ref = _mpmath_conical(mp, TAU_LARGE, m, zpts)
        err = np.max(np.abs(f - ref) / np.abs(ref))
        print('tau=%.0f m=%d max rel err vs mpmath %.2e' % (TAU_LARGE, m, err))
        assert err < 1e-12

def test_conical_tau100_near_one():
    """
    tau=100 against mpmath for 0.75 <= z < 1, either side of the switch to
    the psi-expansion at tau^2 (1-z) = CONICAL_PSI_MAX = 2, i.e. z = 0.9998
    """
    mp = pytest.importorskip('mpmath')
    zpts = np.array([0.76, 0.8, 0.85, 0.9, 0.95, 0.99, 0.998, 0.999, 0.99979, 0.99981, 0.9999, 0.99999])
    for m in M_LARGE:
        f = hyp2f1_conical(TAU_LARGE, m, zpts)
        ref = _mpmath_conical(mp, TAU_LARGE, m, zpts)
        err = np.max(np.abs(f - ref) / np.abs(ref))
        print('tau=%.0f m=%d max rel err vs mpmath %.2e' % (TAU_LARGE, m, err))
        assert err < 1e-12 # worst ~1e-13

def _log_scale(tau, m):
    """ log S_m for the scaled function, log(m!^2/|gamma(m+1/2+i tau)|^2) """
    from scipy.special import gammaln, loggamma
    return 2*gammaln(m+1) - 2*loggamma(m + 0.5 + 1j*tau).real

def test_conical_scaled():
    """ Scaled = unscaled / S_m, where both are representable (tau <~ 200) """
    z = np.array([0.0, 0.3, 0.5, 0.8, 0.95, 0.99, 0.999, 0.99999])
    for tau in (10.0, 100.0, 200.0):
        for m in (0, 1, 3, 30, 300, 2000):
            f = hyp2f1_conical(tau, m, z, scaled=True)
            g = hyp2f1_conical(tau, m, z) * np.exp(-_log_scale(tau, m))
            err = np.max(np.abs(f - g) / np.abs(g))
            print('tau=%g m=%d max rel diff %.1e' % (tau, m, err))
            assert err < 3e-10

def test_conical_scaled_mpmath():
    """ Scaled function at large tau (unscaled overflows), for z in [1/2,1) as used by cov_covar """
    mp = pytest.importorskip('mpmath')
    z = np.array([0.5, 0.8, 0.99, 0.99999])
    tau = 424.0
    T = mp.mpf(tau)
    for m in (0, 1, 30, 2000):
        f = hyp2f1_conical(tau, m, z, scaled=True)
        ls = 2*mp.loggamma(m+1) - 2*mp.re(mp.loggamma(m + 0.5 + 1j*T))
        ref = np.array([float(mp.re(mp.hyp2f1(0.5 - 1j*T, 0.5 + 1j*T, 1 + m, mp.mpf(v))) * mp.exp(-ls)) for v in z])
        err = np.max(np.abs(f - ref) / np.abs(ref))
        print('tau=%g m=%d max rel err %.1e' % (tau, m, err))
        assert err < 1e-9

def test_conical_series_tail_near_one():
    """
    Direct series close to z=1 (s = tau^2 (1-z) above CONICAL_PSI_MAX), where
    the terms decay slowly (ratio -> z): the stopping rule bounds the whole
    tail, and the small terms are summed separately, else the error is
    ~ EPS tau^2/s (was ~2e-9 at tau=424, s=10). Now limited by ~eps pi tau
    from the scaling.
    """
    mp = pytest.importorskip('mpmath')
    for tau in (100.0, 424.0):
        T = mp.mpf(tau)
        for m in (0, 1):
            s = np.array([2.5, 5.0, 11.0, 15.0, 30.0])
            z = 1 - s/tau**2
            f = hyp2f1_conical(tau, m, z, scaled=True)
            ls = 2*mp.loggamma(m+1) - 2*mp.re(mp.loggamma(m + mp.mpf(1)/2 + 1j*T))
            ref = np.array([float(mp.re(mp.hyp2f1(0.5-1j*T, 0.5+1j*T, 1+m, mp.mpf(v))) * mp.exp(-ls)) for v in z])
            err = np.max(np.abs(f - ref) / np.abs(ref))
            print('tau=%g m=%d max rel err %.1e' % (tau, m, err))
            assert err < 1e-12
