"""
Utility functions (typically for comparing power spectra)
"""
from __future__ import print_function, division, unicode_literals, absolute_import
from numpy import arange, float64, inner, cumprod, flatnonzero, empty, pi, zeros, complex128, asarray, ascontiguousarray, sqrt, cosh, sin, tan, inf
from scipy.special import legendre_p_all, digamma
from .cov import partial_decomposition, lam_from_llp1
from .lib import chyp_c, hyp2f1_conical

def make_cl(coeffs, lmax):
    """ Calculate the C_l (spherical harmonic coeffs) up to l_max """
    M = len(coeffs) # Markov order of process
    C_l = empty((lmax+1, M), dtype=float64)
    llp1 = arange(lmax+1)  # Array of l(l+1)
    llp1 *= llp1 + 1 

    C_l[:,0] = 1.0
    for i in range(M-1):
        C_l[:,i+1] = llp1
        
    C_l = 1.0 / inner(cumprod(C_l, axis=1), coeffs)

    if C_l.min() <  0.0:
        print('C_l in', C_l.min(), C_l.max())
        l = flatnonzero(C_l<0)[0]
        raise Exception('At l=%d, C_l=%f. C_l must all be positive!'%(l, C_l[l]))
    return C_l

def analytic_cov(coeffs, cos_mu):
    """
    Evaluate the covariance function

    C(cos(mu)) := Sum      (2l+1) C_l P_l (cos(mu)) / 4 pi

                  l=0...inf

    for C_l = 1 / Sum_n c_n (l(l+1))^n. Using the partial fraction
    decomposition (see partial_decomposition)

    1 / Sum_n c_n k^n = Sum_i b_i / (k - k_i)

    with lam_i(lam_i+1) = k_i, this is

    C(cos(mu)) = -1/4 Sum_i b_i 2F1(-lam_i, lam_i+1; 1; cos^2(mu/2)) / sin(pi lam_i)

    (i.e. Legendre functions P_lam_i(-cos(mu))), with no truncation in l. Real
    roots k_i < -1/4 are conical (lam_i = -1/2 + i tau_i) and use
    hyp2f1_conical (scaled, so with no overflow at large tau_i).

    At cos(mu) = 1 each term diverges like log(1-z), but for two or more
    roots Sum_i b_i = 0 and the limit is

    C(1) = -1/(4 pi) Sum_i b_i [2 psi(lam_i+1) + pi cot(pi lam_i)]

    For a single root (len(coeffs)==2) C(1) is infinite.
    """
    x = 0.5 + 0.5 * asarray(cos_mu, dtype=float64) # cos^2(mu/2)
    at_one = x >= 1.0
    x_lt1 = ascontiguousarray(x[~at_one])

    b, k = partial_decomposition(coeffs) # residues and roots in l(l+1)

    correl = zeros(x.shape, dtype=complex128)
    for b_i, k_i in zip(b, k):
        lam = lam_from_llp1(k_i)
        # Exact comparison is deliberate: numpy.roots uses LAPACK's real Schur
        # form, where real eigenvalues come from 1x1 blocks with imaginary part
        # set to exactly 0. Only roots within ~sqrt(eps) of each other can
        # become a complex pair (ill-conditioned anyway), and then chyp_c
        # below is still valid. A tolerance would wrongly send a genuinely
        # complex root (and its complex residue) to the real-tau path.
        if k_i.imag == 0 and k_i.real < -0.25:
            # Conical, sin(pi lam) = -cosh(pi tau). Scaled function (m=0) is F pi/cosh(pi tau)
            tau = sqrt(-0.25 - k_i.real)
            f = -hyp2f1_conical(tau, 0, x_lt1, scaled=True) / pi
        else:
            f = chyp_c(complex(k_i), 0, x_lt1) / sin(pi * lam)

        correl[~at_one] -= 0.25 * b_i * f
        correl[at_one] -= (0.25 / pi) * b_i * (2 * digamma(lam + 1) + pi / tan(pi * lam))

    if len(k) == 1:
        correl[at_one] = inf

    return correl.real

def analytic_cov_legendre(coeffs,cos_mu, lmax=1000):
    """
    Evaluate the covariance function 

    C(cos(mu)) := Sum      (2l+1) C_l P_l (cos(mu)) / 4 pi
                  
                  l=0...lmax

    by direct summation of the Legendre polynomials (truncated at lmax, so
    slow to converge for short correlation lengths). See also analytic_cov.
    """

    # Make the C_l from the Markov coefficients
    C_l = make_cl(coeffs,lmax)
    # Coeffs excluding legendre poly, i.e. C_l * (2l+1) / 4 pi
    l_coeffs  = C_l * (2*arange(lmax+1)+1) * (0.25/pi)

    correl = zeros(len(cos_mu))
    for i,z in enumerate(cos_mu):
        Plz = legendre_p_all(lmax, z)[0]
        correl[i] = inner(Plz, l_coeffs)

    return correl

