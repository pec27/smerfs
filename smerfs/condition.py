"""
Build the coefficients for conditional sampling, e.g. g_m(z1) | g_m(z_1)
"""
from __future__ import print_function, division, unicode_literals, absolute_import
from numpy import float64, arange, pi, cos, sin, empty, zeros, transpose, isfinite, \
    dot, expand_dims
from time import time
from numpy.linalg import cholesky, inv, LinAlgError, det, eigvalsh
from scipy.linalg.lapack import dpotri
import numpy as np
from .cov import cov_covar
from .lib import inv_sym, cho, state_space, StateSpaceError

def _state_space_innovations(cov00, cov11, cov10):
    """
    Find the innovation matrix (J) and transition matrix (T)
    for a state space model

    X1 = dot(T,X0) + dot(J,W)

    where the W is an NxN matrix of complex standard normal variates and

    cov00_pq = E[X0_p* X0_q]
    cov10_pq = E[X1_p* X0_q]
    cov11_pq = E[X1_p* X1_q]

    where * denotes the complex conjugate.

    returns J, T
    """

    trans = dot(cov10, inv(cov00))
    
    A = cov11 - dot(cov10, trans.T)
    try:
        innov = cholesky(A)
    except LinAlgError:
        print('Could not make cholesky decomposition of')
        print(A)
        raise
    return innov, trans

def _state_space_innovations_all(cov, cross_cov, default_c=True):
    """
    Like state-space innovations but for a whole array (n,m,m) of 
    covariances and cross-covariances
    """
    M = cov.shape[-1]

    if M<=3 and default_c:
        innov, trans = state_space(cross_cov, cov)
        return trans, innov

    n = cross_cov.shape[0]
    innov = cov.copy()

    # Build the transition matrix
    trans = inv_sym(cov[:-1])
    cross_cov = expand_dims(cross_cov, axis=2) # (n,M,1,M)
    trans = (expand_dims(trans, axis=1)*cross_cov).sum(3) # (n,M,M)

    # Now the innovation matrix
    # The first step of the walk has no transition
    innov[1:] -= (cross_cov * expand_dims(trans, axis=1)).sum(3)

    # cholesky decomposition of innovation matrix
    innov = cho(innov)

    return trans, innov
    
def _log_state_space_failure(err, m, z_pts, cov, cross_cov, msize, log=None):
    """
    Print the matrices involved in a StateSpaceError (to log, or stdout if
    None), i.e. for the step z[i-1] -> z[i]
    """
    i = err.index
    with np.printoptions(precision=6, linewidth=120):
        print('State space failure at m=%d (msize=%d, nphi=%d): %s' % (m, msize, 2*msize-2, err.KINDS.get(err.kind, err.kind)), file=log)

        def describe(name, A):
            print(name, file=log)
            print(A, file=log)
            if not np.isfinite(A).all():
                print('  (contains non-finite values)', file=log)
                return
            sym = 0.5*(A + A.T)
            ev = eigvalsh(sym)
            # Asymmetry in correlation units, |A_ij - A_ji| / sqrt(A_ii A_jj)
            d = np.sqrt(np.abs(np.diag(A)))
            asym = (np.abs(A - A.T) / np.maximum(np.outer(d, d), 1e-300)).max()
            print('  eigenvalues of symmetric part', ev, ' max asymmetry |A_ij-A_ji|/sqrt(A_ii A_jj) %.2e' % asym, file=log)

        if i == 0:
            print('First point z[0]=%.10f (theta=%.6g rad)' % (z_pts[0], np.arccos(z_pts[0])), file=log)
            describe('Covariance z[0]', cov[0])
            return

        print('Step z[%d]=%.10f -> z[%d]=%.10f (of %d), theta %.6g -> %.6g rad' %
              (i-1, z_pts[i-1], i, z_pts[i], len(z_pts)-1, np.arccos(z_pts[i-1]), np.arccos(z_pts[i])), file=log)
        describe('Covariance z[%d]' % (i-1), cov[i-1])
        describe('Covariance z[%d]' % i, cov[i])
        print('Cross-covariance z[%d],z[%d]' % (i, i-1), file=log)
        print(cross_cov[i-1], file=log)
        if err.kind != 1 and np.isfinite(cov[i-1]).all():
            # Innovation matrix as built in C (from the upper triangles)
            C0 = np.triu(cov[i-1]) + np.triu(cov[i-1], 1).T
            C1 = np.triu(cov[i]) + np.triu(cov[i], 1).T
            T = np.dot(cross_cov[i-1], inv(C0))
            describe('Innovation matrix (cov[%d] - T cross^T)' % i, C1 - np.dot(T, cross_cov[i-1].T))

def gm_walkz(nz, msize, coeffs, dtype=float64, log=None, truncate_poles=False):
    """ 
    construct a filter for mode m as it walks down z in zpts, i.e.
    X[0] =             Q[0] W[0]
    X[1] = F[0] X[0] + Q[1] W[1]
    X[2] = F[1] X[1] + Q[2] W[2]
    etc.

    truncate_poles - if True, mode m is only walked while m < nphi sin(theta)
                     (nphi = 2 msize - 2), with zero F and Q (i.e. zero
                     amplitude) closer to the poles. This avoids the tiny
                     covariances of high m near the poles.
    """

    M = len(coeffs)-1
    
    # Equidistant points in theta (start at first point below equator and work up)
    theta = (arange(nz//2+1)[::-1]+0.5) * (pi/nz)
    z_pts = cos(theta)
    sin_t = sin(theta)


    # Calculate the coefficients of the walk
    t_start = time()
    t0 = t_start

    # space to store all these matrices
    innovs = zeros((msize,len(z_pts),M,M), dtype=dtype) 
    trans  = zeros((msize,len(z_pts)-1,M,M), dtype=dtype) 

    t0 = time()
    cov_all, cross_all = cov_covar(z_pts, msize-1, coeffs, log)
    cov_all, cross_all = cov_all.real, cross_all.real
    
    t1 = time()
    print('Built covariances [in %.3fs]'%(t1-t0), file=log)
    t0 = t1
    
    for m in range(msize):

        # Arrange the arrays so we can use numpy to simultaneously do the state-space transitions
        # Number of z points walked (sin_t decreases towards the pole)
        n = (sin_t * (2*msize-2) > m).sum() if truncate_poles else len(z_pts)
        cov = cov_all[m,:n]
        cross_cov = cross_all[m,:n-1]

        try:
            tran, innov = _state_space_innovations_all(cov, cross_cov)
        except StateSpaceError as err:
            # C code tells us which step failed and why
            _log_state_space_failure(err, m, z_pts, cov, cross_cov, msize, log)
            raise
        innovs[m,:n] = innov
        trans[m,:n-1] = tran

        check = isfinite(innovs[m]).all() and isfinite(trans[m]).all()
        if not check:
            raise Exception('At m=%d infinite values in innovs/trans matrices (perhaps use dtype=float64?)'%m)

    t1 = time()
    dt, t0 = t1-t0, t1
    print('Matrix decomposition [in %.3fs]'%dt, file=log)

    return trans, innovs

if __name__=='__main__':
    
    trans, innovs = gm_walkz(nz=512*1, msize=256*1, coeffs=(1.0,0.0,0.1))
