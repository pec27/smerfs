#include <complex.h>
#include <math.h>
#include <stdlib.h>

int update_cov(const int m_max, const int N, const int M, 
	       const double norm_re, const double norm_im, 
	       const double llp1_re, const double llp1_im,
	       const double complex *restrict F, const double complex *restrict H,
	       const double *restrict tau_power, const double *restrict eta_ratio2,
	       double *restrict cov, double *restrict cross_cov)
{
  /*
    Update the covariance (cov) and cross-covariance matrices with a single term 
    from the partial fraction decomposition (i.e. single norm and l(l+1)).

    m_max     - final m term (i.e. 0...m_max)
    N         - Number of z points
    M         - number of terms in partial fraction decomposition
    norm_re   - real(norm)
    norm_im   - imag(norm)
    llp1_re   - real(l(l+1))
    llp1_im   - imag(l(l+1))
    F         - (m_max+M+1, N) complex array of 2_F_1 (l,l+1;1+m;(1-z)/2)
    H         - (m_max+M+1, N) complex array of 2_F_1 (l,l+1;1+m;(1+z)/2)
    tau_power - (2M-1, N) double array of tau^p, with p 
                from 1-M...M-1 where tau_i = ((1-z_i)/(1+z_i))^(1/2)
    eta_ratio - (N-1,) double array of tau_{i+1} / tau_i
    updating:

    cov       - (m_max+1, N, M, M) array of covariances
    cross_cov - (m_max+1, N-1, M, M) array of cross-covariances

    returns 0 on success, -1 on out-of-memory
    
   */
  const int n_cross = N-1;
  double complex zeta[M], Rc[M], zetaA[M], zAH[M];
  double complex norm = norm_re + I*norm_im;
  const double complex llp1 = llp1_re + I*llp1_im;

  double *eta = (double *)malloc(n_cross * sizeof(double));

  if (!eta)
    return -1;

  for (int i=0;i<n_cross;++i)
    eta[i] = 1.0;

  for (int m=0,mN=0;m<=m_max;++m, mN+=N)
    {
	  
      // zeta symbols
      zeta[0] = 1.0;
      zeta[1] = m -llp1/(m+1); // First zeta

      for (int i=2,v=m+2;i<M;++i,++v)
	{
	  const double complex mult = (v*(v-1) - llp1)/v;
          zeta[i] = zeta[i-1]*mult;
	}



      for (int p=0;p<M;++p)
	zetaA[p] = (p&1) ? -zeta[p] : zeta[p];

      for (int p=0, t_idx = (M-1)*N;p<M;++p, t_idx-=N)
	zAH[p] = zetaA[p] * H[(m+p)*N] * tau_power[t_idx];

      
      // Pre-multiply LHS by the norm
      for (int p=0;p<M;++p)
	zeta[p] *= norm;

      // First covariance
      for (int p=0,F_idx=mN,t_idx=(M-1)*N;p<M;++p,F_idx+=N, t_idx+=N)
	{
	  const double complex Lp = tau_power[t_idx] * (zeta[p] * F[F_idx]); 
      
	  for (int q=0;q<M;++q)
	    {
	      const double complex Rq = zAH[q];
	      // Update real part
	      *cov++ += creal(Lp) * creal(Rq) - cimag(Lp)*cimag(Rq);
	    }
	}

      // Covariance and cross
      for (int n=0,tau0=(M-1)*N+1;n<n_cross;++n, tau0++)
	{

	  for (int p=0, t_idx = tau0;p<M;++p, t_idx-=N)
	    {
	      Rc[p] = eta[n] * zAH[p];
	      zAH[p] = zetaA[p] * H[(m+p)*N+n+1] * tau_power[t_idx];
	    }	    


	  for (int p=0,F_idx=mN+n+1,t_idx=tau0;p<M;++p,F_idx+=N, t_idx+=N)
	    {
	      const double complex Lp = tau_power[t_idx] * (zeta[p] * F[F_idx]); 
	      for (int q=0;q<M;++q)
		{
		  // Update with real parts
		  *cov++ += creal(Lp) * creal(zAH[q]) - cimag(Lp)*cimag(zAH[q]);
		  *cross_cov++ += creal(Lp)*creal(Rc[q]) - cimag(Lp)*cimag(Rc[q]);
		}
	    }
	  
	  eta[n] *= eta_ratio2[n]; //      eta *= tau[1:] / tau[:-1]
	}

      norm *= ((m+1)*m - llp1)/((m+1)*(m+1)); // norm for next m
      
    }

  free(eta);
  return 0;
}

int update_cov_conical(const int m_max, const int N, const int M,
		       const double a, const double tau,
		       const double *restrict F, const double *restrict Hs,
		       const double *restrict tau_power, const double *restrict eta_ratio2,
		       double *restrict cov, double *restrict cross_cov)
{
  /*
    As update_cov, for a real (conical) root l(l+1) = -(1/4 + tau^2) with
    real residue a, in real arithmetic and without overflow at large tau.

    F         - (m_max+M+1, N) array of hyp2f1_conical(tau, m, (1-z)/2)
    Hs        - (m_max+M+1, N) array of hyp2f1_conical_scaled(tau, m, (1+z)/2),
                i.e. H_m / S_m with S_m = m!^2/|gamma(m+1/2+i tau)|^2

    In update_cov the m-th term is norm_m zeta_p F_{m+p} x (-1)^q zeta_q H_{m+q},
    with norm_m = (a/4) |gamma(m+1/2+i tau)|^2 / (pi m!^2) = a / (4 pi S_m).
    Using zeta_q S_{m+q} / S_m = (m+1)(m+2)...(m+q) this becomes

    a/(4 pi) zeta_p F_{m+p} x (-1)^q (m+1)(m+2)...(m+q) Hs_{m+q}

    i.e. all factors of cosh(pi tau) cancel, for every m including 0.

    returns 0 on success, -1 on out-of-memory
   */
  const double PI_ = 3.141592653589793;
  const int n_cross = N-1;
  const double ab = 0.25 + tau*tau, norm = a/(4*PI_);
  double zeta[M], r[M], Rc[M], zAH[M];

  double *eta = (double *)malloc(n_cross * sizeof(double));
  if (!eta)
    return -1;

  for (int i=0;i<n_cross;++i)
    eta[i] = 1.0;

  for (int m=0,mN=0;m<=m_max;++m, mN+=N)
    {
      // zeta symbols (as update_cov, -l(l+1) = ab)
      zeta[0] = 1.0;
      if (M>1)
	zeta[1] = m + ab/(m+1);
      for (int i=2,v=m+2;i<M;++i,++v)
	zeta[i] = zeta[i-1]*(v*(v-1.0) + ab)/v;

      // Right-hand factors (-1)^q (m+1)(m+2)...(m+q)
      r[0] = 1.0;
      for (int q=1;q<M;++q)
	r[q] = -r[q-1]*(m+q);

      for (int p=0, t_idx = (M-1)*N;p<M;++p, t_idx-=N)
	zAH[p] = r[p] * Hs[(m+p)*N] * tau_power[t_idx];

      for (int p=0;p<M;++p)
	zeta[p] *= norm;

      // First covariance
      for (int p=0,F_idx=mN,t_idx=(M-1)*N;p<M;++p,F_idx+=N, t_idx+=N)
	{
	  const double Lp = tau_power[t_idx] * zeta[p] * F[F_idx];
	  for (int q=0;q<M;++q)
	    *cov++ += Lp * zAH[q];
	}

      // Covariance and cross
      for (int n=0,tau0=(M-1)*N+1;n<n_cross;++n, tau0++)
	{
	  for (int p=0, t_idx = tau0;p<M;++p, t_idx-=N)
	    {
	      Rc[p] = eta[n] * zAH[p];
	      zAH[p] = r[p] * Hs[(m+p)*N+n+1] * tau_power[t_idx];
	    }

	  for (int p=0,F_idx=mN+n+1,t_idx=tau0;p<M;++p,F_idx+=N, t_idx+=N)
	    {
	      const double Lp = tau_power[t_idx] * zeta[p] * F[F_idx];
	      for (int q=0;q<M;++q)
		{
		  *cov++ += Lp * zAH[q];
		  *cross_cov++ += Lp * Rc[q];
		}
	    }

	  eta[n] *= eta_ratio2[n]; //      eta *= tau[1:] / tau[:-1]
	}
    }

  free(eta);
  return 0;
}
