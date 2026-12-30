/*
  SMERFS - Stochastic Markov Evaluation of Random Fields on the Sphere

  Peter Creasey 
*/
#include <stdlib.h>
#include <math.h>
#include <complex.h>
//#define DEBUG

#ifdef DEBUG
#include <stdio.h>
#endif

#define MAX_ITERATIONS 10000 /* same as scipy */
#define EPS 1e-13

//  Relative tolerance for the conical (real) series, which is close
//  to machine precision.
#define CONICAL_EPS 1e-16
const double PI = 3.141592653589793;

static double complex cpsi(const double complex z)
{
  /*
    Digamma function for complex z.
    psi(z) := d/dz  log(Gamma(z))

    [Static, so only visible here]

   */
  // Coefficients for power series expansion
  static double a[8] = {-0.8333333333333e-1,0.83333333333333333e-2, -0.39682539682539683e-2,.41666666666666667e-2, -0.75757575757575758e-02,0.21092796092796093e-01, -0.83333333333333333e-01,0.4432598039215686};

  int n, i, neg_real;
  double complex z2, zn, psi, zs;

  neg_real = creal(z) < 0.0;

  if (neg_real)
    zs = -z;
  else
    zs = z;
 
  // Shift the zs to make real part > 8
  if (creal(zs) < 8.0)
    {
      // For small numbers use recurrence relation to make them larger than 8
      // e.g. Beal, M (2003)
      n = 8 - (int)creal(zs);
      zs += n;
    }
  else n = 0;

  psi = clog(zs) - 0.5/zs;

  // Expansion in z2
  z2 = zs*zs;
  zn = 1.0;
  for (i=0;i<8;i++)
    {
      zn /= z2;
      psi += a[i] * zn;
    }

  // Recurrence relation (undo the shift)
  for (i=1; i<n+1;i++)
    psi += 1/(i-zs);

  // Transform negative back
  if (neg_real)
    psi -= 1/z + PI / ctan(PI * z);

  return psi;

}
static double complex gamma_ratio(const double complex l, const int m)
{
  /*
    Calculate gamma(m+1) * gamma(m) / gamma(m-l) / gamma(m+l+1)
    
    l is complex
    m>0 an integer
    
    The straightforward method of doing this fails (out of range) for even
    reasonably large m,
    so we use the Pockhammer expansion and Eulers reflection formula
  */
  double complex C = csin(-PI * l)/PI; // Eulers reflection formula 
  const double complex llp1 = l * (l+1);
  int n;
  for (n=1;n<=m;n++)
    C *= (n*n)/(n*(n-1) - llp1); 

  return C/m;
}


double complex hyp_lmz(const double complex l, const int m, const double z, const double complex gamma_ratio0, const double complex psi0,
		      const double complex log_poch0)
{
  /*
    Hypergeometric function  F(-l, l+1, 1+m,z) for large z (0.5<z<1)
    Using  AMS55 15.3.11

    llp1 := l(l+1) complex
    m integer
    z double
           Only needed if m>0
    gamma_ratio0 := gamma(m+1) * gamma(m) / gamma(m-l) / gamma(m+l+1) 

    psi0 := psi(1) + psi(1+m) - psi(m-l) -  psi(m+l+1) 

    log_poch0 := log(-sin(pi l)/pi) (Euler's reflection formula)

    For a scaled result F exp(-S), pass gamma_ratio0 exp(-S) and log_poch0 - S
   */


  double complex poch, psi_term, res, term;
  const double complex llp1 = l*(l+1);
  const double s = 1-z;
  int n;


  res = 0.0;
  if (m>0)
    {
      // Now the constant term at the start of AMS55 15.3.11
      // Zeroth term gamma(m) * gamma(1+m) / (gamma(a+m) * gamma(b+m));
      term = gamma_ratio0;
      for (n=0; n<m;n++)
	{
	  res += term;
	  if ((fabs(creal(term)) < fabs(creal(res)) * EPS) && ((fabs(cimag(term)) < fabs(cimag(res)) * EPS)))
	    break;
	  term *= s * ((n+1)*n - llp1) / ((n+1) * (n+1-m));
	}
    }

  // Now the infinite series

  n=0; // Zero-th term
  psi_term = psi0 - log(s);
  poch = cexp(log_poch0 + m*log(s)); // -sin(pi l)/pi * s^m, combined in log so scaling can cancel
  if (m&1)
    poch = -poch;

  
  term = poch * psi_term;

  res += term;
  
  // Higher terms...
  for (n=1; n<MAX_ITERATIONS;n++)
    {
      
      poch *= ((m+n-1) * (m+n) - llp1) * s / (n*(n+m));     // Use recursive definition for speed
      //psi_term = cpsi(n+1) + cpsi(n+m+1) - cpsi(n+m-l) -  cpsi(m+n+1+l) - log(1-z);
      psi_term += (2.0*n+m)/((n+m)*n) - (2*(n+m) - 1) / ((n+m)*(n+m-1) - llp1);
      term = poch * psi_term;
      /*
#ifdef DEBUG     
      printf("n=%d coeff ratio %e p+ %ej\n", n, creal(poch), cimag(poch));
      printf("n=%d coeff %e + %ej\n", n, creal(poch), cimag(poch));
      printf("n=%d psi_term %e + %ej\n", n, creal(psi_term), cimag(psi_term));
      printf("n=%d term %e + %ej\n", n, creal(term), cimag(term));
#endif
      */
      res += term;
      // <= so an exactly zero imaginary part also converges
      if ((fabs(creal(term)) <= fabs(creal(res)) * EPS) && (fabs(cimag(term)) <= fabs(cimag(res)) * EPS))
	return res;
    }
#ifdef DEBUG
  printf("Too many iterations (%d) at z=%f in psi-function expansion\n",MAX_ITERATIONS, z);
#endif
  return res;
}

static double hyp_conical_psi(const double ab, const int m, const double z, const double gamma_ratio0,
			      const double psi0, const double log_poch0)
{
  /*
    Real version of hyp_lmz for the conical case l = -1/2 + i tau, i.e.

    F(1/2 - i tau, 1/2 + i tau; 1+m; z) for large z (0.5<z<1), AMS55 15.3.11

    ab := -l(l+1) = 1/4 + tau^2
    gamma_ratio0, psi0, log_poch0 as hyp_lmz (all real here), with the same
    scaling convention.
   */
  const double s = 1-z;
  double res = 0.0, term;
  int n;

  if (m>0)
    {
      // Finite sum, zeroth term gamma(m) gamma(1+m) / (gamma(a+m) gamma(b+m))
      term = gamma_ratio0;
      for (n=0; n<m; n++)
	{
	  res += term;
	  if (fabs(term) < fabs(res) * CONICAL_EPS)
	    break;
	  term *= s * ((n+1.0)*n + ab) / ((n+1.0) * (n+1-m));
	}
    }

  // Infinite series
  double psi_term = psi0 - log(s);
  double poch = exp(log_poch0 + m*log(s)); // -sin(pi l)/pi * s^m, combined in log so scaling can cancel
  if (m&1)
    poch = -poch;

  term = poch * psi_term;
  res += term;

  for (n=1; n<MAX_ITERATIONS; n++)
    {
      poch *= ((m+n-1.0)*(m+n) + ab) * s / ((double)n*(n+m));
      psi_term += (2.0*n+m)/((double)(n+m)*n) - (2.0*(n+m) - 1) / ((double)(n+m)*(n+m-1) + ab);
      term = poch * psi_term;
      res += term;
      if (fabs(term) <= fabs(res) * CONICAL_EPS)
	return res;
    }
#ifdef DEBUG
  printf("Too many iterations (%d) at z=%f in conical psi-function expansion\n", MAX_ITERATIONS, z);
#endif
  return res;
}
static double complex hyp_llpz(const double complex llp1, const int m, const double z)
{
 /*

    Return the value of the Gauss hypergeometric function (2F1) with complex argument
    
    hyp2f1(-l, l+1, 1+m, z)
    where
    llp1 := l(l+1)

    Using the series definition (i.e. converges fast for 0 <= z <= 0.5)
    llp1 - a complex scalar*
    m - an integer >= 0
    z - real value 

 */

  double complex term, res;
  int q;

  term = 1.0;
  res = term;
  q = 1;
  
  do {
    term *= z * ((q*(q-1) - llp1) / (q*(m+q)));
    res += term;
    q++; 
  } while (((fabs(creal(term)) > fabs(creal(res) * EPS)) || (fabs(cimag(term)) > fabs(cimag(res) * EPS))) && (q<MAX_ITERATIONS));
  if (q==MAX_ITERATIONS)
    {
#ifdef DEBUG
      printf("Too many iterations (%d) at z[%d]=%f for m=%d\n", MAX_ITERATIONS, q, (float)z, m);
#endif
      exit(1);
    }
  return res;

}
int hyp_llp1(const double llp1_real, const double llp1_imag, const int m, const int nz, const double *zvals, double complex *out)
{
  /*
    Return the value of the Gauss hypergeometric function (2F1) with complex argument
    
    hyp2f1(-l, l+1, 1+m, z)
    where
    llp1 := l(l+1)


    llp1 - a complex scalar (note l is guaranteed not a positive integer)
    m - an integer >= 0
    z - array of values to calculate for (real)
    out - array of complex outputs (real, imag pairs)
   
    return 0 on success, 1 on failure (too many iterations)
   */
  int i;
  double complex llp1, l, psi0;
#ifdef DEBUG
  int used_psi=0;
#endif

  llp1 = llp1_real + llp1_imag * I;
  const double alpha = (m+1)*(m+1)/cabs(llp1); // Determines ratio of coefficients
  double zcrit = 1.0 - 0.125*alpha; // When to turnover to psi-expansion
  if (alpha>10) zcrit=0.99;
  if (zcrit>0.99) zcrit=0.99;
  if (zcrit<0.75) zcrit = 0.75;
#ifdef DEBUG
  
  printf("z crit %f at m=%d, |l(l+1)|=%f \n",(float)zcrit, m, cabs(llp1));
  
#endif  
  
  if (creal(llp1)<-0.25) 
    l = -0.5 + I * csqrt(-0.25 - llp1);
  else 
    l = -0.5 - csqrt(0.25 + llp1);

  // Cache some vaiues for use with hyp_lmz
  const double complex gamma_ratio0 = m>0 ? gamma_ratio(l,m) : 0.0; // NB gamma ratio unused (below) for m==0

  psi0 = cpsi(1) + cpsi(1+m) - cpsi(m-l) -  cpsi(m+l+1);
  const double complex log_poch0 = clog(-csin(PI * l) / PI);

  for (i=0; i<nz; ++i)
    {

      if (zvals[i]  < zcrit)
	{
	  // Use the series definition for small z
	  out[i] = hyp_llpz(llp1, m, zvals[i]);
	}
      else
	{
	  // Psi series expansion when z close to 1
	  out[i] = hyp_lmz(l, m, zvals[i], gamma_ratio0, psi0, log_poch0);
#ifdef DEBUG
	  if (!used_psi)
	    {
	      printf("First use of psi function at idx=%d\n", i);
	      used_psi=1;
	    }
#endif

	}
    }

  return 0;
}
/*
  Conical case: for z >= 0.75 use the psi-expansion only if s = tau^2 (1-z)
  is below this, otherwise the direct series.

  The two errors move in opposite directions with s, so this is set near
  where they cross (measured against mpmath, small m, tau = 30...424):

  - psi-expansion: its terms grow ~ s^n / n!^2 before converging, to a
    result of order log(1/s), so cancellation grows roughly exponentially
    with s (~10x per +2 in s): ~1e-14 at s = 1, ~1e-13 at 2, ~2e-12 at 5,
    ~1e-10 at 10 (tau = 424). Higher m are more accurate (the terms carry
    an extra 1/(n+m)!), e.g. still ~1e-16 at s ~ 17 for m = 10.
  - direct series: positive terms, so (with the tail summed separately, see
    hyp2f1_conical_direct) only ~eps * pi tau from the scaling, i.e.
    ~1e-13 at tau = 424, nearly independent of s. It needs
    ~ tau^2 (1/sqrt(s) + 40/s) terms, ~4e6 (~7 ms) at tau = 424, s = 2.

  The crossover is at s ~ 2 for tau from ~30 to ~400 (and ~2-3 at tau=30),
  giving ~1e-13 or better everywhere. A larger value is cheaper but less
  accurate: 5 gives ~2e-12, 10 gives ~1e-10 (tau = 424).
*/
#ifndef CONICAL_PSI_MAX
#define CONICAL_PSI_MAX 2.0
#endif

static double hyp2f1_conical_direct(const double tau, const int m, const double z, double log_scale)
{
 /*

    Return the value of the Gauss hypergeometric function (2F1) for the
    conical case, times exp(-log_scale)

    hyp2f1(1/2 - i tau, 1/2 + i tau, 1+m, z) exp(-log_scale)

    Using the series definition, in real arithmetic since
    (a+q)(b+q) = q(q+1) + 1/4 + tau^2 is real.
    tau - real
    m - an integer >= 0
    z - real value in [0,1)
    log_scale - log of the scale to divide by (0 for none), updated here as
                the sum is rescaled

    For z in [0,1) all terms are positive and their ratio tends to z, so the
    series always converges (no iteration limit needed), taking
    ~ tau/sqrt(1-z) + 30/(1-z) terms. Being positive the sum can also be
    rescaled as it grows, so only the result must be representable.

    Returns NAN for z outside [0,1) (or NaN), +inf on overflow.
 */

  const double ab = 0.25 + tau*tau;
  const double RESCALE = 1e-250, LOG_RESCALE = 250*2.302585092994046; // -log(RESCALE)
  double term, res; // result is res * exp(-log_scale)
  int q;

  if (!((z >= 0.0) && (z < 1.0)))
    return NAN;

  term = 1.0;
  res = term;
  q = 1;

  /*
    Stop when a bound for the sum of remaining terms is less than CONICAL_EPS * current.

    Note the term ratio z (q(q-1)+ab)/(q(m+q)) is above z only while it is still
    decreasing (q < ab/(m+1)), and below z afterwards, so the later ratios
    are all at most r = max(ratio, z), and the tail after this term is at
    most term r/(1-r). (A test on the last term alone, as for the other
    series, leaves a tail ~ term/(1-z), i.e. an error ~ EPS tau^2/s with
    s = tau^2 (1-z), up to ~1e-9 relative at tau ~ 400.)
  */
  /*
    Near z=1 the terms decay slowly (ratio -> z), so the many terms below
    half an ulp of res would each be rounded away when added to it, losing
    up to ~ (eps/2) / (1-z) of the sum, i.e. ~1e-16 tau^2/s with
    s = tau^2 (1-z) (~1e-12 at tau = 424, s = 10; ~1e-10 at s = 0.1).
    So terms below TAIL_FRAC of res go into a separate sum, tail, which
    stays much smaller than res and keeps their precision. (Kahan summation
    does as well, but at ~2x the cost, against ~1.1x for this.) The tail sum
    itself reaches ~ TAIL_FRAC res / (1-z), i.e. ~ TAIL_FRAC tau^2 / s of
    res, so this is accurate while that is << 1, as it is for
    s > CONICAL_PSI_MAX (below which the psi-expansion is used near z=1).
  */
  const double TAIL_FRAC = 0x1p-24;
  double r, tail = 0.0;
  do {
    const double ratio = z * (((double)q*(q-1) + ab) / ((double)q*(m+q))); // double since q may exceed sqrt(INT_MAX)
    term *= ratio;
    if (term < res * TAIL_FRAC)
      tail += term;
    else
      res += term;
    q++;
    if (res > 1.0/RESCALE)
      {
	res *= RESCALE;
	term *= RESCALE;
	tail *= RESCALE;
	log_scale -= LOG_RESCALE;
      }
    r = ratio > z ? ratio : z;
  } while ((r >= 1.0) || (term * r > (res + tail) * CONICAL_EPS * (1.0 - r)));
  res += tail;

  if (log_scale==0.0)
    return res; // unscaled and never rescaled
  return exp(log(res) - log_scale);

}
static double log_cosh(const double x)
{
  // log(cosh(x)) without overflow
  const double ax = fabs(x);
  return ax + log1p(exp(-2*ax)) - log(2.0);
}
static int conical(const double tau, const int m, const int nz, const double *zvals, double *out, const int scaled)
{
  /*
    Implementation of hyp2f1_conical (scaled=0) and hyp2f1_conical_scaled (scaled=1)
   */
  int i;
  const double llp1 = -(0.25 + tau*tau);
  const double complex l = -0.5 + I * fabs(tau);

  // Check the domain first (also rejects NaN)
  for (i=0; i<nz; ++i)
    if (!((zvals[i] >= 0.0) && (zvals[i] < 1.0)))
      return 1;

  // Above this we use the psi-expansion (unless tau is large, see CONICAL_PSI_MAX below).
  const double zcrit = 0.75; 

  // Cache some values for use with hyp_conical_psi.
  // -sin(pi l)/pi = cosh(pi tau)/pi, and for m>0
  // gamma_ratio0 = m! (m-1)! / |gamma(m+1/2+i tau)|^2 = F(z=1) = S_m / m
  // where S_m = m!^2 / |gamma(m+1/2+i tau)|^2 (the scale for scaled=1), using
  // |gamma(m+1/2+i tau)|^2 = pi/cosh(pi tau) prod_{n=1}^m ((n-1/2)^2 + tau^2), i.e.
  // S_m = cosh(pi tau)/pi / R_m with R_m = prod_{n=1}^m ((n-1/2)^2 + tau^2)/n^2.
  // log R_m is summed as log1p's, accurate even when its factors are ~1 (n >> tau)
  double log_R = 0.0;
  for (int n=1;n<=m;++n)
    log_R += log1p((tau*tau + 0.25 - n) / ((double)n*n));
  const double log_S = log_cosh(PI*tau) - log(PI) - log_R;

  double log_scale, log_poch0, gamma_ratio0 = 0.0; // NB gamma_ratio0 unused (below) for m==0
  if (scaled)
    {
      // Divide by S_m, so gamma_ratio0 -> 1/m and cosh(pi tau) cancels in log_poch0
      log_scale = log_S;
      log_poch0 = log_R; // log(cosh(pi tau)/pi / S_m)
      if (m>0)
	gamma_ratio0 = 1.0/m;
    }
  else
    {
      log_scale = 0.0;
      log_poch0 = log_cosh(PI*tau) - log(PI);
      if (m>0)
	gamma_ratio0 = exp(log_S) / m; // overflows (and so fails below) for tau >~ 226
    }

  // psi(1) + psi(1+m) - psi(m-l) - psi(m+l+1), real since m-l, m+l+1 are conjugate
  const double psi0 = creal(cpsi(1) + cpsi(1+m) - cpsi(m-l) -  cpsi(m+l+1));

  for (i=0; i<nz; ++i)
    {
      if ((zvals[i] < zcrit) || (tau*tau*(1.0-zvals[i]) > CONICAL_PSI_MAX))
	out[i] = hyp2f1_conical_direct(tau, m, zvals[i], log_scale); // Series definition (all terms positive)
      else
	out[i] = hyp_conical_psi(-llp1, m, zvals[i], gamma_ratio0, psi0, log_poch0); // Psi series expansion when z close to 1

      if (!isfinite(out[i]))
	return 1;
    }

  return 0;
}
int hyp2f1_conical(const double tau, const int m, const int nz, const double *zvals, double *out)
{
  /*
    Return the value of the Gauss hypergeometric function (2F1) for the
    conical case l = -1/2 + i tau,

    hyp2f1(1/2 - i tau, 1/2 + i tau, 1+m, z)

    which is real for real tau and z (the upper parameters are conjugate).
    Same method as hyp_llp1 with l(l+1) = -(1/4 + tau^2), except the psi
    expansion is also restricted to tau^2 (1-z) <= CONICAL_PSI_MAX. The series
    and psi expansion are done in real arithmetic (hyp2f1_conical_direct and
    hyp_conical_psi).

    tau - a real scalar
    m - an integer >= 0
    z - array of values to calculate for, real in [0,1)
    out - array of real outputs

    return 0 on success, 1 on failure (z outside [0,1), or a non-finite
    result e.g. overflow for tau >~ 226 as z -> 1)
   */
  return conical(tau, m, nz, zvals, out, 0);
}
int hyp2f1_conical_scaled(const double tau, const int m, const int nz, const double *zvals, double *out)
{
  /*
    As hyp2f1_conical, but divided by

    S_m = m!^2 / |gamma(m+1/2+i tau)|^2 = pi m!^2 / (cosh(pi tau) prod_{k<m} ((k+1/2)^2 + tau^2))

    i.e. m times its value at z=1 for m>0, and cosh(pi tau)/pi for m=0 (where
    it diverges as z->1). Hence the result is at most 1/m (~log(1/(1-z)) for
    m=0), avoiding the overflow of cosh(pi tau) at large tau.
   */
  return conical(tau, m, nz, zvals, out, 1);
}
