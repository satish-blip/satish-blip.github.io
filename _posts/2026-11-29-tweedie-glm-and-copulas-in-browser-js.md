---
title: "Fitting a Tweedie GLM and copulas in browser JavaScript"
description: "How the GLM Pricing Studio and the Capital Modelling studio fit a Tweedie pure-premium model and simulate copula dependence with no server: the IRLS loop, the Tweedie density, profile likelihood over p, four copula samplers, and the checks that keep them honest."
tags: [Pricing, GLM, Capital modelling, JavaScript]
---

The four actuarial studios on this site ([GLM pricing](/ml/glm-studio/), [stochastic reserving](/ml/reserving/), [loss distributions](/ml/distributions/) and [capital modelling](/ml/capital/)) run entirely in the browser. There is no server, no Python kernel and no upload: the data never leaves your machine, and the page works offline once it has loaded.

That only works if the numerical engines are written for the job. This post walks through two of them: the Tweedie GLM inside the GLM Pricing Studio, and the copula sampler inside the Capital Modelling studio. Every number below was produced by the same JavaScript the pages run, on the synthetic data that ships with them.

## Part 1: a Tweedie GLM

### Why Tweedie

A **pure premium** is the claim cost per unit of exposure (here, per policy-year). On a motor portfolio most policy-years have no claim at all, and the ones that do have a skewed, continuous amount. In the studio's synthetic portfolio of 40,000 policies, **92.6% of pure premiums are exactly zero**.

A normal or gamma model cannot put probability on exactly zero. The **Tweedie** family with power 1 < *p* < 2 can: it is a compound Poisson-gamma distribution, a Poisson number of gamma-distributed claims, so it has a point mass at zero and a continuous right tail. Its variance function is

```
Var(Y) = φ · μ^p
```

where μ is the mean, φ the dispersion and *p* the power. With *p* = 1 this is Poisson-like, with *p* = 2 gamma-like; in between, one model covers frequency and severity together.

### The fitting loop: IRLS

A **generalised linear model** (GLM) links the mean to a linear predictor, log μ = Xβ + offset, where X is the design matrix of rating factors and the offset carries known adjustments such as log exposure. It is fitted by **iteratively reweighted least squares** (IRLS): repeatedly solve a weighted least-squares problem whose weights and target depend on the current fit. The heart of `glm.js` is about a dozen lines (lightly trimmed here):

```js
for (it = 1; it <= maxIter; it++) {
  for (let i = 0; i < n; i++) {
    const d = link.d(mu[i]);                 // dμ/dη, equal to μ for the log link
    W[i] = w[i] * d * d / fam.V(mu[i]);      // working weight
    z[i] = eta[i] - off[i] + (y[i] - mu[i]) / d;  // working response
  }
  // accumulate X'WX and X'Wz, then solve by Cholesky
  beta = cholSolve(A, b, p, active).x;
  // update η = Xβ + offset and μ = exp(η); stop when the deviance settles
}
```

For a log-link Tweedie the working weight simplifies to *w* · μ^(2−*p*), so large expected losses get less weight per unit of residual, exactly as the variance function says they should.

Two details matter in practice. First, all the matrices are flat `Float64Array`s and the design matrix is filled once, so a fit on 40,000 rows and 18 columns takes about 0.2 seconds in Node and converges in 13 iterations. Second, rating factors are often collinear (a level that never occurs, or two factors that move together). Columns that are exact combinations of others are found in the first factorisation and reported as **aliased**, rather than letting the solve fail.

The dispersion φ is estimated the way statsmodels does it, Pearson χ² divided by the residual degrees of freedom, and the standard errors come from the inverse of X'WX at the solution. The studio's code drawer exports the same model as Python, and the coefficients and standard errors agree with statsmodels to about 10⁻¹⁰.

### The hard part: the Tweedie density

The **deviance** (the GLM's measure of misfit) has a closed form for every *p*, and IRLS only needs the deviance and the variance function. But to compare models by log-likelihood, or to choose *p* at all, you need the density itself, and for 1 < *p* < 2 it has no closed form. It is an infinite series, Wright's generalised Bessel function:

```
W(a, x) = Σ_{k≥1} x^k / (k! · Γ(a·k))
```

The terms grow and then shrink, and for realistic claims they overflow double precision long before the peak. Following Dunn and Smyth (2005), `glm.js` finds the largest term, then sums outwards in both directions in log space, stopping when a term falls below 10⁻¹⁷ of the running total:

```js
const term = k => k * lx - lgamma(k + 1) - lgamma(a * k);   // log of the k-th term
let kmax = Math.max(1, Math.round(Math.pow(x, 1 / (1 + a)) * Math.pow(a, -a / (1 + a))));
// walk to the true peak, then add exp(term(k) - term(kmax)) outwards both ways
return tmax + Math.log(sum);
```

A density is easy to get subtly wrong, so it gets a blunt test: integrate it. For μ = 300, φ = 150 and *p* = 1.5, the numerical integral over *y* > 0 plus the point mass at zero comes to **0.99999983**, and the point mass matches the closed form P(Y = 0) = exp(−μ^(2−*p*) / (φ(2−*p*))) = 0.79379 to every printed digit.

### Choosing p: profile likelihood

With a working density, *p* can be chosen by **profile likelihood**: fit the GLM at each candidate *p*, find the maximum-likelihood φ for that fit (a one-dimensional golden-section search), and keep the *p* with the highest log-likelihood. On the synthetic portfolio, with no-claims discount, vehicle group and region as factors:

| p | Log-likelihood | φ |
|---|---|---|
| 1.2 | −40,032 | 1,266 |
| 1.3 | −38,486 | 850 |
| 1.4 | −37,877 | 563 |
| **1.5** | **−37,726** | **378** |
| 1.6 | −37,877 | 264 |
| 1.7 | −38,301 | 196 |
| 1.8 | −39,091 | 164 |

Seven full fits take about five seconds. The peak at *p* = 1.5 belongs to this synthetic data, not to motor insurance in general; on real data the curve is often flatter, and the useful habit is to look at it rather than accept a default.

## Part 2: copulas for capital

### Where the copula sits

The Capital Modelling studio builds each line of business separately: a frequency and severity, compounded into an aggregate loss distribution by FFT, gross and net of per-risk excess of loss and quota share. That gives one marginal distribution per line. What it does not give is how the lines move together, and that is the copula's job.

A **copula** is a joint distribution of uniform variables. Draw a vector (U₁, …, U_d) with the dependence you want, push each Uᵢ through line *i*'s quantile function, and you have one simulated year with the right marginals and the chosen dependence. The quantile function is taken from the FFT grid, piecewise linear inside each cell so the simulated losses are continuous.

### Four samplers

`capital.js` draws from four families, each with a standard construction:

- **Gaussian**: multiply independent normals by the Cholesky factor of the correlation matrix and apply the normal CDF. If a user types a correlation matrix that is not positive definite, it is shrunk towards the identity in steps of 0.02 until it is, and the page says so.
- **Student t**: the same, but divide by an independent √(χ²_ν / ν) before applying the t CDF. The shared divisor is what creates joint extremes.
- **Clayton**: the Marshall–Olkin frailty construction. Draw V from a gamma distribution with shape 1/θ, then Uᵢ = (1 + Eᵢ/V)^(−1/θ) with independent exponentials Eᵢ.
- **Gumbel**: the same idea with a positive stable frailty of index 1/θ, drawn by the Chambers–Mallows–Stuck formula, then Uᵢ = exp(−(Eᵢ/V)^(1/θ)).

```js
if (kind === 'clayton') {
  for (let s = 0; s < sims; s++) {
    const V = r.gamma(1 / th);
    for (let i = 0; i < d; i++) U[i][s] = Math.pow(1 - Math.log(r()) / V, -1 / th);
  }
}
```

Everything runs off a seeded random number generator, so the same settings always give the same answer: a reviewer can reproduce a figure exactly, and a change in a result always means a change in an input.

### Checking them

The test is to calibrate all four to the same **Kendall's τ** (a rank correlation, so it does not depend on the marginals) and then look at the tails. With τ = 0.5 (Gaussian and t with ρ = sin(πτ/2) = 0.707, ν = 4; Clayton and Gumbel with θ = 2) and 200,000 simulations:

| Copula | τ simulated | Upper tail, P(U₂ > 0.99 \| U₁ > 0.99) | Lower tail, same at 0.01 | Theory as the level → 1 |
|---|---|---|---|---|
| Gaussian | 0.514 | 0.30 | 0.28 | 0 both tails |
| Student t, ν = 4 | 0.495 | 0.43 | 0.44 | 0.40 both tails |
| Clayton | 0.510 | 0.03 | 0.70 | 0 upper, 0.71 lower |
| Gumbel | 0.489 | 0.57 | 0.15 | 0.59 upper, 0 lower |

The simulated τ sits within sampling error of 0.5 for all four, and the tail frequencies land on the known **tail-dependence coefficients**: 2^(−1/θ) for Clayton's lower tail, 2 − 2^(1/θ) for Gumbel's upper tail, and 2·t_(ν+1)(−√((ν+1)(1−ρ)/(1+ρ))) for the t. The Gaussian is the instructive one: its tail dependence is zero in the limit, but at the 99th percentile it still shows 0.30, because it approaches zero slowly. A plot at one quantile will not tell you which copula you have.

### Why it matters

Same marginals and the same rank correlation, but a different tail. The studio's property catastrophe example has two property lines with heavy-tailed Pareto severities ($m). Holding Kendall's τ at 0.375 for every dependent case, 100,000 simulated years of the total, gross of reinsurance, give:

| Dependence | Mean | VaR 99% | TVaR 99% |
|---|---|---|---|
| Independent | 71 | 320 | 500 |
| Gaussian, ρ = 0.56 | 71 | 381 | 575 |
| Student t, ν = 4 | 71 | 382 | 620 |
| Gumbel, θ = 1.6 | 71 | 399 | 644 |

The mean does not move. The 1-in-100 tail average moves by 12% between Gaussian and Gumbel, at the same correlation. That gap is capital, and through the studio's Euler allocation it is also how much of the capital each line is charged.

## What made this workable

- **Test against a reference, not against yourself.** Every GLM the studio fits can be exported as statsmodels code, and the two have to agree. Where no reference exists (the Tweedie density, copula tails), test against something that has to be true: a density integrates to one, a sampler hits its own τ and tail coefficients.
- **Work in log space** wherever terms can overflow: the Tweedie series, log-gamma, likelihoods.
- **Typed arrays and flat matrices.** Plain JavaScript on `Float64Array`s is fast enough for tens of thousands of rows; nothing here needed WebAssembly.
- **Seed everything.** Reproducibility is what makes a simulation reviewable.

You can try both engines directly: profile *p* in the [GLM Pricing Studio](/ml/glm-studio/) (Model tab), and switch copulas on the property catastrophe portfolio in [Capital Modelling](/ml/capital/).

---

*Adapted from:* P. K. Dunn and G. K. Smyth, "Series evaluation of Tweedie exponential dispersion model densities", *Statistics and Computing* 15 (2005); M. Goldburd, A. Khare and D. Tevet, *Generalized Linear Models for Insurance Rating* (CAS Monograph 5); J. A. Major and S. J. Mildenhall, *Introduction to Capital Modeling and Portfolio Management* (CAS Monograph 15); A. W. Marshall and I. Olkin, "Families of multivariate distributions", *JASA* 83 (1988); J. M. Chambers, C. L. Mallows and B. W. Stuck, "A method for simulating stable random variables", *JASA* 71 (1976). All data in this post is synthetic.
