# credible-bands-posterior-mean

This project reproduces the classical BNP construction of **pointwise credible bands around the Dirichlet Process (DP) posterior mean CDF**, following the course notes (Figure 19–like plot).

## Problem
Given observations \(x_1,\dots,x_n \sim F^\*\) on \([0,1]\), we place a DP prior on the unknown CDF:
- \(F \sim DP(\theta, P_0)\), with base measure \(P_0 = \mathrm{Uniform}(0,1)\).

Goal: construct a **posterior credible region around the posterior mean CDF** and visualize it (true CDF, posterior mean, posterior draws, and pointwise bands).

## Method (high level)
- **Posterior mean CDF (closed form)**:
  \[
  \mathbb{E}[F(t)\mid x] = \frac{\theta}{\theta+n}F_0(t) + \frac{n}{\theta+n}F_n(t),
  \]
  where \(F_0(t)=t\) for \(P_0=\mathrm{Uniform}(0,1)\) and \(F_n\) is the empirical CDF of the data.
- **Posterior draws (Pólya urn)**: we generate \(Y_{1:m}\) from the DP posterior predictive scheme:
  - with prob \(\theta/(\theta+n+i-1)\): sample from \(P_0\)
  - with prob \(n/(\theta+n+i-1)\): resample from the observed data
  - with prob \((i-1)/(\theta+n+i-1)\): resample from previous \(Y\)'s (reinforcement)
- Each replicate yields a posterior CDF draw \(F_j(t)\) via the **ECDF of \(Y\)** on a fixed grid.
- **Pointwise bands** are obtained by taking empirical quantiles of \(\{F_j(t)\}_{j=1}^N\) at each grid point \(t\).

## Repository structure
- `src/CredibleBandsDP.jl`: core algorithms (Pólya urn sampler, ECDF on grid, posterior mean CDF).
- `scripts/fig19_like.jl`: produces the main Figure 19–like plot and saves it to `figures/`.
- `scripts/step0_density_cdf_beta_data.jl`: preliminary plot of the data-generating model (mixture of Betas).
- `figures/`: output PDFs.

## How to run
From the repository root:

```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=. scripts/fig19_like.jl
The script writes a PDF in figures/.

Default parameters (in scripts/fig19_like.jl)
n: data sample size

theta: DP concentration parameter (prior strength)

m: length of posterior predictive draw 
𝑌
1
:
𝑚
Y 
1:m
​
  per replicate

N: number of replicates used to form pointwise bands

K: grid size on 
[
0
,
1
]
[0,1]

alpha: nominal level for pointwise bands (e.g. 0.05 for 95%)