# Excess Layer Pricing with Extreme Value Theory

> Moved here from the former `satish-blip/Excess-layer-pricing-and-EVT` repository. The interactive version of this study is at [satish-blip.github.io/ml/excess-layer/](https://satish-blip.github.io/ml/excess-layer/); this folder keeps the original notebook, PDF and workbook.

A practical, notebook-based study of how **Extreme Value Theory (EVT)** — specifically the **Generalised Pareto Distribution (GPD)** and the **Peaks-over-Threshold (POT)** method — can be used to model large-loss severity for **excess-of-loss (XoL) layer pricing**.

The repository builds intuition from first principles: it explores how GPD parameters shape a tail, simulates ground-up losses from three parent distributions with very different tail behaviour, uses mean excess diagnostics to choose a threshold, and fits a GPD to the exceedances with goodness-of-fit checks.

---

## Why EVT for excess layers

Excess layers respond only to the largest claims, where data is thinnest and the choice of severity curve drives the price. Fitting a single parametric curve to all losses lets the body of the data — which the layer never sees — dictate the tail.

The **Pickands–Balkema–de Haan theorem** gives a principled alternative: for a wide class of parent distributions, the distribution of exceedances over a sufficiently high threshold *u*

$$Y = X - u \mid X > u$$

converges to a GPD. The tail can therefore be modelled directly, with a shape parameter that has a clear interpretation for layer risk.

---

## Repository contents

| File | Description |
| --- | --- |
| `evt-excess-layer.ipynb` | Main analysis notebook (Python 3.12): GPD exploration, loss simulation, mean excess analysis, GPD fitting and diagnostics. |
| `generalised-pareto-distribution.pdf` | Static PDF export of the notebook (22 pages) for reading without running code. |
| `simulated-losses.xlsx` | Excel replication of the loss simulation using inverse-transform sampling with `RAND()`. |

---

## Methodology

### 1. Understanding the GPD

Interactive widgets (`ipywidgets.interact`) and fixed comparison plots show how each parameter changes the PDF and CDF.

| Parameter | Symbol | Role in the tail |
| --- | --- | --- |
| Location | *μ* / `loc` | The threshold; where exceedances start. |
| Scale | *σ* / `scale` | Spread of exceedances; larger values give a flatter, wider distribution. |
| Shape | *ξ* / `c` | Tail heaviness. *ξ* > 0: Pareto-type heavy tail; *ξ* = 0: exponential tail; *ξ* < 0: bounded tail with a finite maximum. |

Comparison plots hold *μ* = 100,000 and vary scale (5,000 – 50,801 at *ξ* = 0.42) and shape (0.42 – 1.0 at *σ* = 50,801).

### 2. Simulating ground-up losses

1,500 losses are drawn from three distributions calibrated to the **same mean of 1,000,000**, so that differences are purely in tail shape:

| Distribution | Parameters | Tail class | Simulated max (notebook run) |
| --- | --- | --- | --- |
| Exponential | *λ* = 1 × 10⁻⁶ | Light (Gumbel domain, *ξ* = 0) | 7.9m |
| Lognormal | *μ* = 13.32, *σ* = 1 | Moderate (Gumbel domain, *ξ* = 0 asymptotically) | 15.5m |
| Pareto | *x*ₘ = 250,000, *α* = 1.33 | Heavy (Fréchet domain, *ξ* = 1/*α* ≈ 0.75) | 139.0m |

The Pareto case has a finite mean but infinite variance — a deliberately severe tail of the kind that drives high-layer pricing uncertainty.

### 3. Threshold selection — Mean Excess Function

$$e(u) = E[X - u \mid X > u]$$

The empirical MEF is plotted for each sample (excluding the top 10 observations, where the estimate is unstable). The expected signatures are:

- **Exponential:** flat — constant mean excess (memoryless).
- **Lognormal:** increasing, but more slowly than linear.
- **Pareto / GPD with *ξ* > 0:** linear and increasing, with slope *ξ* / (1 − *ξ*).

A linearity diagnostic (`mean_excess_analysis`) restricts attention to thresholds at or above the 80th percentile and, for each candidate threshold, fits an OLS line to the MEF points above it, plotting R² against threshold percentile. A stable, high R² region indicates where a GPD tail is appropriate.

### 4. Fitting the GPD to exceedances

For each sample, exceedances above a chosen percentile threshold are fitted by maximum likelihood (`scipy.stats.genpareto.fit`) and checked with:

- histogram of excess losses
- empirical vs fitted CDF overlay
- QQ plot of observed vs theoretical quantiles
- empirical vs fitted mean excess
- fitted 95th / 99th / 99.9th percentiles against the largest observed exceedance

---

## Results (notebook run)

| Parent | Threshold | Exceedances | Fitted *ξ* | Fitted *σ* | Empirical mean excess | GPD mean excess |
| --- | --- | --- | --- | --- | --- | --- |
| Exponential | 95th pct | 75 | −0.08 | 1.03m | 963,807 | 963,818 |
| Lognormal | 99th pct | 15 | −0.07 | 3.01m | 3,451,731 | 3,448,346 |
| Pareto | 98.9th pct | 17 | 0.45 | 9.77m | 17,617,283 | 17,731,104 |

GPD 99.9th percentile of the excess: 5.6m (exponential), 16.9m (lognormal), 455.9m (Pareto).

**Interpretation**

- The **exponential** fit recovers *ξ* ≈ 0, as theory predicts, and its scale (≈1.0m) is close to the true mean excess of 1.0m.
- The **lognormal** fit gives *ξ* slightly below zero. Lognormal tails converge to *ξ* = 0 only slowly, and 15 exceedances give a wide confidence interval, so the negative estimate should not be read as a bounded tail.
- The **Pareto** fit correctly identifies a heavy tail but estimates *ξ* = 0.45 against a true value of ≈ 0.75. With 17 exceedances the shape is materially **under-estimated**, which in a pricing context would understate expected losses in high layers. This is the central practical caution of EVT: the shape parameter is the dominant driver of layer cost and the hardest to estimate.
- Matching mean excess shows the fit is well calibrated **within the data**; the divergence of the extreme quantiles (5.6m vs 455.9m) shows how much the extrapolation beyond the data depends on *ξ*.

---

## From the fitted tail to a layer price

The notebook establishes the severity tail; the step to a layer cost is direct. For a layer *L* xs *D* with *D* ≥ *u*, the expected layer loss per ground-up claim is

$$E[\min((X-D)^+, L)] = P(X>u)\int_{D-u}^{D-u+L} \bar F_{\text{GPD}}(y)\,dy$$

where $\bar F_{\text{GPD}}(y) = (1 + \xi y/\sigma)^{-1/\xi}$ and *P*(*X* > *u*) is estimated empirically. Multiplying by an expected claim frequency gives the expected layer loss cost (burning cost), before loadings for expenses, profit and parameter uncertainty.

> Explicit layer cost calculation is not yet implemented in the notebook; see the roadmap below.

---

## Excel replication

`simulated-losses.xlsx` reproduces the simulation with inverse-transform sampling:

| Distribution | Formula |
| --- | --- |
| Exponential | `=(-1/λ)*LN(RAND())` |
| Lognormal | `=LOGNORM.INV(RAND(), μ, σ)` |
| Pareto | `=xₘ*((1-RAND())^(-1/α))` |

Parameters are held on the `parameter setup` sheet and 1,500 draws on the `1500 losses` sheet. Values recalculate on every workbook refresh.

**Note:** the workbook uses lognormal *μ* = 11.82, *σ* = 2 (same 1m mean, heavier tail) rather than the notebook's *σ* = 1.

---

## Getting started

```bash
pip install numpy pandas scipy matplotlib seaborn plotly scikit-learn ipywidgets jupyter
jupyter notebook evt-excess-layer.ipynb
```

The interactive GPD sliders require a Jupyter environment with `ipywidgets` enabled. Results will differ from those above on each run, as no random seed is set.

---

## Known limitations

- **Small exceedance samples** (15–17 points for the heavy-tailed cases) lead to high shape-parameter uncertainty; no confidence intervals are reported.
- **Location is estimated freely** in `genpareto.fit`; since exceedances are already shifted to start at zero, fixing `floc=0` is the standard POT specification and would stabilise *ξ* and *σ*.
- The **R² linearity diagnostic** is run only for the exponential sample; thresholds for the lognormal and Pareto fits were chosen by judgement.
- In the lognormal and Pareto fitting cells, the printed "Excess threshold" uses the exponential sample (`loss_exp`) rather than the sample being fitted. Fitted parameters are unaffected.
- No random seed, so results are not reproducible run to run.

---

## Roadmap

- [ ] Fix `floc=0` and add profile-likelihood / bootstrap confidence intervals for *ξ* and *σ*
- [ ] Shape and modified-scale stability plots across thresholds
- [ ] Hill estimator comparison for the Pareto case
- [ ] Layer expected loss, rate-on-line and ILF curves from the fitted GPD
- [ ] Frequency–severity simulation for aggregate layer losses with reinstatements
- [ ] Sensitivity of layer cost to threshold and shape uncertainty
- [ ] Apply to a real or public large-loss dataset (e.g. Danish fire losses)

---

## References

- Embrechts, P., Klüppelberg, C. & Mikosch, T. (1997). *Modelling Extremal Events for Insurance and Finance*. Springer.
- McNeil, A. J. (1997). Estimating the tails of loss severity distributions using extreme value theory. *ASTIN Bulletin*, 27(1).
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
- Pickands, J. (1975). Statistical inference using extreme order statistics. *Annals of Statistics*, 3(1).

---

## Author

**Satish Thuwal** — actuarial modelling, severity and tail-risk analysis.
Open to collaboration on EVT, reinsurance pricing and tail-risk research.
