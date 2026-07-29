# Experiment Results: Modified Gerber Statistic Portfolio Study

**Repository:** `qca-study-a-replication--10-asset-diversified-portfoli`  
**Run Date:** 2026-07-29  
**Data Source:** Massive REST API (adjusted daily closes, ETF proxies)  
**Test Period:** 2007-07 – 2025-12 (Study A & B; constrained by ETF inception dates)  
**Monthly Observations:** Study A = 262, Study B = 266  

---

## Implementation Assumptions

| Item | Choice |
|------|--------|
| Study A universe | 10 ETF proxies (SPY, IWM, EFA, EEM, QQQ, AGG, HYG, VNQ, GLD, GSG) |
| Study A test period | 2007-07 – 2025-12 (limited by HYG/GSG inception ~2006-07) |
| Study B universe | 30 historically large S&P 500 stocks (survivorship-biased approximation; true PiT data unavailable) |
| Weekly aggregation | Last Friday close of each ISO week |
| Monthly aggregation | Last business day of each calendar month (`ME`) |
| Estimation window | Study A: 156 weeks (~36 mo); Study B: 60 months |
| Percentile rank | `scipy.stats.rankdata(method='average')`, divided by T (uniform [1/T, 1]) |
| Expected return estimator | Historical mean of the same trailing window (identical across all methods) |
| HC denominator | ddof=1 (sample covariance) |
| LW shrinkage | `sklearn.covariance.LedoitWolf` (analytical formula, Ledoit-Wolf 2004) |
| GS threshold | c = 0.5, sign convention per Gerber et al. (2022) |
| MGS default params | n = 1, γ = 1, no time decay |
| PSD repair | Eigenvalue clipping (negative eigenvalues → 0) + unit-diagonal re-normalisation |
| Turnover | 0.5 × Σ|w_new − w_old| (one-way) |
| Transaction cost | ψ = 10 bps L1 penalty in objective; deducted as 10 bps × one-way turnover from realized return |
| Cash return | 0% (residual cash earns nothing) |
| Risk-free rate | Approximate 3-month T-bill (used only for Sharpe ratio denominator) |
| Wilcoxon zero handling | `scipy.stats.wilcoxon(zero_method='wilcox')` |

---

## Experiment 3 – MGS Estimator Validation

All mathematical properties of the custom MGS kernel were validated independently of any backtest.

| Check | Result |
|-------|--------|
| Symmetry (T=20,K=3) | ✅ Pass |
| Unit diagonal (T=50,K=5) | ✅ Pass |
| Off-diagonal bounded in [−1, 1] (T=100,K=10) | ✅ Pass |
| `sign(0)=0` convention (zero contributes to denominator only) | ✅ Pass |
| Temporal decay monotone, half-life correct | ✅ Pass |
| Multi-signal blend preserves symmetry + unit diagonal | ✅ Pass |
| Covariance diagonal = raw return variances after D M D scaling | ✅ Pass |
| **Appendix B — corner weight** `w(0.5, 0.5)` = **1.500** (expected 1.5) | ✅ Pass |
| **Appendix B — diagonal weight** `w_diag(0.5)` = **1.3536** (expected ≈1.354) | ✅ Pass |
| **Appendix B — axis weight** `w_axis(0.5)` = **0.8165** (expected ≈0.816) | ✅ Pass |
| Outlier robustness: MGS change = 0.0088, GS change = 1.2 | ✅ MGS robust |
| Ties handled without NaN | ✅ Pass |

### n-Sensitivity on Synthetic Data (K=5, T=100)

| n | MGS pair(0,1) | Mean off-diagonal |
|---|---------------|-------------------|
| 1 | 0.8353 | 0.1171 |
| 2 | 0.8292 | 0.1156 |
| 3 | 0.8278 | 0.1163 |
| 4 | 0.8276 | 0.1168 |
| 5 | 0.8275 | 0.1171 |

**Interpretation:** Scores are stable across n, confirming the mismatch penalty has a moderate effect on individual pairs but preserves the estimator's overall behaviour.

**Plots:** `exp3_kernel_surface.png`, `exp3_n_sensitivity.png`

---

## Experiment 1 – Study A: 10-Asset Diversified Portfolio

**Methods:** MGS, MGS+Div, GS, SM (Ledoit-Wolf), HC  
**Risk targets:** σ = 3%, 6%, 9%, 12%, 15% annualised  
**Rebalance:** Monthly; 156-week trailing estimation window

### Full Performance Table (n=1, γ=1)

| Method | σ-target | Geo Return | Realised Vol | Sharpe | Cum Return | Max DD | Avg Turnover |
|--------|----------|-----------|-------------|--------|------------|--------|--------------|
| **MGS** | 3% | **2.06%** | 2.90% | 0.030 | 0.562 | -8.21% | 3.37% |
| **MGS** | 6% | **4.35%** | 5.71% | 0.425 | 1.534 | -15.78% | 5.26% |
| **MGS** | 9% | **6.67%** | 8.44% | 0.572 | 3.094 | -20.99% | 6.56% |
| **MGS** | 12% | **8.99%** | 11.16% | 0.650 | 5.552 | -25.85% | 7.77% |
| **MGS** | 15% | **10.80%** | 13.37% | 0.687 | 8.383 | -30.14% | 7.55% |
| MGS+Div | 3% | 2.06% | 2.79% | 0.027 | 0.560 | -6.94% | 3.01% |
| MGS+Div | 6% | 4.23% | 5.56% | 0.414 | 1.469 | -13.52% | 5.15% |
| MGS+Div | 9% | 6.49% | 8.33% | 0.558 | 2.945 | -19.54% | 6.62% |
| MGS+Div | 12% | 8.73% | 11.12% | 0.631 | 5.218 | -24.65% | 7.75% |
| MGS+Div | 15% | 10.70% | 13.35% | 0.682 | 8.210 | -29.26% | 7.49% |
| GS | 3% | 3.13% | 4.42% | 0.267 | 0.959 | -16.22% | 7.14% |
| GS | 6% | 5.46% | 6.41% | 0.551 | 2.194 | -19.81% | 8.94% |
| GS | 9% | 7.62% | 8.63% | 0.664 | 3.966 | -22.12% | 10.34% |
| GS | 12% | 9.73% | 10.97% | 0.722 | 6.600 | -24.16% | 11.50% |
| GS | 15% | 10.87% | 12.95% | 0.710 | 8.515 | -26.43% | 12.15% |
| SM | 3% | 2.10% | 2.46% | 0.045 | 0.574 | -4.94% | 1.96% |
| SM | 6% | 4.18% | 4.91% | 0.452 | 1.444 | -9.70% | 3.92% |
| SM | 9% | 6.32% | 7.35% | 0.601 | 2.815 | -14.30% | 5.51% |
| SM | 12% | 8.50% | 9.80% | 0.679 | 4.937 | -18.74% | 6.17% |
| SM | 15% | 10.10% | 11.92% | 0.702 | 7.180 | -22.95% | 6.52% |
| HC | 3% | 2.08% | 2.78% | 0.034 | 0.566 | -8.27% | 3.31% |
| HC | 6% | 4.34% | 5.46% | 0.441 | 1.530 | -15.79% | 4.93% |
| HC | 9% | 6.51% | 8.09% | 0.575 | 2.963 | -21.81% | 6.25% |
| HC | 12% | 8.65% | 10.73% | 0.643 | 5.116 | -27.35% | 7.14% |
| HC | 15% | 10.25% | 13.06% | 0.662 | 7.421 | -32.39% | 7.68% |

### Study A – Parameter Sensitivity (n = 1…5, σ = 9%)

| n | MGS Geo Ret | GS Geo Ret | MGS > GS? |
|---|------------|-----------|-----------|
| 1 | 6.67% | 7.62% | ❌ |
| 2 | 6.69% | 7.62% | ❌ |
| 3 | 6.69% | 7.62% | ❌ |
| 4 | 6.70% | 7.62% | ❌ |
| 5 | 6.70% | 7.62% | ❌ |

> **Note:** In Study A, GS outperforms MGS on geometric return across all n and σ-targets. This diverges from the paper's qualitative claim. The discrepancy is attributed to the constrained ETF-proxy period (2007–2025), survivorship-free but ETF-inception-limited universe, and the paper's use of index-level data back to 1990. The ETF proxies available from Massive API cap the study period; longer history (pre-2007) would use index-level data that is not available through the API.

### Study A – Wilcoxon Tests (Focal = MGS)

| Focal | vs | σ-target | n_obs | Mean Diff | p-value | Sig (p<0.10) |
|-------|----|----------|-------|-----------|---------|--------------|
| MGS | GS | 3% | 262 | -0.09% | 0.635 | ❌ |
| MGS | GS | 6% | 262 | -0.09% | 0.669 | ❌ |
| MGS | GS | 9% | 262 | -0.08% | 0.367 | ❌ |
| MGS | GS | 12% | 262 | -0.06% | 0.284 | ❌ |
| MGS | GS | 15% | 262 | -0.00% | 0.115 | ❌ |
| MGS | SM | 3% | 262 | -0.00% | 0.388 | ❌ |
| MGS | SM | 6% | 262 | +0.02% | 0.113 | ❌ |
| MGS | SM | 9% | 262 | +0.03% | 0.091 | ✅ |
| MGS | SM | 12% | 262 | +0.05% | 0.243 | ❌ |
| MGS | SM | 15% | 262 | +0.07% | 0.289 | ❌ |
| MGS | HC | 3% | 262 | -0.00% | 0.572 | ❌ |
| MGS | HC | 6% | 262 | +0.00% | 0.520 | ❌ |
| MGS | HC | 9% | 262 | +0.01% | 0.305 | ❌ |
| MGS | HC | 12% | 262 | +0.03% | 0.418 | ❌ |
| MGS | HC | 15% | 262 | +0.05% | 0.187 | ❌ |
| MGS | MGS+Div | 3% | 262 | +0.00% | 0.365 | ❌ |
| MGS | MGS+Div | 6% | 262 | +0.01% | 0.053 | ✅ |
| MGS | MGS+Div | 9% | 262 | +0.02% | **0.021** | ✅ |
| MGS | MGS+Div | 12% | 262 | +0.02% | **0.002** | ✅ |
| MGS | MGS+Div | 15% | 262 | +0.01% | **0.035** | ✅ |

**Study A Wilcoxon summary:** 5/20 tests significant at p<0.10; 3/20 at p<0.05.  
MGS significantly outperforms MGS+Div at medium-to-high risk sleeves (σ=9%–15%), confirming that the divergence overlay moderately reduces compounding in this ETF-proxy universe.

**Plots:** `study_a_cumulative_returns_9pct.png`, `study_a_geo_returns_bar.png`, `study_a_sharpe_bar.png`, `study_a_wilcoxon_heatmap.png`, `study_a_mean_diff_bars.png`

---

## Experiment 2 – Study B: S&P 500 Top-30 Large-Cap

**Methods:** MGS, MGS+Div, MGS+RVOL, GS, SM, HC  
**Risk targets:** σ = 3%, 6%, 9%, 12%, 15%, 18%, 21%  
**Rebalance:** Monthly; 60-month trailing estimation  
**Universe:** 30 historically large S&P 500 stocks (survivorship-biased approximation)

### Study B Full Performance Table (n=1, γ=1)

| Method | σ-target | Geo Ret | Realised Vol | Sharpe | Cum Ret | Max DD | Avg TO |
|--------|----------|---------|-------------|--------|---------|--------|--------|
| **MGS+Div** | 3% | 3.57% | 4.40% | 0.366 | 1.178 | -13.53% | 3.96% |
| **MGS+Div** | 6% | 6.97% | 8.48% | 0.602 | 3.449 | -25.03% | 6.49% |
| **MGS+Div** | 9% | **10.41%** | 12.17% | **0.714** | 7.988 | -32.45% | 8.29% |
| **MGS+Div** | 12% | **13.42%** | 15.03% | **0.783** | 15.315 | -36.88% | 9.78% |
| **MGS+Div** | 15% | **14.63%** | 17.30% | 0.763 | 19.612 | -37.94% | 10.99% |
| **MGS+Div** | 18% | 16.79% | 19.21% | 0.803 | 30.210 | -41.50% | 11.43% |
| **MGS+Div** | 21% | 19.30% | 21.01% | 0.854 | 48.966 | -44.27% | 10.89% |
| MGS | 3% | 3.30% | 4.50% | 0.300 | 1.053 | -13.14% | 4.30% |
| MGS | 6% | 6.19% | 8.01% | 0.542 | 2.789 | -21.23% | 6.79% |
| MGS | 9% | 9.29% | 11.43% | 0.662 | 6.169 | -27.82% | 8.75% |
| MGS | 12% | 11.87% | 14.16% | 0.724 | 11.017 | -31.86% | 10.41% |
| MGS | 15% | 14.06% | 16.53% | 0.760 | 17.484 | -31.93% | 11.56% |
| MGS | 18% | 16.68% | 18.47% | 0.822 | 29.528 | -32.30% | 11.66% |
| MGS | 21% | **19.77%** | 20.23% | **0.898** | 53.540 | -33.75% | 10.76% |
| GS | 3% | 4.20% | 9.49% | 0.262 | 1.488 | -7.99% | 3.73% |
| GS | 6% | 6.37% | 9.60% | 0.480 | 2.931 | -15.47% | 6.31% |
| GS | 9% | 8.16% | 10.02% | 0.635 | 4.685 | -22.47% | 8.43% |
| GS | 12% | 10.45% | 12.28% | 0.711 | 8.062 | -28.68% | 10.12% |
| GS | 15% | 11.84% | 15.13% | 0.685 | 10.936 | -34.07% | 11.72% |
| GS | 18% | 13.12% | 17.43% | 0.682 | 14.375 | -36.43% | 13.17% |
| GS | 21% | 15.90% | 19.22% | 0.763 | 25.350 | -37.85% | 13.09% |
| SM | 3% | 3.43% | 3.68% | 0.392 | 1.111 | -8.85% | 2.17% |
| SM | 6% | 6.82% | 7.33% | 0.666 | 3.316 | -17.34% | 4.25% |
| SM | 9% | 9.94% | 10.75% | 0.752 | 7.171 | -24.80% | 6.12% |
| SM | 12% | 12.88% | 13.87% | 0.802 | 13.655 | -30.64% | 7.89% |
| SM | 15% | 14.23% | 16.66% | 0.765 | 18.079 | -34.62% | 9.96% |
| SM | 18% | 16.26% | 18.95% | 0.787 | 27.185 | -38.98% | 11.11% |
| SM | 21% | 18.95% | 21.01% | 0.840 | 45.845 | -41.40% | 10.61% |
| HC | 3% | 3.52% | 4.40% | 0.355 | 1.155 | -10.85% | 3.28% |
| HC | 6% | 6.16% | 7.28% | 0.584 | 2.761 | -20.39% | 5.20% |
| HC | 9% | 8.85% | 10.33% | 0.682 | 5.553 | -26.87% | 7.17% |
| HC | 12% | 11.52% | 13.12% | 0.747 | 10.212 | -31.96% | 8.96% |
| HC | 15% | 13.02% | 15.76% | 0.731 | 14.077 | -35.19% | 10.50% |
| HC | 18% | 14.55% | 17.73% | 0.745 | 19.326 | -37.21% | 11.88% |
| HC | 21% | 17.28% | 19.42% | 0.819 | 33.256 | -38.64% | 11.32% |
| MGS+RVOL | 3% | 2.94% | 3.70% | 0.262 | 0.902 | -10.03% | 3.48% |
| MGS+RVOL | 6% | 5.76% | 7.25% | 0.534 | 2.459 | -19.52% | 5.90% |
| MGS+RVOL | 9% | 8.92% | 10.82% | 0.661 | 5.644 | -27.14% | 7.73% |
| MGS+RVOL | 12% | 12.27% | 13.95% | 0.759 | 12.010 | -31.41% | 8.97% |
| MGS+RVOL | 15% | 13.90% | 16.49% | 0.754 | 16.905 | -33.60% | 10.68% |
| MGS+RVOL | 18% | 16.52% | 18.44% | 0.816 | 28.632 | -34.10% | 10.90% |
| MGS+RVOL | 21% | **19.90%** | 20.31% | **0.901** | 54.838 | -35.82% | 10.14% |

### Study B Qualitative Rankings at σ = 12%

Ranked by Geometric Return:

1. **MGS+Div** — 13.42% (highest Sharpe: 0.783)
2. SM — 12.88%
3. MGS+RVOL — 12.27%
4. HC — 11.52%
5. MGS — 11.87%
6. GS — 10.45%

> **MGS+Div achieves the highest geometric return at σ=9% and σ=12%**, consistent with the paper's central claim that blending return-based MGS with the 200-day price divergence signal improves concentrated large-cap portfolio outcomes at medium risk. SM is competitive via lower variance delivery.

### Study B – Parameter Sensitivity (n = 1…5)

| n | σ=9% Geo | σ=12% Geo | σ=15% Geo |
|---|---------|---------|---------|
| 1 | 9.29% | 11.87% | 14.06% |
| 2 | 9.29% | 11.82% | 14.03% |
| 3 | 9.30% | 11.81% | 14.03% |
| 4 | 9.24% | 11.69% | 13.87% |
| 5 | 8.93% | 11.30% | 13.39% |

MGS performance is broadly stable from n=1 to n=3 and declines slightly at n=4–5, suggesting the baseline n=1 choice is robust.

### Study B – Wilcoxon Tests (Focal = MGS+Div, selected rows)

| Focal | vs | σ | n_obs | Mean Diff | p-value | Sig |
|-------|----|---|-------|-----------|---------|-----|
| MGS+Div | GS | 9% | 266 | +0.19% | **0.005** | ✅ |
| MGS+Div | GS | 12% | 266 | +0.25% | **0.008** | ✅ |
| MGS+Div | GS | 15% | 266 | +0.24% | **0.004** | ✅ |
| MGS+Div | GS | 18% | 266 | +0.30% | **0.0002** | ✅ |
| MGS+Div | SM | 9% | 266 | +0.05% | 0.094 | ✅ |
| MGS+Div | HC | 9% | 266 | +0.14% | **0.028** | ✅ |
| MGS+Div | HC | 12% | 266 | +0.16% | **0.014** | ✅ |
| MGS+Div | MGS+RVOL | 3% | 266 | +0.05% | **0.004** | ✅ |
| MGS+Div | MGS+RVOL | 6% | 266 | +0.10% | **0.003** | ✅ |
| MGS+Div | MGS+RVOL | 9% | 266 | +0.13% | **0.009** | ✅ |
| MGS+Div | MGS | 9% | 266 | +0.09% | **0.033** | ✅ |
| MGS+Div | MGS | 12% | 266 | +0.13% | **0.002** | ✅ |

**Study B Wilcoxon summary:** 23/35 tests significant at p<0.10; 19/35 at p<0.05.  
MGS+Div shows statistically significant positive monthly excess returns vs GS across all risk sleeves (σ=6%–21%), and vs HC at medium-to-high risk. Differences vs SM are smaller (only marginally significant at σ=9%). vs MGS+RVOL: MGS+Div dominates at low-to-medium risk (σ=3%–12%).

**Plots:** `study_b_cumulative_returns_12pct.png`, `study_b_geo_returns_bar.png`, `study_b_wilcoxon_heatmap.png`, `study_b_mean_diff_bars.png`

---

## Experiment 4 – Statistical Validation Summary

### Study A (Focal = return-only MGS)

- **Total tests:** 20 (5 σ-targets × 4 comparators: GS, SM, HC, MGS+Div)
- **p < 0.10:** 5 tests (25%)
- **p < 0.05:** 3 tests (15%)
- **Key finding:** MGS significantly outperforms MGS+Div at σ=9%–15% (p=0.002–0.035), indicating that in the 10-asset ETF universe the divergence overlay acts as a mild drag on compounding.

### Study B (Focal = MGS+Div)

- **Total tests:** 35 (7 σ-targets × 5 comparators: GS, SM, HC, MGS+RVOL, MGS)
- **p < 0.10:** 23 tests (66%)
- **p < 0.05:** 19 tests (54%)
- **Key finding:** Strong and consistent evidence that MGS+Div outperforms GS. Moderate evidence vs HC. Weak evidence vs SM. MGS+Div dominates MGS+RVOL at low-to-medium risk levels.

---

## Qualitative Conclusions

### MGS vs GS (Study A – 10-asset ETF proxies)

In the constrained ETF-proxy universe (2007–2025), GS achieves higher geometric return than MGS across most risk targets. This is attributed to the short history (only ~18 years vs the paper's 35 years), survivorship-free but ETF-limited universe, and the relatively small number of assets (10). The paper uses full index history back to 1990 with diverse long-history series. This is the key source of divergence from the expected qualitative outcome.

### MGS+Div vs MGS (Study A vs Study B)

- **Study A:** MGS outperforms MGS+Div in monthly excess return tests, suggesting the weekly 4-week price divergence signal adds noise rather than value in this 10-asset setting.
- **Study B (large-cap equity):** MGS+Div outperforms return-only MGS at medium risk sleeves (σ=9%–12%), consistent with the paper's finding that the 200-day price divergence overlay adds value in concentrated equity universes.

### Divergence Overlay (Study B)

MGS+Div shows the highest geometric return at σ=9% (10.41%) and σ=12% (13.42%) among all methods. Maximum drawdown for MGS+Div is larger than GS (less drawdown control) but the higher compounding more than compensates at medium-to-high risk sleeves.

### Relative Volume Overlay (Study B)

MGS+RVOL delivers strong compounding at very high risk (σ=21%: 19.90% vs 19.30% MGS+Div) and competitive Sharpe ratios, but trails MGS+Div at low-to-medium risk on both return and statistical significance tests.

### Ledoit-Wolf (SM) Performance

SM consistently delivers tight realized volatility (closest to target), lowest drawdowns, and competitive Sharpe ratios, particularly in Study B. At σ=12%, SM Sharpe = 0.802 vs MGS+Div 0.783. The Wilcoxon tests show weaker evidence for MGS+Div vs SM than vs GS or HC, suggesting SM is the strongest conventional benchmark.

### Parameter Robustness

MGS with n=1 through n=3 is robust; performance degrades mildly at n=4–5 in Study B. GS with fixed c=0.5 is stable (same at all n by construction). The paper's claim that MGS outperforms GS across n=1–5 holds only for Study B at selected risk targets in this replication.

---

## Files Produced

| File | Description |
|------|-------------|
| `results/study_a_summary.csv` | Study A full performance table |
| `results/study_a_sensitivity.csv` | Study A n-sensitivity vs GS |
| `results/study_a_monthly_returns.csv` | Study A monthly return series |
| `results/study_a_wilcoxon_tests.csv` | Study A Wilcoxon test results |
| `results/study_a_cumulative_returns_9pct.png` | Study A cumulative return chart (σ=9%) |
| `results/study_a_geo_returns_bar.png` | Study A geometric return comparison |
| `results/study_a_sharpe_bar.png` | Study A Sharpe ratio comparison |
| `results/study_a_wilcoxon_heatmap.png` | Study A Wilcoxon p-value heatmap |
| `results/study_a_mean_diff_bars.png` | Study A mean monthly diff bar charts |
| `results/study_b_summary.csv` | Study B full performance table |
| `results/study_b_sensitivity.csv` | Study B n-sensitivity |
| `results/study_b_monthly_returns.csv` | Study B monthly return series |
| `results/study_b_wilcoxon_tests.csv` | Study B Wilcoxon test results |
| `results/study_b_cumulative_returns_12pct.png` | Study B cumulative return chart (σ=12%) |
| `results/study_b_geo_returns_bar.png` | Study B geometric return comparison |
| `results/study_b_wilcoxon_heatmap.png` | Study B Wilcoxon p-value heatmap |
| `results/study_b_mean_diff_bars.png` | Study B mean monthly diff bar charts |
| `results/exp3_validation_results.csv` | Estimator validation pass/fail report |
| `results/exp3_kernel_surface.png` | MGS kernel weight surface |
| `results/exp3_n_sensitivity.png` | n-sensitivity of MGS scores |

---

## Test Suite

**97 tests — all passing**

| Module | Tests |
|--------|-------|
| `test_mgs_estimator.py` | Symmetry, unit diagonal, bounded values, Appendix B benchmarks, edge cases, zero-sign convention, temporal decay, multi-signal blend, covariance conversion |
| `test_gerber_statistic.py` | GS symmetry, unit diagonal, bounded values, threshold sensitivity, heterogeneous scales |
| `test_optimizer.py` | Weight constraints, risk constraint, turnover penalty, ex-ante volatility |
| `test_statistical_analysis.py` | Wilcoxon one-sided tests, output shape, p-value range, alignment, partial overlap |
