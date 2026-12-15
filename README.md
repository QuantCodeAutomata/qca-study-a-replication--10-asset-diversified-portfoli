# Modified Gerber Statistic Portfolio Study

Replication of the empirical paper studying the **Modified Gerber Statistic (MGS)** — a threshold-free, rank-based dependence estimator — for portfolio covariance estimation. Implements and compares MGS, MGS+Divergence overlay, MGS+Relative-Volume overlay, the original Gerber Statistic (GS), Ledoit-Wolf shrinkage (SM), and historical covariance (HC) across two portfolio studies and independent statistical validation.

---

## Repository Structure

```
├── data/
│   └── fetch_data.py          # Massive API data fetching (daily OHLCV → weekly/monthly)
├── src/
│   ├── mgs_estimator.py       # Core MGS estimator: rank transform, kernel, PSD repair, decay
│   ├── gerber_statistic.py    # Original Gerber Statistic (Gerber et al. 2022), c=0.5
│   ├── covariance.py          # Historical covariance (HC) and Ledoit-Wolf shrinkage (SM)
│   ├── optimizer.py           # cvxpy target-risk optimizer with L1 turnover penalty
│   ├── signals.py             # Divergence (price/SMA) and relative-volume (RVOL) signals
│   └── backtest.py            # Monthly rebalance backtest engine
├── exp/
│   ├── exp1_study_a.py        # Study A: 10-asset diversified portfolio (ETF proxies)
│   ├── exp2_study_b.py        # Study B: S&P 500 Top-30 large-cap portfolio
│   ├── exp3_estimator_validation.py  # Estimator unit tests + Appendix B diagnostics
│   └── exp4_statistical_analysis.py # Wilcoxon tests + parameter sensitivity tables
├── tests/
│   ├── test_mgs_estimator.py
│   ├── test_gerber_statistic.py
│   ├── test_optimizer.py
│   └── test_statistical_analysis.py
├── results/
│   └── RESULTS.md             # Full experiment findings and metrics
└── requirements.txt
```

---

## Methodology

### Modified Gerber Statistic (MGS)

For each pair of assets *i*, *j* and each observation *s* in the trailing window:

1. **Percentile rank transform:** For each asset independently, compute `F̂_i(x_{i,s})` using average ranks, yielding uniform ranks in [1/T, 1].
2. **Centre:** `u_{i,s} = F̂_i(x_{i,s}) − 0.5`, so `u ∈ [−0.5, 0.5]`.
3. **Kernel weight:**
   ```
   w_{ij,s} = ( sqrt((1+|u_i|)(1+|u_j|)) / (1 + ||u_i|−|u_j||^n) )^γ
   ```
4. **Pairwise score:**
   ```
   MGS_{ij} = Σ_s sign(u_i u_j) w_{ij,s} / Σ_s w_{ij,s}
   ```
   where `sign(0) = 0` (zero ranks contribute to denominator only).
5. **Covariance conversion:** `Σ_MGS = D M D` where `D = diag(σ_1, ..., σ_K)` from population variances.

### Signal Overlays

- **Divergence (Div):** `Div_{i,t} = P_{i,t}^W / SMA_4(P^W)_t − 1` (Study A — 4-week SMA);  
  or `Div_{i,t} = AdjClose_{i,t} / MA200_{i,t} − 1` (Study B — 200-day MA).
- **Relative Volume (RVOL):** `RVOL_{i,t} = V_{i,t} / SMA_{12}(V)_t`.
- **Blend:** `G_{ij} = 0.5 G^{return}_{ij} + 0.5 G^{signal}_{ij}`.

### Portfolio Optimisation

At each month-end, solve:

```
max_w  w'μ̂ − ψ ‖w − w_{t-1}‖₁
s.t.   w'Σ̂w ≤ σ_target²
       w'1 ≤ 1
       0 ≤ w_k ≤ 1  ∀k
```

with `ψ = 10 bps` and residual cash allowed (earns 0%).

---

## Setup

```bash
pip install -r requirements.txt
```

Set your Massive API key:
```bash
export MASSIVE_API_KEY=your_key_here
```

---

## Running Experiments

```bash
# Estimator validation (no market data needed)
python exp/exp3_estimator_validation.py

# 10-asset Study A backtest
python exp/exp1_study_a.py

# S&P 500 large-cap Study B backtest
python exp/exp2_study_b.py

# Statistical analysis (requires Study A + B outputs)
python exp/exp4_statistical_analysis.py
```

## Running Tests

```bash
pytest tests/ -v
```

All 97 tests should pass (≈1.3 s).

---

## Key Findings (see `results/RESULTS.md` for full tables)

### Study B (Large-Cap, 30 stocks)
- **MGS+Div** achieves the highest geometric return at σ=9% (10.41%) and σ=12% (13.42%).
- Wilcoxon tests: **23/35** significant at p<0.10 for MGS+Div vs comparators; **strongest vs GS** (p<0.008 at σ=9%–21%).
- **MGS+RVOL** competitive at high risk (σ=21%: 19.90% Geo Ret) but trails MGS+Div at lower risk.

### Study A (10-Asset Diversified)
- GS outperforms MGS in this ETF-proxy period (2007–2025) — attributed to limited test history vs paper's 1990–2025 index-level data.
- **MGS significantly outperforms MGS+Div** at σ=9%–15% (p<0.035), consistent with divergence overlay being less useful for a heterogeneous multi-asset universe.

### Estimator Validation
- All Appendix B kernel benchmarks match to numerical precision:
  - Corner weight `w(0.5, 0.5) = 1.500` ✅
  - Diagonal weight `w_diag(0.5) ≈ 1.354` ✅
  - Axis weight `w_axis(0.5) ≈ 0.816` ✅

---

## Assumptions & Limitations

| Item | Assumption |
|------|-----------|
| Study A universe | ETF proxies (SPY, IWM, EFA, EEM, QQQ, AGG, HYG, VNQ, GLD, GSG) |
| Study A period | 2007-07 – 2025-12 (ETF inception dates limit history vs paper's 1990) |
| Study B universe | Survivorship-biased approximation (true PiT constituent data unavailable) |
| Expected returns | Historical mean of trailing window (identical across all methods) |
| Cash return | 0% on residual cash |
| PSD repair | Eigenvalue clipping; unit diagonal re-imposed |
| HC denominator | ddof=1 |

---

Generated by [QuantCode Automata](https://qca.limex.pro).
