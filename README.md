# Pay Down or Invest? A Stochastic Model of Post-Grad Capital Allocation

**AMS 325 group project, Stony Brook University**
Team: Victoria Irizarry · Irene Wu · Edward Kwong · Theodore Rivera

## Research question
A new graduate has student debt *D* at APR *r* and a fixed monthly budget *B* for debt and investing.
What share **α** of the discretionary budget (*B* − minimum payment) should go to extra loan prepayment
instead of the stock market? How does the answer change with *r*, market drift μ, volatility σ, the time horizon,
and the graduate's risk aversion?

## Model
| Component | Implementation | File |
|---|---|---|
| Market | GBM from scratch, both the exact solution and Euler–Maruyama | `src/gradsim/gbm.py` |
| Loan | Fixed-rate monthly amortisation, prepayment allowed | `src/gradsim/debt.py` |
| Strategy | Fixed split α ∈ [0,1]; after payoff, the whole budget is invested | `src/gradsim/strategies.py` |
| Engine | Vectorised Monte Carlo with common random numbers across strategies | `src/gradsim/simulate.py` |
| Metrics | Percentiles, P(A beats B), CVaR, CRRA certainty equivalent, MC standard error | `src/gradsim/metrics.py` |
| Calibration | MLE of μ, σ from historical log returns (yfinance, optional) | `src/gradsim/calibrate.py` |
| Real data | S&P 500 loaders, GBM diagnostics, historical backtest, block bootstrap | `src/gradsim/historical.py` |

## Quick start
```bash
git clone <repo-url> && cd graduate-capital-simulator
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                         # 19 tests should pass
python scripts/run_baseline.py # prints a results table, writes figures/
python scripts/real_data_test.py # calibrates on real S&P 500 data, writes results/ and figures/real_*.png
python scripts/convergence_study.py # Euler vs. exact GBM: strong/weak convergence, writes figures/convergence.png
python scripts/block_sensitivity.py # bootstrap block-length check, writes results/block_sensitivity.md
```

## Baseline results (placeholder parameters μ = 8%, σ = 16%; see `results/` for calibrated runs)
$30k loan at 6.5%, $800/month budget, 20-year horizon, μ = 8%, σ = 16%, 20,000 paths:

- Invest-first beats payoff-first on only **~51%** of paths, which is close to a coin flip.
- `figures/breakeven_heatmap.png`: the 50% line follows **r ≈ μ − σ²/2** (the *median* growth rate), not r ≈ μ.
  Volatility drag is the key mathematical result to explain in the report.
- `figures/alpha_sweep.png`: at these parameters, α shifts 20-year wealth by only about 1%. Splits with α between 0.2 and 0.4
  have the best 5th percentile, 5% CVaR and certainty equivalents (γ = 3, 8).

## Roadmap
- [x] **Calibrate** μ, σ from S&P 500 total-return data (Shiller 1926–2023 + ^SP500TR 1988–2024). See `results/real_data_results.md`.
- [x] **Verification study**: weak and strong error of Euler vs. the exact scheme; convergence plots. Measured strong order 0.55 (theory 0.5) and weak order 0.98 (theory 1). See `scripts/convergence_study.py`, `results/convergence_results.md`, `figures/convergence.png`.
- [x] **Scenario sweeps**: prepayment share α (0–1), loan APR × market drift μ breakeven map, risk aversion γ ∈ {1, 3, 8}. See `scripts/run_baseline.py`.
- [x] **Extension 2**: bootstrap historical returns as a non-parametric benchmark (`historical.py`). Block-length check (6, 12, 24, 36 months): invest-first wins 69–72% at 6.5% APR and the breakeven APR stays at 10.0–10.5%. See `scripts/block_sensitivity.py`, `results/block_sensitivity.md`.

### Not implemented (future work, discussed in the report)
- Merton (1976) jump-diffusion for fat tails and crashes
- Employer 401(k) match and a "match-first" strategy
- Income shocks / job loss; stochastic loan rates (Vasicek)
- Out of scope: taxes, income-driven repayment, forgiveness programs

## Team roles
| Role | Owner | Scope |
|---|---|---|
| Model & math | Edward Kwong/ Theodore Rivera | Derivations, volatility drag, jump-diffusion spec, report §2 |
| Simulation engine | Irene Wu | `gbm.py`, `simulate.py`, performance, extensions |
| Data & verification | Victoria Irizarry | `calibrate.py`, convergence study, tests |
| Visualization & report | Edward Kwong/Theodore Rivera/Irene Wu/Victoria Irizarry | figures, slides, report assembly |

## Workflow
- Branch per feature: `git checkout -b feature/jump-diffusion`, then open a PR, and a teammate reviews it before merging.
- Everyone commits under their own account (the course checks individual contributions).
- `pytest` must pass before merging. Add a test for every new model component.
- Record AI assistance in `AI_LOG.md` (course requirement).

## Repository contents
- `src/gradsim/`: the simulation package (loan, GBM, strategies, engine, metrics, calibration, historical data)
- `tests/`: 19 pytest unit tests
- `scripts/`: experiments that regenerate every figure and table in the report
- `data/`: Shiller and Yahoo ^SP500TR S&P 500 data, with provenance in `data/README.md`
- `results/`: generated result tables (`real_data_results.md`, `convergence_results.md`, `block_sensitivity.md`)
- `figures/`: generated figures used in the report and slides
- `AI_LOG.md`: record of AI assistance (course requirement)

## References 
- Glasserman, P. (2003). Monte Carlo methods in financial engineering (Vol. 53). Springer Science & Business Media.
- Higham, D. J. (2001). An algorithmic introduction to numerical simulation of stochastic differential equations. SIAM Review, 43(3), 525–546. https://doi.org/10.1137/S0036144500378302 
- Kloeden, P. E., & Platen, E. (1992). Numerical solution of stochastic differential equations. Springer-Verlag.
- Markakis, C. (2026). AMS 325: Computing and Programming Fundamentals in Applied Mathematics and Statistics [Course lecture notes]. Department of Applied Mathematics and Statistics, Stony Brook University.
- Merton, R. C. (1976). Option pricing when underlying stock returns are discontinuous. Journal of Financial Economics, 3(1-2), 125–144. https://doi.org/10.1016/0304-405X(76)90022-2 
- Shiller, R. J. (2015). Irrational Exuberance (3rd ed.). Princeton University Press. (Online S&P 500 monthly total return data retrieved from http://www.econ.yale.edu/~shiller/data.htm). 
- Working, H. (1960). Note on the correlation of first differences of averages in a random chain. Econometrica, 28(4), 916–918. https://doi.org/10.2307/1907574 
