# Information Cascades and Stock Market Inefficiency

**Authors:** Sa’ada Maliha Umaima and Ivy Njuguna  
**Course:** COM 313 – Topics in Algorithmic Game Theory  
**Institution:** Connecticut College

## Overview

This project examines how information cascades, investor behavior, asymmetric information, and market liquidity affect stock market efficiency. We simulate sequential investor decisions and analyze their effects on price discovery, mispricing, and financial risk. We also analyze historical GameStop data to provide real-world context.

## Simulation Model

The market starts at $100 with a hidden fundamental value of either $80 or $120. Investors receive private signals and choose to buy, sell, or hold based on their estimated returns.

We compare three investor strategies:

- **Independent:** Investors rely on private information.
- **Bayesian:** Investors combine private information with public beliefs inferred from previous decisions.
- **Herd:** Investors combine private beliefs with observed market sentiment.

Prices respond to trading decisions using a log-linear price impact model:

$$P_{t+1} = P_t e^{\lambda a_t}$$

Here, λ is the price impact coefficient and a represents a buy (+1), sell (−1), or hold (0) decision.

## Analysis

- Historical GameStop price, volume, volatility, and drawdown analysis
- Controlled information cascade and price feedback experiments
- Monte Carlo simulations across investor strategies, social influence, information quality, and price impact
- Paired statistical tests with Holm correction
- Financial and pricing risk analysis using Value at Risk and Expected Shortfall
- Robustness checks for signal accuracy, trading thresholds, market size, and information heterogeneity

The main and robustness experiments include 43,500 simulated markets.

## Key Findings

- Bayesian investors generally achieve lower mispricing than independent and herd investors.
- Excessive social influence can reduce information revelation and increase tail risk.
- Price feedback can disrupt information cascades by changing trading incentives.
- Heterogeneous information quality can improve decision accuracy and reduce extreme mispricing, even when average signal accuracy remains constant.
- The benefits of increasing market size diminish as prices and beliefs stabilize.

## Repository Structure

| Directory | Description |
|---|---|
| `simulation/` | Market model, investor strategies, experiments, and metrics |
| `analysis/` | Historical analysis, statistical tests, risk analysis, and visualizations |
| `data/` | Historical market data (shared separately) |
| `results/` | Experimental results, summary statistics, and figures |

## Setup

Run the following commands from the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For macOS/Linux, activate the environment using `source .venv/bin/activate`.

## Running the Analysis

### Historical Analysis

```bash
python -m analysis.historical_data
python -m analysis.historical_analysis
python -m analysis.visualization
python -m analysis.volume_return_analysis
```

### Controlled Experiments

```bash
python -m simulation.experiments
python -m simulation.dynamic_experiments
```

### Monte Carlo and Statistical Analysis

```bash
python -m simulation.monte_carlo
python -m analysis.monte_carlo_analysis
python -m analysis.risk_analysis
```

### Robustness Analysis

```bash
python -m simulation.robustness
```

### Visualizations

```bash
python -m analysis.simulation_visualization
python -m analysis.robustness_visualization
```

## Limitations

The model assumes fixed fundamental values, conditionally independent private signals, publicly known signal accuracies, and constant price impact. It is not calibrated to real financial markets. The historical analysis provides context rather than causal evidence of information cascades.

## Future Work:
### Interactive Dashboard: 
It will use the existing simulation engine and research results to visualize market prices, investor beliefs, trading decisions, information cascades, and market performance.

## References

- Bikhchandani, Hirshleifer, and Welch (1992). *A Theory of Fads, Fashion, Custom, and Cultural Change as Informational Cascades.*
- Avery and Zemsky (1998). *Multidimensional Uncertainty and Herd Behavior in Financial Markets.*
- Farmer and Joshi (2002). *The Price Dynamics of Common Trading Strategies.*
- Easley and Kleinberg (2010). *Networks, Crowds, and Markets.*
- U.S. Securities and Exchange Commission (2021). *Staff Report on Equity and Options Market Structure Conditions in Early 2021.*
