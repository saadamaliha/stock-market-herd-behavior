### Bayesian Belief Updating – Model Validation

We use Bayes' Rule to calculate an investor's updated belief about the fundamental value of a stock based on public information and their private signal.

To verify that our `update_belief()` function works as intended, we tested five different scenarios while keeping private signal accuracy constant at 70%.

**Table 2: Validation of Bayesian Belief Updating**

| Case | Public belief (q) | Private signal | Updated belief | Interpretation |
|---|---:|---|---:|---|
| 1 | 50% | Bullish | 70.00% | Private information increases the belief in the high-value state. |
| 2 | 50% | Bearish | 30.00% | Private information decreases the belief in the high-value state. |
| 3 | 70% | Bullish | 84.48% | Public and private information reinforce each other. |
| 4 | 70% | Bearish | 50.00% | Public and private information cancel each other out. |
| 5 | 85% | Bearish | 70.83% | Public information outweighs private information. |

All five test cases produced the expected results, validating our implementation for these scenarios.

**Connection to Information Cascade Theory**

Case 5 is particularly important for our project. Despite receiving a bearish private signal, the investor still believes that the stock is more likely to be in the high-value state. This happens because the accumulated public information outweighs their private information.

At a fixed market price of $100, the investor would buy regardless of whether they received a bullish or bearish signal. Their decision would therefore reveal no additional private information to subsequent investors.

This illustrates how an information cascade can arise even when investors use Bayes' Rule to make rational decisions. It also demonstrates why observing more trading decisions does not necessarily mean that more information is entering the market.

Validation of Independent Investors
Private signal accuracy is fixed at 70%.
Private signal	Investor belief	Interpretation
Bullish	0.700	Investor favors the high-value state.
Bearish	0.300	Investor favors the low-value state.

Independent investors form their beliefs solely based on their private information, regardless of previous investors' decisions.
Validation of Herd Investors
For this experiment, we assume:
- Private signal accuracy: 70%
- Private signal: Bearish
- Private belief: 0.3
- Market sentiment: 0.8 (80% of previous decisions were buys)
We vary the level of social influence while keeping all other variables constant.
Social influence (α)	Private information weight	Market sentiment weight	Belief score	Expected decision at $100
0.00	100%	0%	0.300	Sell
0.25	75%	25%	0.425	Sell
0.50	50%	50%	0.550	Buy
0.75	25%	75%	0.675	Buy
1.00	0%	100%	0.800	Buy