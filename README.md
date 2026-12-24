# Market risk analyst: the desk breaches its VaR limit

A **simulated teaching case** (synthetic data, $ millions). A five-position desk has a 1-day 99% VaR limit. Overnight volatility rises, correlations rise and one position grows. The analyst has to explain the breach, find where the risk sits and recommend the cheapest way back under the limit.

![The breach, why VaR rose, and two ways back under the limit](var_limit_breach.png)

A **limit breach** (VaR above its limit) is not the same as a **backtesting exception** (a loss bigger than the VaR number, covered in Day 5). This project is about the first.

## Setup
- Positions (notional, $m): Equity 60, Rates 100, FX 40, Credit 50 growing to 65, Commodity 30.
- Daily volatility moves from 1.0%, 0.4%, 0.6%, 0.5%, 1.5% to 1.3%, 0.4%, 0.6%, 0.8%, 1.9% (rates and FX unchanged).
- Correlations between positions rise, for example equity-credit from 0.50 to 0.80, and rates stop hedging equity (-0.30 to 0.00).
- VaR is parametric (delta-normal): 2.326 x portfolio standard deviation. The limit (3.0) is sized so that the desk starts at about 80% utilisation. The size of the shock is illustrative.

## Result 1: the breach
| | VaR ($m) | Share of limit |
|---|---|---|
| Yesterday | 2.43 | 81% |
| Today | 4.22 | 141% |

Diversification benefit (1 minus portfolio VaR over the sum of stand-alone VaRs) fell from 46% to 28%.

## Result 2: why VaR rose (+1.79)
Each change is applied in turn and the results are averaged over all 6 orders, because any single order gives a different answer.

| Cause | Change in VaR ($m) | Share |
|---|---|---|
| Volatility | +0.82 | 46% |
| Correlation | +0.80 | 44% |
| Positions | +0.17 | 10% |

Order matters: volatility alone is worth +0.70 if applied first and +0.95 if applied last. The position that grew (credit) explains only a tenth of the increase.

## Result 3: where today's VaR sits (component VaR, sums to the total)
| Position | Share of notional | Component VaR ($m) | Share of VaR |
|---|---|---|---|
| Equity | 20% | 1.58 | 37% |
| Credit | 22% | 1.05 | 25% |
| Commodity | 10% | 0.97 | 23% |
| FX | 14% | 0.32 | 8% |
| Rates | 34% | 0.30 | 7% |

## Result 4: two ways back under the limit
| Fix | Notional sold | By position (Equity, Rates, FX, Credit, Commodity) | VaR after |
|---|---|---|---|
| Pro-rata cut | 85.2 | 17.3, 28.9, 11.6, 18.8, 8.7 | 3.00 |
| Targeted cut (sell where marginal VaR per $ is highest) | 44.0 | 20.0, 0, 0, 0, 24.0 | 2.99 |

The targeted cut sells 48% less notional. It does not touch credit, even though credit is the position that grew.

## Result 5: does the new number describe the new regime?
One million simulated days from today's regime, with today's positions.
| VaR used | Loss exceeds it on | Target |
|---|---|---|
| Yesterday's volatility and correlation (2.53) | 8.11% of days | 1% |
| Today's volatility and correlation (4.22) | 0.99% of days | 1% |

A stale covariance matrix would have hidden most of the risk.

## Run it
```bash
pip install -r requirements.txt
python var_limit_breach_sim.py
```

## Limits
- Illustrative numbers: the limit, the shock and the positions are made up.
- Delta-normal VaR assumes normal returns and linear positions. Real books hold options and have fat tails.
- Result 5 simulates days from the same normal model, so it checks the arithmetic of the update, not whether the model is adequate.
- "Cheapest" means least notional sold. It ignores expected return, liquidity, bid-ask costs and the fact that selling 24 of 30 in commodity may not be practical.
- The order-averaged attribution is one reasonable convention, not the only one.

## Possible extensions
Add expected return and trading costs to the fix, use historical simulation VaR, add a hedge instead of a sale, test a temporary limit excess policy.

*For learning purposes, not financial advice.*
