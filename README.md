# Deep Reinforcement Learning for Stock Trading

Can a trading agent that learns by trial and error beat simply holding the stock? This project implements four deep reinforcement learning methods (DDQN, PPO, TD3 and SAC) from scratch in PyTorch and tests them on four very different market periods.

**Short answer: not reliably.** Some agents beat the baseline in some periods, but no agent did so in every period, and results changed a lot between runs.

![Ending value of each agent compared with its baseline, for every recorded run](figures/summary.png)

## Results

Total return over each two-year test period, from the final run. Bold beats the baseline.

**Trading one stock (NVDA)**

| Test period | DDQN | PPO | TD3 | Hold NVDA |
|---|---:|---:|---:|---:|
| 2018–19, normal | **50%** | **31%** | **19.2%** | 18.8% |
| 2020–21, COVID crash and recovery | 156% | 284% | 164% | 392% |
| 2022–23, rate hikes and bear market | -11% | 55% | -25% | 65% |
| 2024–25, AI bull market | **344%** | 233% | 258% | 290% |

**Splitting money across three stocks (NVDA, JPM, JNJ)**

| Test period | PPO | TD3 | SAC | Equal weight |
|---|---:|---:|---:|---:|
| 2018–19 | **27%** | -8% | -12% | 22% |
| 2020–21 | 125% | 94% | 85% | 145% |
| 2022–23 | **28%** | 6% | -25% | 24% |
| 2024–25 | **141.4%** | 135% | **169%** | 141.2% |

What we took from this:

- **PPO was the steadiest.** On the portfolio task it stayed fairly close to equal weight in every period. It also had the best validation Sharpe ratio in all eight comparisons.
- **The best validation score did not pick the best test result.** PPO won validation in 2024–25, but DDQN did best on the one-stock test and SAC on the portfolio test.
- **Holding NVDA is hard to beat.** It rose strongly in most of these periods, so any time spent in cash was costly.

<details>
<summary>Daily portfolio value in each test period</summary>

![One-stock test curves](figures/test_single_stock.png)
![Portfolio test curves](figures/test_portfolio.png)

</details>

## How it works

1. **Data.** Daily prices from 2010 to 2025, turned into trend and momentum indicators (moving average ratio, MACD, ADX, RSI, CCI).
2. **Environments.** Two custom Gymnasium environments. One chooses how much NVDA to hold, the other how to split money across three stocks. Every trade pays a 0.1% fee.
3. **Reward.** The return after fees, with a penalty for trading too much and small adjustments for holding in uptrends and staying in cash in downtrends.
4. **Crash guard.** When the market is unusually turbulent and falling, the agent is moved to cash until things calm down.
5. **Training.** About 300,000 steps per agent and period. The version with the best validation Sharpe ratio is kept.
6. **Walk-forward testing.** For each period, the agent trains on earlier years, is selected on the next year, and is tested on the two years after that.

| Method | Type | Used for |
|---|---|---|
| DDQN | Value based, five fixed position sizes | One stock |
| PPO | Policy gradient with a Beta policy and GAE | One stock, portfolio |
| TD3 | Actor-critic with twin critics | One stock, portfolio |
| SAC | Actor-critic with automatic entropy tuning | Portfolio |

## Limits

- **Longer training did not clearly help.** A quick check with about 2% of the training steps gave similar returns, and some were higher ([results](results/quick_check.csv)). So the numbers above should not be read as skill the agents learned.
- **One random seed.** There are no confidence intervals, so small differences mean nothing.
- **The test periods were seen more than once.** The reward and environment were adjusted between the six recorded runs, and all of them were scored on the same test periods. The final numbers are probably optimistic.
- **The stocks were chosen with hindsight.** NVDA is one of the best performers of this era.
- **Costs are simplified.** Slippage and market impact are not modeled.

This is a study of learning methods, not trading advice.

## Run it

The prices are included, so nothing needs to be downloaded. Use Python 3.9 to 3.12.

```bash
pip install -r requirements.txt jupyter
jupyter notebook deep_rl_trading.ipynb
```

Set `TEST_MODE = True` in the hyperparameters section for a quick check, which took about 30 minutes on a laptop. A full run trains the same 24 agents for about 60 times as many steps.

| Path | Contents |
|---|---|
| `deep_rl_trading.ipynb` | Data, environments, agents, training and evaluation |
| `results/runs.csv` | Returns and Sharpe ratios of all six recorded runs (one covers a single period) |
| `results/quick_check.csv` | The same table for the quick check |
| `results/20260430_001722/` | Dates, training budgets and thresholds for the final run |
| `figures/` | Charts, and the script for the summary chart |

## Team

Built by [Lusi Zhang](https://github.com/Avasarala-lusi) and [Zeye430](https://github.com/Zeye430) as a course project, with equal contributions. Zeye430 built the single-stock environment, the data and feature code, and the first PPO and TD3 versions. Lusi built the first DQN baseline, SAC, the multi-stock environments, and the plots and final notebook.
