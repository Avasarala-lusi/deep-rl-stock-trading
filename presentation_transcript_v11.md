# V11 Presentation Transcript and Timing Plan

Note: the final local notebook is named V10, but the slide deck calls it V11. In this transcript, say "V11" because that matches the slides.

Timing rule: total presentation is 17:00. The end of slide 13 is set at 8:30, so slide 14 starts the second half.

## Timing Plan

| Slide | Topic | Time | Cumulative |
|---:|---|---:|---:|
| 1 | Title | 0:25 | 0:25 |
| 2 | Motivation | 0:45 | 1:10 |
| 3 | Research questions | 0:35 | 1:45 |
| 4 | Data and regimes | 0:50 | 2:35 |
| 5 | Single-stock environment | 0:50 | 3:25 |
| 6 | Multi-stock environment | 0:40 | 4:05 |
| 7 | Algorithms | 0:50 | 4:55 |
| 8 | Design choices | 0:45 | 5:40 |
| 10 | Iteration overview | 0:55 | 6:35 |
| 11 | Early failure | 0:40 | 7:15 |
| 12 | Reflection | 0:35 | 7:50 |
| 13 | Design hypothesis | 0:40 | 8:30 |
| 14 | Validation | 0:45 | 9:15 |
| 15 | Single-stock final test figure | 0:55 | 10:10 |
| 16 | Single-stock table | 1:15 | 11:25 |
| 17 | Multi-stock final test figure | 0:40 | 12:05 |
| 18 | Multi-stock table | 1:10 | 13:15 |
| 19 | Cross-version evidence | 0:45 | 14:00 |
| 20 | Key insights | 1:10 | 15:10 |
| 21 | Limitations and future work | 0:45 | 15:55 |
| 22 | Contribution | 0:35 | 16:30 |
| 23 | Closing | 0:30 | 17:00 |

## Slide-by-Slide Transcript

### Slide 1

Hi everyone. Our project is Deep Reinforcement Learning for Stock Trading and Portfolio Allocation. We compare four RL agents across four market regimes. The main question is simple: can an agent learn useful trading behavior, or does it only look good in one period?

### Slide 2

Finance looks like a natural fit for reinforcement learning. We have state, action, and reward. The state is market information and current position. The action is position size or allocation. The reward is portfolio return after transaction cost.

But finance is also a difficult place for RL. Markets are noisy, non-stationary, and we cannot safely explore like in a game. Historical training is closer to offline RL.

The biggest challenge is distribution shift. The market in training can be very different from the future market. For example, a policy trained before COVID may suddenly face a crash and fast recovery pattern it has never seen.

### Slide 3

So we ask three questions. First, can RL agents learn position management instead of staying passive? Second, do algorithms behave differently across normal, COVID, bear, and AI bull markets? Third, can RL beat simple but strong baselines, like SPY, equal-weight, and NVDA buy-and-hold?

So this project is not a magic trading machine. It is a behavior study.

### Slide 4

To test those questions, we use Yahoo Finance daily data from 2010 to 2025. This is the full dataset range. For single-stock trading, we focus on NVDA. For multi-stock allocation, we use NVDA, JPM, and JNJ, from technology, finance, and health care.

We use walk-forward testing. Each regime has its own training, validation, and test period. The normal market is only the first test window, from 2018 to 2019. COVID is tested from 2020 to 2021, bear market from 2022 to 2023, and AI bull market from 2024 to 2025. Training always uses earlier data, so we avoid future leakage.

### Slide 5

Now we build two environments. The first one is single-stock trading with NVDA and cash. The agent decides how much NVDA to hold, and it pays cost when it changes position.

The state has 10 dimensions: current holding ratio, technical indicators, and regime features. DDQN uses five discrete actions: 0, 25, 50, 75, or 100 percent. PPO and TD3 use a continuous weight between 0 and 1.

The reward is portfolio return after fee, plus trend-aware shaping, minus turnover penalty.

### Slide 6

The second environment changes the task from timing to allocation. The agent allocates weights across NVDA, JPM, and JNJ. The action is a three-dimensional weight vector. We clip negative values and normalize the weights, so the portfolio is long-only.

The state includes per-asset technical features, cross-asset features, and current portfolio weights. The reward is log return after transaction cost. So this environment tests portfolio rotation, not just when to hold one stock.

### Slide 7

For algorithms, we implemented four agents in PyTorch. DDQN is value-based and works with discrete actions, so we use it only for the single-stock environment. PPO is on-policy and usually gives stable behavior.

TD3 is off-policy with twin critics. SAC is also off-policy, but adds entropy for exploration. In short, DDQN gives us a value-based comparison, and PPO, TD3, and SAC give us actor-critic comparisons.

### Slide 8

Before results, here are the design choices that mattered most. First, PPO uses a Beta distribution, because portfolio weights are naturally between 0 and 1. This avoids clipping invalid Gaussian actions.

Second, we select checkpoints by validation Sharpe ratio instead of raw return. Third, we add trend-aware reward shaping, because early agents often sold too early. Fourth, all features are normalized using training statistics only.

### Slide 10

Now I want to show the research process, because the final result did not appear in one try. This project went through 11 design versions. The submitted V11 is our final checkpoint, but it is not a universal best version.

Our iteration was a loop: run the agents, observe the equity curves and position weights, diagnose the failure behavior, then redesign the state, reward, or training setup. The most important lesson from this loop was that bad performance was not always random. Sometimes the agent learned a clear but wrong behavior pattern.

### Slide 11

By observing this plot, we can see the problem directly. The orange line is NVDA buy-and-hold, and it keeps rising strongly. The blue line is DDQN, but it has long plateau periods. That means the portfolio value is almost not moving.

The lower panel explains why. The position weight is mostly low, and the agent only jumps into NVDA for short moments. So DDQN is watching the rally from the side. The agent was too "noble" to make money: it avoided risk, but also avoided the profit.

### Slide 12

So we asked: why did this happen? One reason is technical indicators. RSI above 70 can look like a sell signal. But NVIDIA during the AI boom is a real example where that signal can be misleading. The stock had strong momentum for a long period, so an "overbought" signal did not necessarily mean the rally was over.

Moving averages are also lagging. They confirm a trend after it already started. So a naive agent may learn that high momentum means "exit", when in reality it may mean "hold the winner." This became the bridge to our redesign.

### Slide 13

Our new design hypothesis was simple: capture upside, avoid downside, and refuse churn.

So we redesigned the reward by regime. In an uptrend, we encourage holding. In a downtrend, we encourage cash. In a neutral market, we penalize unnecessary turnover.

This redesign is the bridge from failure analysis to final testing. Next, we will see whether this idea actually improves the agent behavior in the test results.

### Slide 14

Before final testing, we use validation to select checkpoints. V11 validation shows PPO as the best validation choice for single-stock, and PPO-Multi as the best validation choice for multi-stock.

But validation is imperfect. Financial regimes shift. A model that wins validation can fail to win test. So we use validation as a disciplined selection method, but we still analyze final test behavior carefully.

### Slide 15

Here we show the single-stock final test equity curves and position behavior. In the normal window, DDQN and PPO beat both NVDA and SPY. In COVID, all RL agents made money, but they missed part of NVDA's huge rally because they were not fully invested all the time.

In the AI bull window, DDQN performs very strongly and beats NVDA buy-and-hold. This is the most successful single-stock case, because DDQN captured upside while avoiding some drawdown.

### Slide 16

The table makes the single-stock result clearer. In the normal window, DDQN has 50.2 percent return, higher than NVDA and SPY. In COVID, PPO reaches 283.9 percent, but NVDA buy-and-hold is still much higher at 391.6 percent.

In the bear window, PPO is the best RL agent, with 55.2 percent return. DDQN and TD3 both lose money. In the AI bull window, DDQN reaches 343.6 percent, which beats NVDA buy-and-hold at 289.6 percent.

The lesson is that different agents lead in different regimes. DDQN can make strong discrete timing decisions. PPO is smoother and more stable in difficult regimes. NVDA buy-and-hold is still a very hard baseline.

### Slide 17

Now we move to the multi-stock environment. V11 multi-stock results are stable, but not always the strongest. PPO is the most reliable. TD3 and SAC are more aggressive and more variable.

This makes sense because portfolio allocation has a larger action space. Small changes in weights can create high turnover, and high turnover can hurt performance after costs.

### Slide 18

In the multi-stock table, PPO is positive in every window. It gets 27.3 percent in normal, 125.4 percent in COVID, 27.7 percent in bear, and 141.4 percent in AI bull.

SAC has the highest AI bull return among V11 multi-stock agents, with 168.9 percent. But it is negative in the normal and bear windows. TD3 is also more unstable.

Equal-weight is a strong baseline. In COVID it even beats PPO-Multi. So the conclusion is not that RL always beats simple allocation. The conclusion is that PPO-Multi learns the most consistent behavior in V11.

### Slide 19

This slide shows why cross-version comparison matters. In another version, V7 TD3-Multi reached 324.22 percent return in the AI bull test window, beating NVDA buy-and-hold in the same period.

This does not mean V7 is always better than V11. It means different state, reward, and parameter choices can unlock different behavior. In one regime, TD3 may exploit aggressive rotation very well. In another regime, that same aggressiveness may hurt.

### Slide 20

Let me summarize the key insights. First, the agents did learn some control. They sometimes improved risk-adjusted performance and sometimes beat strong baselines.

Second, generalization is hard. Validation winners do not always win on test because market regimes shift. Third, DDQN can be strong because discrete actions force clearer choices like 0, 50, or 100 percent.

Fourth, PPO is smooth and reliable, but it may not always make extreme actions. Fifth, NVDA is a hard baseline because it trends upward so strongly. Overall, there is no single best design. RL trading should be evaluated as learned behavior under changing regimes, not as one final return number.

### Slide 21

There are several limitations. We had limited compute, and training each agent takes a long time. We used a single random seed, so the result does not have statistical confidence intervals. Our state uses technical indicators, which are lagging by nature.

We also do not fully model slippage or market impact. For future work, we would run multiple seeds, use shorter rolling retraining windows, improve transaction cost modeling, add more assets and more regimes, and include news, sentiment, and fundamental data.

### Slide 22

Both team members contributed equally. We worked on the custom environments, PyTorch implementations of DDQN, PPO, TD3, and SAC, reward design, experiments, diagnostics, report writing, and slides.

The most important technical work was not only training the models, but also building diagnostics to understand what the policies were actually doing.

### Slide 23

Thank you for listening. We are happy to take questions.

If there is one final message, it is this: in financial RL, the model return is only the surface. The deeper question is whether the agent learns reasonable behavior when the market regime changes.

## Short ESL Rehearsal Notes

- Speak numbers slowly. For example: "three hundred forty three point six percent."
- Do not read every number in the tables. Say the key comparison only.
- Use "V11" during the presentation, even though the local notebook is V10.
- At 8:30, you should be leaving slide 13 and entering validation/results.
- If time is short, skip one sentence on slides 7, 8, 21, or 22. Do not skip slides 11, 13, 16, 18, 19, or 20.
