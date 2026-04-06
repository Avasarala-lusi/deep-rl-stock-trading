# Single-stock trading environment for RL agents.
# Supports discrete mode (DQN, 5 fixed position levels) and
# continuous mode (PPO/A2C, target weight in [0, 1]).

import gymnasium
import numpy as np
import pandas as pd
from collections import deque


DISCRETE_ACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]


class SingleStockTradingEnv(gymnasium.Env):
    def __init__(self, df, mode="continuous", fee_rate=0.001): # 0.1% fee
        self.df = df
        self.mode = mode
        self.fee_rate = fee_rate
        self.feature_cols = [
            "price_sma_ratio",
            "bb_position",
            "macd",
            "rsi",
            "volatility",
            "volume_ratio",
        ]
        self.returns = df["Close"].pct_change().fillna(0).values
        self._log_return_history = deque(maxlen=20)

        if mode == "discrete":
            self.action_space = gymnasium.spaces.Discrete(5)
        else:
            self.action_space = gymnasium.spaces.Box(
                0.0, 1.0, shape=(1,), dtype=np.float32
            )

        self.observation_space = gymnasium.spaces.Box(
            -np.inf, np.inf, shape=(7,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.portfolio_value = 1.0
        self.current_weight = 0.0
        self._log_return_history.clear()
        return self._get_obs(), {}

    def step(self, action):
        if self.mode == "discrete":
            w_new = float(DISCRETE_ACTIONS[int(action)])
        else:
            raw = action[0] if hasattr(action, "__len__") else action
            w_new = float(np.clip(raw, 0.0, 1.0))

        if self.current_step >= len(self.df) - 1:
            raise RuntimeError("step() called after episode is done. Call reset() first.")

        r_t = float(self.returns[self.current_step])
        turnover = float(abs(w_new - self.current_weight))
        actual_return = w_new * r_t - turnover * self.fee_rate
        log_r = float(np.log(1.0 + actual_return))
        self.portfolio_value = float(
            self.portfolio_value * (1.0 + actual_return)
        )
        self._log_return_history.append(log_r)
        reward = self._compute_reward(log_r, turnover)
        self.current_weight = w_new
        self.current_step += 1
        done = self.current_step >= len(self.df) - 1
        return self._get_obs(), reward, done, False, {
            "portfolio_value": self.portfolio_value
        }

    def _get_obs(self):
        row = self.df.iloc[self.current_step]
        features = [float(row[c]) for c in self.feature_cols]
        obs = np.array([self.current_weight] + features, dtype=np.float32)
        return obs

    def _compute_reward(self, daily_log_return, turnover):
        history = list(self._log_return_history)
        n = len(history)
        smoothed_5d = float(np.mean(history[-min(5, n) :])) if n > 0 else 0.0
        rolling_vol = float(np.std(history) * np.sqrt(252)) if n >= 2 else 0.0
        reward = (
            0.3 * float(daily_log_return)
            + 0.5 * smoothed_5d
            - 0.2 * rolling_vol
            - float(turnover) * self.fee_rate
        )
        return float(reward)

    def render(self):
        pass


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_rows = 50
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.01, size=n_rows))
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=n_rows, freq="D"),
            "Open": close * (1.0 + rng.normal(0.0, 0.002, size=n_rows)),
            "High": close * (1.0 + rng.uniform(0.0, 0.01, size=n_rows)),
            "Low": close * (1.0 - rng.uniform(0.0, 0.01, size=n_rows)),
            "Close": close,
            "Volume": rng.integers(1000, 10000, size=n_rows).astype(np.float64),
            "price_sma_ratio": rng.normal(1.0, 0.05, size=n_rows),
            "bb_position": rng.uniform(0.0, 1.0, size=n_rows),
            "macd": rng.normal(0.0, 1.0, size=n_rows),
            "rsi": rng.uniform(0.0, 1.0, size=n_rows),
            "volatility": rng.uniform(0.01, 0.05, size=n_rows),
            "volume_ratio": rng.normal(1.0, 0.2, size=n_rows),
        }
    )

    env = SingleStockTradingEnv(df, mode="discrete")
    obs, _ = env.reset()
    for _ in range(10):
        obs, reward, done, truncated, info = env.step(env.action_space.sample())
        print(info["portfolio_value"])

    env = SingleStockTradingEnv(df, mode="continuous")
    obs, _ = env.reset()
    for _ in range(10):
        obs, reward, done, truncated, info = env.step(env.action_space.sample())
        print(info["portfolio_value"])

    print("Sanity check passed.")
