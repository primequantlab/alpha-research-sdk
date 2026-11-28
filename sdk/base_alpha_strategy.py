"""
Prime Quant Lab - Strategy Interface & Backtesting SDK
======================================================
Designed for quantitative researchers and collaborators.
Provides the standard base class and deterministic evaluation harness.
Researchers implement `generate_signal()` and evaluate Sharpe & Drawdown.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class SignalResult:
    action: int          # 0: HOLD, 1: BUY (Long), 2: EXIT, 3: SHORT (Sell)
    confidence: float    # 0.0 to 1.0
    stop_loss: float     # Absolute price or 0.0 if not specified
    target_price: float  # Absolute price or 0.0 if not specified
    metadata: Optional[Dict[str, Any]] = None


class BaseAlphaStrategy:
    """
    Standard Strategy Interface for Prime Quant Lab.
    All candidate quantitative models must inherit from this class.
    """

    def __init__(self, name: str, params: Optional[Dict[str, Any]] = None):
        self.name = name
        self.params = params or {}
        self.position = 0  # Current simulated position: 0 (flat), 1 (long), -1 (short)

    def on_init(self):
        """Called once before backtesting/live loop to set up lookback buffers or models."""
        pass

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes standard technical/quantitative features.
        Expected minimum columns in df: ['Open', 'High', 'Low', 'Close', 'Volume']
        """
        df = df.copy()

        # Exponential Moving Averages
        df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
        df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
        df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

        # Average True Range (ATR)
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift()).abs()
        low_close = (df["Low"] - df["Close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR_14"] = true_range.rolling(window=14).mean()

        # Relative Strength Index (RSI)
        delta = df["Close"].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9)
        df["RSI_14"] = 100 - (100 / (1 + rs))

        return df

    def generate_signal(self, historical_df: pd.DataFrame) -> SignalResult:
        """
        Receives rolling window of candles up to the latest closed candle.
        Must return a SignalResult object.
        """
        raise NotImplementedError("Every strategy must implement generate_signal()")


class ExampleTrendVolatilityAlpha(BaseAlphaStrategy):
    """
    Reference Implementation: Dual EMA Trend Confirmation + ATR Dynamic Volatility Channel.
    Demonstrates proper state management, risk boundaries, and signal generation.
    """

    def __init__(self, ema_fast: int = 9, ema_slow: int = 21, rsi_period: int = 14):
        super().__init__(
            name="TrendVolatilityAlpha",
            params={"fast": ema_fast, "slow": ema_slow, "rsi": rsi_period},
        )

    def generate_signal(self, df: pd.DataFrame) -> SignalResult:
        if len(df) < 50:
            return SignalResult(action=0, confidence=0.0, stop_loss=0.0, target_price=0.0)

        df = self.compute_indicators(df)
        curr = df.iloc[-1]
        prev = df.iloc[-2]

        price = curr["Close"]
        atr = curr["ATR_14"] if not np.isnan(curr["ATR_14"]) else (price * 0.01)

        bullish_cross = (prev["EMA_9"] <= prev["EMA_21"]) and (curr["EMA_9"] > curr["EMA_21"])
        bullish_momentum = curr["RSI_14"] > 50 and curr["Close"] > curr["EMA_50"]

        bearish_cross = (prev["EMA_9"] >= prev["EMA_21"]) and (curr["EMA_9"] < curr["EMA_21"])
        bearish_momentum = curr["RSI_14"] < 50 and curr["Close"] < curr["EMA_50"]

        if self.position == 0:
            if bullish_cross and bullish_momentum:
                self.position = 1
                sl = price - (1.5 * atr)
                tp = price + (2.5 * atr)
                return SignalResult(
                    action=1,
                    confidence=0.85,
                    stop_loss=sl,
                    target_price=tp,
                    metadata={"setup": "EMA_BULL_CROSS"},
                )

            elif bearish_cross and bearish_momentum:
                self.position = -1
                sl = price + (1.5 * atr)
                tp = price - (2.5 * atr)
                return SignalResult(
                    action=3,
                    confidence=0.80,
                    stop_loss=sl,
                    target_price=tp,
                    metadata={"setup": "EMA_BEAR_CROSS"},
                )

        elif self.position == 1:
            if curr["Close"] < curr["EMA_21"] or curr["RSI_14"] > 75:
                self.position = 0
                return SignalResult(
                    action=2,
                    confidence=0.90,
                    stop_loss=0.0,
                    target_price=0.0,
                    metadata={"reason": "TRAILING_EXIT"},
                )

        elif self.position == -1:
            if curr["Close"] > curr["EMA_21"] or curr["RSI_14"] < 25:
                self.position = 0
                return SignalResult(
                    action=2,
                    confidence=0.90,
                    stop_loss=0.0,
                    target_price=0.0,
                    metadata={"reason": "TRAILING_EXIT"},
                )

        return SignalResult(action=0, confidence=0.0, stop_loss=0.0, target_price=0.0)


class StrategyBacktestEngine:
    """
    Evaluates strategy performance, slippage, Sharpe, Drawdown, and Win Rate.
    Researchers run this to benchmark their algorithms before submitting to Prime Quant Lab.
    """

    def __init__(
        self,
        initial_capital: float = 100000.0,
        slippage_pct: float = 0.0005,
        fee_pct: float = 0.0003,
        currency: str = "$",
    ):
        self.initial_capital = initial_capital
        self.slippage_pct = slippage_pct
        self.fee_pct = fee_pct
        self.currency = currency

    def run(self, strategy: BaseAlphaStrategy, df: pd.DataFrame) -> Dict[str, Any]:
        capital = self.initial_capital
        position = 0
        entry_price = 0.0
        shares = 0
        trades = []
        equity_curve = [capital]

        for i in range(50, len(df)):
            sub_df = df.iloc[:i]
            signal = strategy.generate_signal(sub_df)
            curr_candle = df.iloc[i]
            open_p = curr_candle["Open"]
            close_p = curr_candle["Close"]

            if signal.action == 1 and position == 0:  # BUY
                position = 1
                entry_price = open_p * (1.0 + self.slippage_pct)
                shares = int((capital * 0.95) / entry_price)
                capital -= shares * entry_price * (1.0 + self.fee_pct)

            elif signal.action == 3 and position == 0:  # SHORT
                position = -1
                entry_price = open_p * (1.0 - self.slippage_pct)
                shares = int((capital * 0.95) / entry_price)
                capital -= shares * entry_price * (1.0 + self.fee_pct)

            elif signal.action == 2 and position != 0:  # EXIT
                exit_price = open_p * (1.0 - self.slippage_pct if position == 1 else 1.0 + self.slippage_pct)
                if position == 1:
                    pnl = (exit_price - entry_price) * shares
                else:
                    pnl = (entry_price - exit_price) * shares

                capital += (shares * exit_price) - (shares * exit_price * self.fee_pct)
                trades.append(pnl)
                position = 0

            equity = capital + (shares * close_p if position == 1 else -shares * close_p if position == -1 else 0)
            equity_curve.append(equity)

        equity_series = pd.Series(equity_curve)
        returns = equity_series.pct_change().dropna()
        sharpe = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(252 * 75) if len(returns) > 0 else 0.0

        cum_max = equity_series.cummax()
        drawdown = (equity_series - cum_max) / cum_max
        max_dd = drawdown.min() * 100.0

        wins = [t for t in trades if t > 0]
        win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
        total_pnl = equity_series.iloc[-1] - self.initial_capital
        roi_pct = (total_pnl / self.initial_capital) * 100.0

        return {
            "Strategy Name": strategy.name,
            "Initial Capital": f"{self.currency}{self.initial_capital:,.2f}",
            "Final Capital": f"{self.currency}{equity_series.iloc[-1]:,.2f}",
            "Total PnL": f"{self.currency}{total_pnl:,.2f} ({roi_pct:.2f}%)",
            "Sharpe Ratio": round(float(sharpe), 2),
            "Max Drawdown": f"{max_dd:.2f}%",
            "Total Trades": len(trades),
            "Win Rate": f"{win_rate:.2f}%",
        }


if __name__ == "__main__":
    print("Testing Prime Quant Lab Strategy Harness...")
    dates = pd.date_range("2026-01-01", periods=1000, freq="5min")
    np.random.seed(42)
    price = 1000.0 + np.cumsum(np.random.randn(1000) * 2.0)
    test_df = pd.DataFrame(
        {
            "Open": price,
            "High": price + np.random.uniform(0.5, 3.0, 1000),
            "Low": price - np.random.uniform(0.5, 3.0, 1000),
            "Close": price + np.random.randn(1000),
            "Volume": np.random.randint(10000, 50000, 1000),
        },
        index=dates,
    )

    strat = ExampleTrendVolatilityAlpha()
    backtester = StrategyBacktestEngine()
    results = backtester.run(strat, test_df)

    print("\n=== Backtest Evaluation Summary ===")
    for k, v in results.items():
        print(f"{k:20}: {v}")
