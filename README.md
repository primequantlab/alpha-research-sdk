# Prime Quant Lab â€” Alpha Research SDK

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Focus](https://img.shields.io/badge/Focus-Global%20Quantitative%20Research-0A0F20)

> **Global Quantitative Research | AI Â· Algorithmic Â· Systematic**

Official open-source strategy interface and backtesting harness for **Prime Quant Lab** researchers and collaborators.

---

## Overview

`alpha-research-sdk` provides a standardized interface (`BaseAlphaStrategy`) and deterministic evaluation engine (`StrategyBacktestEngine`) so quantitative researchers can prototype, benchmark, and validate systematic alpha signals before production review.

### Key Features
- **Unified Strategy Contract** â€” Implement `generate_signal(df) -> SignalResult` with explicit action, confidence, stop-loss, and target price.
- **Realistic Friction Modeling** â€” Built-in configurable slippage and transaction fee simulation on next-bar open execution.
- **Institutional Risk Metrics** â€” Automated calculation of Sharpe Ratio, Maximum Drawdown, Win Rate, and Total Return.
- **Asset-Class Agnostic** â€” Works on any OHLCV time series across global equities, futures, FX, or digital assets.

---

## Quick Start

```bash
git clone https://github.com/primequantlab/alpha-research-sdk.git
cd alpha-research-sdk
pip install -r requirements.txt
python sdk/base_alpha_strategy.py
```

---

## Writing a Custom Strategy

```python
import pandas as pd
from sdk.base_alpha_strategy import BaseAlphaStrategy, SignalResult


class MyAlphaStrategy(BaseAlphaStrategy):
    def __init__(self):
        super().__init__(name="MyAlpha", params={})

    def generate_signal(self, df: pd.DataFrame) -> SignalResult:
        # Return action: 0=HOLD, 1=BUY, 2=EXIT, 3=SHORT
        return SignalResult(action=0, confidence=0.0, stop_loss=0.0, target_price=0.0)
```

---

## Contributing

We welcome systematic researchers, ML engineers, and mathematicians globally:
- Fork the repository and implement your strategy inheriting from `BaseAlphaStrategy`
- Benchmark it using `StrategyBacktestEngine` on out-of-sample data
- Connect with us on [LinkedIn](https://www.linkedin.com/company/prime-quant-lab/)

---

## License

MIT License â€” see [LICENSE](LICENSE) for details.
