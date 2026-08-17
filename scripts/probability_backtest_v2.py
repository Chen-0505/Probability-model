#!/usr/bin/env python3
"""V2 entrypoint for the probability backtest.

The implementation lives in probability_backtest_v1.py for backward
compatibility with the original V1 command path.
"""

from __future__ import annotations

import runpy
from pathlib import Path


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("probability_backtest_v1.py")), run_name="__main__")
