"""Unified public namespace for the backtesting library.

Choose an execution model explicitly:

    from backtestengine.vectorized import Backtest
    from backtestengine.event_driven import Backtest

The top level intentionally does not export ``Backtest`` because that name
would be ambiguous without selecting a backend.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("backtestengine")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ["__version__"]
