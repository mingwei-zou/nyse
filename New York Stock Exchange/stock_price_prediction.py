"""Compatibility entry point for the original project path.

The previous script shifted a date-sorted table across tickers. Use the
ticker-specific SQL windows and annual evaluation in the main study instead.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import main

if __name__ == "__main__":
    main()
