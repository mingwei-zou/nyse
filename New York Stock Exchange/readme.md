# Data and original project files

[Read the current study](../README.md) · [Open the report file](../report.html) · [Inspect the SQL](../features.sql)

`prices.csv` is the original input. The current analysis reads the same data and calculates historical windows and next-session outcomes separately for every ticker. Running `stock_price_prediction.py` from this folder calls the current study. Install the dependencies in [requirements.txt](../requirements.txt) first.

## Historical outputs

The three PNG files and `report.docx` belong to the [earlier version](https://github.com/mingwei-zou/nyse/tree/7c89b8db298cf338847187faf490324208145666). The old code used the next row in a table sorted only by date. This could compare two different stocks. The old scores and plots do not measure same-stock forecasting performance.

Run `python ../analysis.py` to regenerate the current report, event matches, daily comparisons and model results in the repository's `results` folder.
