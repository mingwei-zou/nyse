# What follows a surge in trading volume?

Across **14,828 matched events**, high-volume stocks moved **1.37%** from open to close in absolute terms the next session. Similar stocks with typical volume moved **0.99%**. The two groups closed up about equally often, at **51.46%** and **51.48%**.

[Download the interactive report](https://raw.githubusercontent.com/mingwei-zou/nyse/main/report.html) · [SQL windows](features.sql) · [Matching and intervals](analysis.py) · [Walk-forward test](validation.py) · [Tests](test_analysis.py)

![Year-by-year estimates of differences in absolute intraday moves and the share closing up, with bootstrap intervals](findings.svg)

**Explore the result.** Save [report.html](report.html) and open it in a browser. Select a year or a volume cutoff. The report contains all results and runs offline. Try 2015 and 2016. The gap in the frequency of up days changes sign, while the gap in move size stays positive.

## What the evidence supports

For these historical stocks, unusually heavy volume identified days worth examining for larger moves. It offered little help choosing a direction. The study is descriptive. News, earnings announcements and other factors could affect both volume and subsequent returns.

| Next-session measure | High volume | Matched peers | Gap in percentage points | 95% interval |
|---|---:|---:|---:|---:|
| Mean absolute open-to-close return | 1.37% | 0.99% | +0.38 | +0.33 to +0.43 |
| Share closing above the open | 51.46% | 51.48% | −0.02 | −1.27 to +1.26 |

The **38.1%** relative difference in absolute moves is the ratio of two unrounded averages, minus one. It measures move size. It says nothing about trading profits.

## How the comparison works

1. **Audit the data.** Normalize dates, reject duplicate ticker-days and flag invalid prices or volume. The [source file](New%20York%20Stock%20Exchange/prices.csv) contains 851,264 rows for 501 tickers on 1,762 observed sessions from 2010 through 2016. It has 21 zero-volume rows. Only 467 tickers cover every session.
2. **Form signals at the close.** SQLite windows partition observations by ticker. Divide today's volume by the prior 20 sessions' mean, excluding today. Require a continuous history, the signal day and an observed next session for the same ticker. This leaves 840,530 observations.
3. **Find comparable peers.** For each signal date, rank stocks into five groups by their prior 20-session mean absolute intraday return. Match each event at or above 2× volume to the mean of stocks at 0.8–1.2× in its group and date. A peer can serve multiple events. Of 14,964 candidates with outcomes in 2014–2016, 136 lacked a match.
4. **Measure two outcomes.** Compute the following session's open-to-close return, then measure its absolute size and whether it is positive. Flat days count as non-up. Overnight price changes are outside the study.
5. **Weight dates equally.** Average matched comparisons within each of 743 dates, then average over dates. Resample blocks of 10 consecutive matched dates with wraparound 2,000 times using seed 47. The intervals are pointwise and do not adjust for trying multiple cutoffs.

### Is the gap driven by extreme returns?

| Check | Gap in mean absolute return |
|---|---:|
| Main comparison, at least 2× volume | +0.378 pp |
| Cap every absolute return at 5% | +0.334 pp |
| Require five or more matched events per day | +0.375 pp |
| Give each event equal weight | +0.353 pp |
| Change threshold to 1.5× / 3× | +0.278 / +0.487 pp |

The gap was positive on 606 of 743 matched dates. These checks share observations and should be read together. The sample may reflect survivorship bias. Corporate actions can distort the raw price and volume history. The repository name does not establish that every ticker traded on the NYSE.

## Can volume improve a directional model?

A separate test uses **all 374,287 eligible outcomes in 2014–2016**, including ordinary-volume days. Fit a model on prior years, score the next year, then expand the training window. Standardization is fit inside each training fold. The first training set covers outcomes in 2010–2013.

| Model | Accuracy | ROC AUC | Brier score |
|---|---:|---:|---:|
| Training majority and prior up rate | 51.26% | 0.4965 | 0.24986 |
| Price features | 51.13% | 0.4976 | 0.24991 |
| Price features plus volume | 51.11% | 0.5000 | 0.24990 |

The two logistic regressions use the signal day's intraday return, trading range relative to open and prior variability. The second adds log-transformed relative volume and a 2× indicator. Pooled accuracy fell 0.02 percentage points when volume was added. AUC stayed near chance. The baseline probability changes each year, so its pooled AUC can differ from 0.5.

## Reproduce the analysis

Use Python 3.12 and SQLite 3.28 or newer. The historical CSV is included.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python analysis.py
```

On Windows, run `.venv\Scripts\activate.bat` from Command Prompt for the activation step. Open `results/report.html` after the run. The same folder contains `events.csv` for the main matches, `daily.csv` for date-level estimates and `summary.json` for the full audit, sensitivity checks and model scores.

### Why the earlier results changed

The [initial analysis](https://github.com/mingwei-zou/nyse/tree/7c89b8db298cf338847187faf490324208145666) sorted the full panel by date before shifting prices. Adjacent rows could refer to different companies. This revision keeps the original data, computes windows by ticker and explicitly defines the next-session outcome. The old figures and Word report are historical artifacts. Their performance metrics are not valid estimates of next-day prediction accuracy.
