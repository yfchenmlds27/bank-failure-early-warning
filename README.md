# Bank failure early warning

Can a U.S. bank's public quarterly report show that it will fail within the next year? And would a model that learned from the 2008 crisis have warned about the failures of 2023?

**Short answer:** often yes for ordinary failures, and no for 2023.

- On failures from 2015 onward, the model flagged **27 of 38** failed banks at least 180 days early. A simple lowest-capital rule flagged 16.
- It missed all five failures of 2023, including Silicon Valley Bank. It had learned from a credit crisis, so it did not weigh SVB's hidden bond losses and uninsured deposits.
- The cost is false alarms: about 23 flags for each true one.

Built with Python, pandas and scikit-learn on 25 years of FDIC reports from more than 11,000 banks.

## Data

FDIC BankFind API: quarterly financials for every insured bank from 2001, and the official failure list. No account needed. Dollar fields are in thousands.

## Design

- **One row** is one bank in one quarter.
- **Prediction date** is 45 days after quarter end, because a report is not public on the last day of the quarter.
- **Outcome** is failure within the following 365 days. Rows whose window has not closed are never used to train or test.
- **Splits are by time:** predictions through 2009 train the model, 2011 to 2013 are for choosing it, and 2015 onward is the test, opened only after every choice was fixed. The final model is refit on data through 2013.
- **Models:** a one-ratio rule (lowest equity), logistic regression and gradient boosting. The rule is there to show whether a model earns its complexity.
- **Main measure:** of the banks that failed, how many were on a 50-bank quarterly watchlist beforehand? Accuracy is not reported, because almost no bank fails in a given year.

## Validation results (predictions from 2011 to 2013)

| | Lowest-equity rule | Logistic regression | Boosting |
|---|---|---|---|
| Failed banks caught | **148 of 166** | 128 | 132 |
| Caught at least 180 days early | 42 of 120 | **53** | 48 |
| Caught while leverage ratio was still 5% or more | 11 of 26 | 17 | **19** |
| Banks flagged per true case | 2.3 | **2.2** | 2.4 |

- **Close to failure, one ratio is enough.** The rule beats both models overall (paired sign test, p < 0.005).
- **Earlier on, the models look better, but the evidence is thin.** Their lead on early catches and on banks that still looked well capitalized could be chance (p between 0.06 and 0.48).
- **A binning trap.** In the first version, 440 of 498 failing bank-quarters fell into one bin of the equity ratio, so the models could not rank the banks that mattered most. Clipping outliers and sampling healthy banks fixed it.

## Choices fixed before opening the test set (December 30, 2026)

Final model: logistic regression. Warning window: one year. Watchlist: 50 banks per quarter. Time splits: unchanged. Nothing was changed after seeing the test results.

## Test results (predictions from 2015 onward)

| | Lowest-equity rule | Logistic regression (final) | Boosting |
|---|---|---|---|
| Failed banks caught | 26 of 41 | **32** | 32 |
| Caught at least 180 days early | 16 of 38 | **27** | 28 |
| Caught while leverage ratio was still 5% or more | 4 of 24 | **14** | 14 |
| Banks flagged per true case | 31.4 | **23.4** | 21.8 |

- **The early-warning advantage held up.** Logistic regression caught every bank the rule caught, plus 6 more overall and 11 more among early catches (paired sign test, p = 0.03 and p = 0.001).
- **It missed all five failures of 2023.** On its last report, Silicon Valley Bank ranked 456th of 4,773 banks by predicted risk. A model trained on a credit crisis looks at capital and bad loans, and SVB's looked fine.
- **The warning was in the data.** In that same report, SVB ranked 14th for hidden bond losses relative to equity (98%) and 19th for uninsured deposits (86%). Nine banks were above 50% on both. This check was made after the fact, so it explains the miss and does not count as a prediction.
- **False alarms are common.** Failures were rare in this period, so about 23 bank-quarters were flagged for each true one.

## Known limits

- The API may serve amended reports, which can look cleaner than what was first filed.
- A troubled bank that is sold before failing counts as a survivor.
- Few banks failed after 2015, so test results carry wide uncertainty.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/fetch.py          # about 100 quarterly files
python src/panel.py          # build the table and print a data summary
python src/train.py          # compare models on validation
python src/train.py --final  # test set: run once, after all choices are made
pytest
```
