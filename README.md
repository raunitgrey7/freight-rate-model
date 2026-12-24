# Freight rate model

Predicts the posted rate of a truckload from its lane, distance, equipment, weight, date and market index. Built for the Spotter machine learning assessment.

On months it had not seen, the model misses by 1.2% of the rate on average. The full story, with charts, is in [`reports/Freight_Rate_Model_Report.pdf`](reports/Freight_Rate_Model_Report.pdf).

| Test window | MAE | Mean error | Gradient boosted trees |
|---|---|---|---|
| May to June | $30.15 | 1.23% | 2.45% |
| July to August | $28.97 | 1.24% | 2.64% |
| September to October | $27.86 | 1.19% | 2.19% |

The last column is the better of two tree models in each window.

## Run it

Python 3.12. The labeled loads belong to Spotter and are not in this repository, so first copy these files into `data/`:

- `train_test.csv`
- `validation.csv`
- `validation_predictions_template.csv`

`data/december_chart_inputs.csv` is included with `predicted_rate` filled in.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python predict.py     # writes validation_predictions.csv and fills the December file
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

python backtest.py    # time ordered tests and baselines, writes reports/backtest.csv
python figures.py     # draws the report figures, run it after backtest.py
python -m pytest -q   # six quick tests on made up data
```

Each command takes a few seconds, `backtest.py` well under a minute.

## Where things are

| File | What it does |
|---|---|
| `freight/data.py` | Repairs the inputs, finds jumps in the market index, builds the calendar features |
| `freight/model.py` | The model: ridge regression on log rate per mile, a map for unseen cities, lane corrections |
| `backtest.py` | Three expanding time windows, parts left out one at a time, tree baselines |
| `predict.py` | Fits on all labeled loads and writes both prediction files |
| `score.py` | Spotter's checker, unchanged in behaviour |

## Three things to know

1. `quote_signal` is not used. It follows the price in five labeled months, runs exactly backwards in four, and is noise in August and in the whole validation period.
2. 677 labeled rates (1.4%) are corrupted, several times too high or too low. They are left out of training.
3. Rates climb through the last month of every quarter and then drop back, so the December line rises.
