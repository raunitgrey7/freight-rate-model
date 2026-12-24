"""Time ordered backtests, ablations and baselines. Writes reports/backtest.csv.

Three expanding windows: train on everything before the window, predict the
next two months. May to June is the closest twin of November to December: a
normal month followed by the last month of a quarter.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from freight.data import city_table, daily_market, load, prepare
from freight.model import FreightRateModel

WINDOWS = [("2025-05-01", "2025-06-30"), ("2025-07-01", "2025-08-31"), ("2025-09-01", "2025-10-31")]
TREE_COLUMNS = ["distance", "weight", "equipment_code", "pickup_lat", "pickup_lon",
                "delivery_lat", "delivery_lon", "market_index", "month", "weekday"]


def trees(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Gradient boosted trees on log rate per mile, same clean labels as the model."""
    model = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    model.fit(train[columns], np.log(train["posted_rate"] / train["distance"]))
    return np.exp(model.predict(test[columns])) * test["distance"].to_numpy()


def score(predicted, actual: pd.Series) -> dict:
    error = np.asarray(predicted) - actual.to_numpy()
    share = error / actual.to_numpy()
    return {"MAE": np.abs(error).mean(), "MAPE_%": np.abs(share).mean() * 100,
            "bias_%": share.mean() * 100, "RMSE": np.sqrt((error**2).mean())}


def main() -> None:
    train, future = load("train_test.csv"), load("validation.csv")
    daily, cities = daily_market(train, future), city_table(train, future)
    loads = prepare(train, daily)
    loads["equipment_code"] = loads["equipment"].map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2})
    loads["month"], loads["weekday"] = loads["date"].dt.month, loads["date"].dt.dayofweek
    # Used only to decide which test rows have a usable label to score against.
    clean = ~FreightRateModel().fit(loads, cities).bad_labels_
    rows = []

    def add(window, name, predicted, test):
        rows.append({"window": window, "model": name, "loads": len(test), **score(predicted, test["posted_rate"])})

    for start, end in WINDOWS:
        window = f"{pd.Timestamp(start):%b} to {pd.Timestamp(end):%b}"
        past = loads[loads["date"] < start]
        test = loads[loads["date"].between(start, end) & clean]
        good_past = past[~FreightRateModel().fit(past, cities).bad_labels_]
        add(window, "Trees with quote_signal", trees(good_past, test, TREE_COLUMNS + ["quote_signal"]), test)
        add(window, "Trees without quote_signal", trees(good_past, test, TREE_COLUMNS), test)
        for name, options in [("Model without quarter end", {"quarter_end": False}),
                              ("Model without market level", {"elevated": False}),
                              ("Model without lanes", {"lanes": False}),
                              ("Final model", {})]:
            add(window, name, FreightRateModel(**options).fit(past, cities).predict(test), test)
        # New city test: forget eight cities, then price only loads that touch them.
        hidden = np.random.default_rng(7).choice(sorted(set(past["pickup"])), 8, replace=False)
        touches = lambda f: f["pickup"].isin(hidden) | f["delivery"].isin(hidden)
        model = FreightRateModel().fit(past[~touches(past)], cities)
        add(window, "Final model, 8 hidden cities", model.predict(test[touches(test)]), test[touches(test)])

    # The trap: the same trees on a random split look like the best model of all.
    pick = np.random.default_rng(0).random(len(loads)) < 0.8
    inside, outside = loads[pick & clean], loads[~pick & clean]
    add("Random split", "Trees with quote_signal", trees(inside, outside, TREE_COLUMNS + ["quote_signal"]), outside)
    add("Random split", "Trees without quote_signal", trees(inside, outside, TREE_COLUMNS), outside)
    add("Random split", "Final model", FreightRateModel().fit(loads[pick], cities).predict(outside), outside)

    # What a scorer would see if its labels hold the same share of corrupted rates.
    start, end = WINDOWS[-1]
    test = loads[loads["date"].between(start, end)]
    add("Sep to Oct, all labels", "Final model",
        FreightRateModel().fit(loads[loads["date"] < start], cities).predict(test), test)

    table = pd.DataFrame(rows).round(2)
    Path("reports").mkdir(exist_ok=True)
    table.to_csv("reports/backtest.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
