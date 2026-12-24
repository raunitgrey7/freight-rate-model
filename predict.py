"""Fit on all labeled loads and write both prediction files."""
from __future__ import annotations

import pandas as pd

from freight.data import DATA, city_table, daily_market, load, prepare
from freight.model import FreightRateModel


def main() -> None:
    train, future = load("train_test.csv"), load("validation.csv")
    daily, cities = daily_market(train, future), city_table(train, future)
    model = FreightRateModel().fit(prepare(train, daily), cities)
    print(f"Trained on {(~model.bad_labels_).sum():,} loads, left out {model.bad_labels_.sum()} corrupted rates.")

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    predicted = pd.Series(model.predict(prepare(future, daily)).to_numpy(), future["load_id"])
    template["predicted_rate"] = template["load_id"].map(predicted).round(2)
    template[["load_id", "predicted_rate"]].to_csv("validation_predictions.csv", index=False)

    # The December file has no market_index. validation.csv gives the index for
    # the same days, so every December day uses the mean of that day.
    path = DATA / "december_chart_inputs.csv"
    december = pd.read_csv(path)
    inputs = prepare(december.assign(date=pd.to_datetime(december["date"])), daily)
    december["predicted_rate"] = model.predict(inputs).round(2).to_numpy()
    december.to_csv(path, index=False)
    print(f"December: {december['predicted_rate'].iloc[0]:.2f} on day 1, {december['predicted_rate'].iloc[-1]:.2f} on day 31.")


if __name__ == "__main__":
    main()
