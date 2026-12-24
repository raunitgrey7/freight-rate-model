"""Draw the report figures into reports/figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight.data import city_table, daily_market, load, prepare
from freight.model import FreightRateModel

OUT = Path("reports/figures")
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 9.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.edgecolor": AXIS, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "figure.dpi": 200})


def save(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(OUT / name, bbox_inches="tight")
    plt.close(figure)


def months(axis) -> None:
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#f3f3f3", zorder=0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, future = load("train_test.csv"), load("validation.csv")
    daily, cities = daily_market(train, future), city_table(train, future)
    ready, ahead = prepare(train, daily), prepare(future, daily)
    model = FreightRateModel().fit(ready, cities)
    good = ready[~model.bad_labels_].copy()

    # 1. quote_signal against the price it seems to know
    good["per_mile"] = good["posted_rate"] / good["distance"]
    ahead["per_mile"] = model.predict(ahead) / ahead["distance"]
    link = lambda f: f.groupby("date")[["per_mile", "quote_signal"]].apply(lambda d: d["per_mile"].corr(d["quote_signal"]))
    figure, axis = plt.subplots(figsize=(7.2, 2.7))
    months(axis)
    axis.axhline(0, color=AXIS, linewidth=1)
    a, b = link(good), link(ahead)
    axis.scatter(a.index, a, s=11, color=BLUE, linewidths=0)
    axis.scatter(b.index, b, s=11, color=ORANGE, linewidths=0)
    axis.text(pd.Timestamp("2025-01-05"), 0.72, "labeled loads, real rate", color=INK)
    axis.text(pd.Timestamp("2025-11-03"), 0.34, "validation loads,\npredicted rate", color=INK)
    axis.set(ylim=(-1.1, 1.1), ylabel="daily correlation")
    save(figure, "quote_signal.png")

    # 2. what the calendar does to price, everything else held fixed
    def time_part(f):
        still = f.assign(months=0.0, quarter_end=0.0, elevated=0.0, market_index=1.0)
        return model._log_rate_per_mile(f) - model._log_rate_per_mile(still)

    good["left"] = np.log(good["per_mile"]) - model._log_rate_per_mile(good)
    good["time"], ahead["time"] = time_part(good), time_part(ahead)
    seen = (good["left"] + good["time"]).groupby(good["date"]).mean()
    line = pd.concat([good.groupby("date")["time"].mean(), ahead.groupby("date")["time"].mean()])
    base = line.iloc[:7].mean()
    figure, axis = plt.subplots(figsize=(7.2, 2.9))
    months(axis)
    axis.plot(line.index, 100 * (np.exp(line - base) - 1), color=BLUE, linewidth=1.6)
    axis.scatter(seen.index, 100 * (np.exp(seen - base) - 1), s=7, color=INK, linewidths=0, zorder=3)
    axis.scatter([], [], s=12, color=INK, label="average of the day's loads")
    axis.plot([], [], color=BLUE, linewidth=1.6, label="model")
    axis.legend(frameon=False, loc="lower right", ncols=2)
    axis.set(ylabel="price change since early Jan, %")
    save(figure, "calendar.png")

    # 3. backtests
    table = pd.read_csv("reports/backtest.csv")
    names = ["Trees with quote_signal", "Trees without quote_signal", "Final model"]
    windows = ["Random split", "May to Jun", "Jul to Aug", "Sep to Oct"]
    figure, axis = plt.subplots(figsize=(7.2, 2.8))
    for i, (name, color) in enumerate(zip(names, (ORANGE, AQUA, BLUE))):
        part = table[table["model"] == name].set_index("window")["MAPE_%"].reindex(windows)
        place = np.arange(4) + (i - 1) * 0.27
        axis.bar(place, part.fillna(0), width=0.25, color=color, label=name)
        for x, y in zip(place, part):
            if np.isfinite(y):
                axis.text(x, y + 0.08, f"{y:.1f}", ha="center", color=INK, fontsize=8.5)
    axis.set_xticks(range(4), ["Random split\n(misleading)", "May, Jun", "Jul, Aug", "Sep, Oct"])
    axis.set(ylabel="mean error, % of rate", ylim=(0, 6.4))
    axis.legend(frameon=False, loc="upper left", ncols=3, fontsize=8.5)
    save(figure, "backtest.png")

    # 4. the map that prices unseen cities
    seen_cities = [c for c in cities.index if c in model._cities]
    new = [c for c in cities.index if c not in model._cities]
    effect = 100 * (model.pickup_ + model.delivery_) / 2
    figure, axis = plt.subplots(figsize=(7.2, 3.3))
    look = dict(cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", [BLUE, "#efefef", RED]), vmin=-4, vmax=4)
    dots = axis.scatter(cities.loc[seen_cities, "lon"], cities.loc[seen_cities, "lat"], c=effect[seen_cities], s=55,
                        edgecolors="#ffffff", linewidths=0.8, **look)
    axis.scatter(cities.loc[new, "lon"], cities.loc[new, "lat"], c=effect[new], s=95, marker="s", edgecolors=INK, linewidths=1.2, **look)
    shift = {"Allentown": (-4, 24, "center"), "Chicago": (-8, 5, "right"), "Norfolk": (8, -3, "left")}
    for city in new:
        dx, dy, side = shift.get(city, (8, 5, "left"))
        axis.annotate(city, cities.loc[city, ["lon", "lat"]], xytext=(dx, dy), textcoords="offset points", fontsize=8.5, ha=side)
    axis.grid(False)
    axis.set(xlabel="longitude", ylabel="latitude")
    figure.colorbar(dots, ax=axis, label="effect on rate, %", shrink=0.85).outline.set_visible(False)
    save(figure, "cities.png")


if __name__ == "__main__":
    main()
