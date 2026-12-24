"""Loading and cleaning. Every rule here comes from something seen in the data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
START = pd.Timestamp("2025-01-01")
QUARTER_END_MONTHS = (3, 6, 9, 12)


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def daily_market(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per day. It is a feature, so future days are allowed."""
    rows = pd.concat([f[["date", "market_index"]] for f in frames])
    daily = rows.groupby("date")["market_index"].mean().sort_index()
    # A day where every load lacks the index takes the value between its neighbours.
    return daily.interpolate(limit_direction="both")


def market_steps(daily: pd.Series, jump: float = 0.06) -> pd.DataFrame:
    """Find days on which the market index jumps to a new level.

    The index has a weekly cycle and a slow yearly wave. Comparing a day with
    the same weekday one week earlier removes both: ordinary days move by less
    than 0.03, while a level change shows up as a run of large differences.
    """
    diff = daily.diff(7)
    big = diff.abs() > jump
    first = big & ~big.shift(1, fill_value=False)
    return pd.DataFrame({"date": diff.index[first], "size": diff[first].to_numpy()})


def elevated_market(dates: pd.Series, steps: pd.DataFrame) -> np.ndarray:
    """1 while the index sits on a raised level, else 0. Uses features only."""
    level = np.zeros(len(dates))
    for step in steps.itertuples():
        level += np.where(dates >= step.date, np.sign(step.size), 0.0)
    return np.clip(level, 0, 1)


def prepare(frame: pd.DataFrame, daily: pd.Series) -> pd.DataFrame:
    """Fix the inputs and add the model features. Never reads the target."""
    out = frame.copy()
    # Some weights carry a minus sign. Their size looks like every other weight
    # and their rates fit once the sign is dropped, so it is a sign error.
    out["weight_missing"] = out["weight"].isna()
    out["weight"] = out["weight"].abs().fillna(31_300.0)
    # The index moves by day, so a gap is filled with the mean of the same day.
    if "market_index" not in out:
        out["market_index"] = np.nan
    out["market_index"] = out["market_index"].fillna(out["date"].map(daily))
    day, length = out["date"].dt.day, out["date"].dt.days_in_month
    out["months"] = (out["date"] - START).dt.days / 30.4
    out["quarter_end"] = np.where(out["date"].dt.month.isin(QUARTER_END_MONTHS), day / length, 0.0)
    out["elevated"] = elevated_market(out["date"], market_steps(daily))
    return out


def city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """One latitude and longitude per city, from pickups and deliveries."""
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            part = frame[[side, f"{side}_lat", f"{side}_lon"]]
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city").sort_index()
