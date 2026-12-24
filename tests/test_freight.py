"""Fast checks on small made up data, no Spotter files needed."""
import numpy as np
import pandas as pd
import pytest

from freight.data import city_table, daily_market, elevated_market, market_steps, prepare
from freight.model import FreightRateModel

CITIES = {"Aville": (30, -100), "Btown": (32, -96), "Cburg": (35, -90), "Dport": (38, -85),
          "Eford": (41, -80), "Fcity": (44, -75), "Gton": (36, -98), "Hview": (40, -90)}


def make_loads(n=6000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = np.array(list(CITIES))
    a = rng.integers(0, len(names), n)
    b = (a + rng.integers(1, len(names), n)) % len(names)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 240, n)), "D")
    f = pd.DataFrame({"pickup": names[a], "delivery": names[b], "date": dates})
    for side in ("pickup", "delivery"):
        f[f"{side}_lat"] = f[side].map(lambda c: CITIES[c][0])
        f[f"{side}_lon"] = f[side].map(lambda c: CITIES[c][1])
    f["distance"] = rng.uniform(150, 2500, n).round(1)
    f["equipment"] = rng.choice(["Dry Van", "Flatbed", "Reefer"], n)
    f["weight"] = rng.uniform(8000, 47000, n).round()
    f["market_index"] = 1 + 0.08 * np.sin(2 * np.pi * f["date"].dt.dayofyear / 7) + rng.normal(0, 0.02, n)
    rise = np.where(f["date"].dt.month.isin([3, 6]), f["date"].dt.day / f["date"].dt.days_in_month, 0)
    log_rate = (0.9 - 0.12 * np.log(f["distance"] / 500) + 0.12 * f["market_index"] + 0.04 * rise
                + 0.1 * (f["equipment"] == "Reefer") - 0.002 * (f["pickup_lat"] + f["delivery_lat"] - 70))
    f["posted_rate"] = np.exp(log_rate + rng.normal(0, 0.01, n)) * f["distance"]
    return f


def test_prepare_repairs_inputs_without_touching_the_original():
    raw = make_loads(200)
    raw.loc[0, "weight"] = -raw.loc[0, "weight"]
    raw.loc[1, "weight"] = np.nan
    raw.loc[2, "market_index"] = np.nan
    before = raw.copy()
    out = prepare(raw, daily_market(raw))
    assert (out["weight"] > 0).all() and out["market_index"].notna().all()
    assert out.loc[0, "weight"] == abs(before.loc[0, "weight"])
    pd.testing.assert_frame_equal(raw, before)


def test_quarter_end_only_moves_in_quarter_end_months():
    raw = make_loads(50).head(3).copy()
    raw["date"] = pd.to_datetime(["2025-11-30", "2025-12-01", "2025-12-31"])
    out = prepare(raw, daily_market(raw))
    assert out["quarter_end"].tolist() == pytest.approx([0, 1 / 31, 1])


def test_market_steps_ignore_the_weekly_cycle_and_find_the_jump():
    days = pd.date_range("2025-01-01", periods=120)
    index = pd.Series(1 + 0.1 * np.sin(2 * np.pi * np.arange(120) / 7), days)
    assert market_steps(index).empty
    index.iloc[60:90] += 0.12
    steps = market_steps(index)
    assert steps["date"].tolist() == [days[60], days[90]]
    flag = elevated_market(pd.Series(days), steps)
    assert flag[59] == 0 and flag[60] == 1 and flag[89] == 1 and flag[90] == 0


def test_corrupted_rates_are_found_and_do_not_move_the_fit():
    raw = make_loads()
    bad = np.random.default_rng(1).choice(len(raw), 80, replace=False)
    dirty = raw.copy()
    dirty.loc[bad[:40], "posted_rate"] *= 3.5
    dirty.loc[bad[40:], "posted_rate"] *= 0.3
    daily, cities = daily_market(raw), city_table(raw)
    model = FreightRateModel().fit(prepare(dirty, daily), cities)
    assert set(np.flatnonzero(model.bad_labels_)) == set(bad)
    share = (model.predict(prepare(raw, daily)) / raw["posted_rate"] - 1).abs()
    assert share.mean() < 0.012


def test_unseen_city_is_priced_from_the_map():
    raw = make_loads()
    daily, cities = daily_market(raw), city_table(raw)
    ready = prepare(raw, daily)
    touches = (ready["pickup"] == "Cburg") | (ready["delivery"] == "Cburg")
    model = FreightRateModel().fit(ready[~touches], cities)
    predicted = model.predict(ready[touches])
    assert predicted.notna().all()
    assert (predicted / ready.loc[touches, "posted_rate"] - 1).abs().mean() < 0.03


def test_quote_signal_is_never_used():
    raw = make_loads(2000)
    daily, cities = daily_market(raw), city_table(raw)
    model = FreightRateModel().fit(prepare(raw, daily), cities)
    a = model.predict(prepare(raw.assign(quote_signal=0.0), daily))
    b = model.predict(prepare(raw.assign(quote_signal=99.0), daily))
    pd.testing.assert_series_equal(a, b)
