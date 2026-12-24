"""A small structured model of the logarithm of rate per mile.

log(rate / mile) = distance curve + weight curve + equipment
                 + pickup city + delivery city + lane
                 + market index + raised market level
                 + slow growth over the year + quarter end rise by equipment
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

OUTLIER = 0.2  # log units. Good loads stay under 0.1, corrupted ones start at 0.4


class FreightRateModel:
    def __init__(self, quarter_end: bool = True, lanes: bool = True, elevated: bool = True):
        self.quarter_end, self.lanes, self.elevated = quarter_end, lanes, elevated

    # design matrix ---------------------------------------------------------
    def _numeric(self, f: pd.DataFrame) -> np.ndarray:
        log_miles = np.log(f["distance"].to_numpy(float))[:, None]
        tons = f["weight"].to_numpy(float)[:, None] / 10_000
        flat = (f["equipment"] == "Flatbed").to_numpy(float)[:, None]
        reefer = (f["equipment"] == "Reefer").to_numpy(float)[:, None]
        market = f["market_index"].to_numpy(float)[:, None]
        rise = f["quarter_end"].to_numpy(float)[:, None]
        columns = [
            self._miles.transform(log_miles),
            self._weight.transform(tons),
            flat,
            reefer,
            5 * market,
            3 * market * (log_miles - 6.8),
            f["months"].to_numpy(float)[:, None] / 5,
        ]
        if self.quarter_end:
            columns += [rise, rise**2, rise * flat, rise * reefer]
        if self.elevated:
            columns.append(f["elevated"].to_numpy(float)[:, None])
        return np.hstack(columns)

    def _one_hot(self, names: pd.Series) -> np.ndarray:
        out = np.zeros((len(names), len(self._cities)))
        out[np.arange(len(names)), names.map(self._cities).to_numpy(int)] = 1.0
        return out

    # fitting ---------------------------------------------------------------
    def fit(self, frame: pd.DataFrame, cities: pd.DataFrame) -> "FreightRateModel":
        """Fit, drop the corrupted labels the first fit exposes, fit again."""
        target = np.log(frame["posted_rate"] / frame["distance"])
        plausible = target.between(np.log(1.4), np.log(4.5))
        # The first pass leaves lanes out: one corrupted rate on a thin lane
        # would move that lane and make its good loads look wrong.
        lanes, self.lanes = self.lanes, False
        self._fit_once(frame[plausible], target[plausible], cities)
        self.lanes = lanes
        self.bad_labels_ = (target - self._log_rate_per_mile(frame)).abs() > OUTLIER
        good = ~self.bad_labels_
        self._fit_once(frame[good], target[good], cities)
        return self

    def _fit_once(self, f: pd.DataFrame, target: pd.Series, cities: pd.DataFrame) -> None:
        knots = dict(n_knots=7, degree=3, extrapolation="linear")
        self._miles = SplineTransformer(**knots).fit(np.log(f[["distance"]].to_numpy(float)))
        self._weight = SplineTransformer(**knots).fit(f[["weight"]].to_numpy(float) / 10_000)
        seen = sorted(set(f["pickup"]) | set(f["delivery"]))
        self._cities = {city: i for i, city in enumerate(seen)}
        numeric = self._numeric(f)
        design = np.hstack([numeric, self._one_hot(f["pickup"]), self._one_hot(f["delivery"])])
        self._ridge = Ridge(alpha=0.3).fit(design, target)
        split, n = numeric.shape[1], len(seen)
        self._beta = self._ridge.coef_[:split]
        pickup, delivery = self._ridge.coef_[split : split + n], self._ridge.coef_[split + n :]
        self._base = self._ridge.intercept_ + pickup.mean() + delivery.mean()
        self._city_effects(seen, pickup - pickup.mean(), delivery - delivery.mean(), cities)
        self._lane_effects(f, target)

    def _city_effects(self, seen, pickup, delivery, cities: pd.DataFrame) -> None:
        """Seen cities keep their own effect, unseen ones are read off the map."""
        self.pickup_ = pd.Series(pickup, seen)
        self.delivery_ = pd.Series(delivery, seen)
        unseen = [c for c in cities.index if c not in self._cities]
        if unseen:
            spots = (cities - cities.loc[seen].mean()) / cities.loc[seen].std()
            kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                surface = GaussianProcessRegressor(kernel, normalize_y=True, random_state=0)
                surface.fit(spots.loc[seen], (pickup + delivery) / 2)
            guess = pd.Series(surface.predict(spots.loc[unseen]), unseen)
            self.pickup_ = pd.concat([self.pickup_, guess])
            self.delivery_ = pd.concat([self.delivery_, guess])

    def _lane_effects(self, f: pd.DataFrame, target: pd.Series) -> None:
        """Mean leftover per lane, pulled towards zero when a lane has few loads."""
        self.lane_ = pd.Series(dtype=float)
        if not self.lanes:
            return
        left = (target - self._log_rate_per_mile(f)).to_frame("left")
        groups = left.groupby([f["pickup"], f["delivery"]])["left"]
        size, mean = groups.size(), groups.mean()
        many = size >= 2
        noise = (groups.var()[many] * (size[many] - 1)).sum() / (size[many] - 1).sum()
        lane = max(mean[many].var() - (noise / size[many]).mean(), 1e-8)
        self.shrink_ = noise / lane
        self.lane_ = mean * size / (size + self.shrink_)

    # prediction ------------------------------------------------------------
    def _log_rate_per_mile(self, f: pd.DataFrame) -> pd.Series:
        out = self._base + self._numeric(f) @ self._beta
        out = out + f["pickup"].map(self.pickup_).to_numpy(float)
        out = out + f["delivery"].map(self.delivery_).to_numpy(float)
        lane = getattr(self, "lane_", pd.Series(dtype=float))
        if len(lane):
            keys = pd.MultiIndex.from_frame(f[["pickup", "delivery"]])
            out = out + lane.reindex(keys).fillna(0.0).to_numpy()
        return pd.Series(out, index=f.index)

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        return np.exp(self._log_rate_per_mile(frame)) * frame["distance"]
