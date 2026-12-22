"""Reusable Forecasting & Uncertainty Module for Rural Agriculture Solar IoT.

Transfers core methodological patterns from the Applied Forecasting Methods (AFM)
panel pipeline to generic time-series schemas (solar irradiance, kW generation,
battery SoC, soil moisture, weather covariates) without hardcoded financial
identifiers or weights:
  1. Joint ADF + KPSS stationarity diagnostics & differencing checks.
  2. Leakage-safe expanding time-based K-fold cross-validation.
  3. Horizon-aware lag, rolling, cyclical, and multi-horizon feature framing.
  4. LightGBM quantile regression (with scikit-learn GBDT fallback) and
     sequence-model hooks.
  5. Split-conformalized quantile interval calibration and weighted/unweighted
     evaluation metrics (Skill, PICP, MPIW, NMPIW, Winkler).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional, Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from statsmodels.tsa.stattools import adfuller, kpss

try:
    import lightgbm as lgb  # type: ignore

    HAS_LIGHTGBM = True
except ImportError:
    lgb = None
    HAS_LIGHTGBM = False


@dataclass(frozen=True)
class StationarityReport:
    """Joint ADF + KPSS stationarity summary for a 1D time series."""

    n_obs: int
    adf_stat: float
    adf_pvalue: float
    kpss_stat: float
    kpss_pvalue: float
    verdict: str  # "stationary", "unit_root", "inconclusive", or "insufficient_data"
    diff1_adf_pvalue: Optional[float] = None
    diff1_stationary: Optional[bool] = None


def check_stationarity(
    series: Sequence[float] | pd.Series,
    alpha: float = 0.05,
    check_diff1: bool = True,
) -> StationarityReport:
    """Run joint ADF (H0: unit root) and KPSS (H0: stationary) tests.

    Mirrors the AFM EDA diagnostic gate:
      - ADF p < alpha and KPSS p >= alpha -> "stationary"
      - ADF p >= alpha and KPSS p < alpha -> "unit_root"
      - Otherwise -> "inconclusive"
    """
    arr = np.asarray(pd.Series(series).dropna(), dtype=float)
    n_obs = len(arr)
    if n_obs < 20 or np.allclose(arr, arr[0]):
        return StationarityReport(
            n_obs=n_obs,
            adf_stat=float("nan"),
            adf_pvalue=float("nan"),
            kpss_stat=float("nan"),
            kpss_pvalue=float("nan"),
            verdict="insufficient_data",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_res = adfuller(arr, autolag="AIC")
        kpss_res = kpss(arr, regression="c", nlags="auto")
    adf_stat, adf_p = float(adf_res[0]), float(adf_res[1])
    kpss_stat, kpss_p = float(kpss_res[0]), float(kpss_res[1])

    adf_rejects = adf_p < alpha
    kpss_rejects = kpss_p < alpha
    if adf_rejects and not kpss_rejects:
        verdict = "stationary"
    elif not adf_rejects and kpss_rejects:
        verdict = "unit_root"
    else:
        verdict = "inconclusive"

    diff1_p: Optional[float] = None
    diff1_stat: Optional[bool] = None
    if check_diff1 and n_obs >= 22:
        diff1 = np.diff(arr)
        if not np.allclose(diff1, diff1[0]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                diff1_p = float(adfuller(diff1, autolag="AIC")[1])
            diff1_stat = diff1_p < alpha

    return StationarityReport(
        n_obs=n_obs,
        adf_stat=adf_stat,
        adf_pvalue=adf_p,
        kpss_stat=kpss_stat,
        kpss_pvalue=kpss_p,
        verdict=verdict,
        diff1_adf_pvalue=diff1_p,
        diff1_stationary=diff1_stat,
    )


class TimeBasedKFold:
    """Leakage-safe expanding-window chronological K-fold splitter.

    Strictly guarantees max(train_time) < min(val_time) on every fold.
    """

    def __init__(
        self,
        n_splits: int = 3,
        min_train_fraction: float = 0.45,
        cutoffs: Optional[Sequence[tuple[object, object]]] = None,
    ) -> None:
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        if not (0.1 <= min_train_fraction < 0.9):
            raise ValueError("min_train_fraction must be in [0.1, 0.9)")
        self.n_splits = n_splits
        self.min_train_fraction = min_train_fraction
        self.cutoffs = list(cutoffs) if cutoffs is not None else None

    def split(
        self,
        df: pd.DataFrame,
        time_col: str = "timestamp",
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_indices, val_indices) preserving strict temporal order."""
        times = pd.Series(df[time_col]).reset_index(drop=True)
        unique_times = np.sort(times.unique())
        n_t = len(unique_times)
        if n_t < self.n_splits + 2:
            raise ValueError(f"Not enough unique timestamps ({n_t}) for {self.n_splits} folds.")

        if self.cutoffs is not None:
            for train_end, val_end in self.cutoffs:
                train_mask = times <= train_end
                val_mask = (times > train_end) & (times <= val_end)
                train_idx = np.flatnonzero(train_mask.to_numpy())
                val_idx = np.flatnonzero(val_mask.to_numpy())
                if len(train_idx) == 0 or len(val_idx) == 0:
                    raise ValueError(f"Empty fold for cutoffs ({train_end}, {val_end}).")
                yield train_idx, val_idx
            return

        start_idx = max(1, int(np.floor(n_t * self.min_train_fraction)))
        edges = np.linspace(start_idx, n_t - 1, self.n_splits + 1, dtype=int)
        for k in range(self.n_splits):
            train_end_t = unique_times[edges[k] - 1]
            val_end_t = unique_times[edges[k + 1]] if k < self.n_splits - 1 else unique_times[-1]
            train_idx = np.flatnonzero((times <= train_end_t).to_numpy())
            val_idx = np.flatnonzero(((times > train_end_t) & (times <= val_end_t)).to_numpy())
            if len(train_idx) > 0 and len(val_idx) > 0:
                yield train_idx, val_idx


@dataclass
class HorizonFeatureConfig:
    """Configuration for generic horizon-aware time-series feature engineering."""

    target_col: str = "solar_kw"
    time_col: str = "timestamp"
    group_cols: list[str] = field(default_factory=list)
    covariate_cols: list[str] = field(default_factory=list)
    lags: tuple[int, ...] = (1, 2, 4, 12, 24)
    rolling_windows: tuple[int, ...] = (4, 12, 24)
    diff_lags: tuple[int, ...] = (1,)
    add_cyclical_time: bool = True
    period_steps: int = 24
    horizon: int = 1


def build_horizon_features(
    df: pd.DataFrame,
    config: HorizonFeatureConfig,
    drop_na_target: bool = True,
) -> tuple[pd.DataFrame, list[str], str]:
    """Build leakage-safe lag, rolling, difference, and cyclical features.

    Returns (framed_df, feature_columns, target_horizon_col).
    """
    work = df.copy()
    sort_cols = [*config.group_cols, config.time_col]
    work = work.sort_values(sort_cols).reset_index(drop=True)

    target_out = f"{config.target_col}_h{config.horizon}"
    if config.group_cols:
        grp = work.groupby(config.group_cols, sort=False)
        work[target_out] = grp[config.target_col].shift(-config.horizon)
    else:
        work[target_out] = work[config.target_col].shift(-config.horizon)

    feature_cols: list[str] = []
    base_cols = [config.target_col, *config.covariate_cols]

    for col in base_cols:
        if col not in work.columns:
            continue
        if col != config.target_col:
            feature_cols.append(col)
        for lag in config.lags:
            name = f"{col}_lag_{lag}"
            if config.group_cols:
                work[name] = work.groupby(config.group_cols, sort=False)[col].shift(lag)
            else:
                work[name] = work[col].shift(lag)
            feature_cols.append(name)

        for win in config.rolling_windows:
            mean_name = f"{col}_roll_mean_{win}"
            std_name = f"{col}_roll_std_{win}"
            if config.group_cols:
                s = work.groupby(config.group_cols, sort=False)[col]
                work[mean_name] = s.transform(lambda x: x.rolling(win, min_periods=1).mean())
                work[std_name] = s.transform(lambda x: x.rolling(win, min_periods=1).std()).fillna(0.0)
            else:
                work[mean_name] = work[col].rolling(win, min_periods=1).mean()
                work[std_name] = work[col].rolling(win, min_periods=1).std().fillna(0.0)
            feature_cols.extend([mean_name, std_name])

    for d_lag in config.diff_lags:
        d_name = f"{config.target_col}_diff_{d_lag}"
        if config.group_cols:
            work[d_name] = work.groupby(config.group_cols, sort=False)[config.target_col].diff(d_lag)
        else:
            work[d_name] = work[config.target_col].diff(d_lag)
        feature_cols.append(d_name)

    if config.add_cyclical_time and config.period_steps > 0:
        if pd.api.types.is_datetime64_any_dtype(work[config.time_col]):
            step = work[config.time_col].dt.hour + work[config.time_col].dt.minute / 60.0
        else:
            step = np.arange(len(work), dtype=float) % config.period_steps
        angle = 2.0 * np.pi * np.asarray(step, dtype=float) / float(config.period_steps)
        work["cycle_sin"] = np.sin(angle)
        work["cycle_cos"] = np.cos(angle)
        feature_cols.extend(["cycle_sin", "cycle_cos"])

    work["horizon_steps"] = float(config.horizon)
    feature_cols.append("horizon_steps")

    if drop_na_target:
        work = work.dropna(subset=[target_out]).reset_index(drop=True)

    return work, list(dict.fromkeys(feature_cols)), target_out


class LGBMQuantileForecaster:
    """Multi-quantile forecaster using LightGBM when available, else sklearn GBDT."""

    def __init__(
        self,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90),
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        random_state: int = 42,
        prefer_lightgbm: bool = True,
    ) -> None:
        self.quantiles = tuple(sorted(float(q) for q in quantiles))
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.use_lightgbm = bool(prefer_lightgbm and HAS_LIGHTGBM)
        self.backend_name = "lightgbm" if self.use_lightgbm else "sklearn_gbr"
        self.models: dict[float, object] = {}
        self.feature_medians_: Optional[pd.Series] = None

    def _prepare_X(self, X: pd.DataFrame | np.ndarray, fit: bool = False) -> np.ndarray:
        frame = pd.DataFrame(X).copy()
        if fit:
            self.feature_medians_ = frame.median(numeric_only=True)
        if self.feature_medians_ is not None:
            frame = frame.fillna(self.feature_medians_)
        return frame.fillna(0.0).to_numpy(dtype=float)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Sequence[float] | np.ndarray,
        sample_weight: Optional[Sequence[float] | np.ndarray] = None,
    ) -> "LGBMQuantileForecaster":
        X_arr = self._prepare_X(X, fit=True)
        y_arr = np.asarray(y, dtype=float)
        w_arr = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

        self.models = {}
        for q in self.quantiles:
            if self.use_lightgbm:
                mdl = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    max_depth=self.max_depth,
                    num_leaves=min(31, 2 ** self.max_depth - 1),
                    random_state=self.random_state,
                    verbose=-1,
                )
            else:
                mdl = GradientBoostingRegressor(
                    loss="quantile",
                    alpha=q,
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    max_depth=self.max_depth,
                    random_state=self.random_state,
                )
            mdl.fit(X_arr, y_arr, sample_weight=w_arr)
            self.models[q] = mdl
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> dict[float, np.ndarray]:
        if not self.models:
            raise RuntimeError("Forecaster must be fitted before calling predict().")
        X_arr = self._prepare_X(X, fit=False)
        raw = np.column_stack([self.models[q].predict(X_arr) for q in self.quantiles])
        mono = enforce_monotonic_quantiles(raw)
        return {q: mono[:, i] for i, q in enumerate(self.quantiles)}


class SequenceForecasterHook:
    """Pluggable sequence-model hook over sliding target/covariate windows.

    Allows injecting a custom PyTorch/RNN/GRU/LSTM trainer callable while providing
    a fast, dependency-light Ridge autoregressive baseline out of the box.
    """

    def __init__(
        self,
        window_size: int = 12,
        custom_fit_predict: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
        alpha: float = 1.0,
    ) -> None:
        self.window_size = window_size
        self.custom_fit_predict = custom_fit_predict
        self.model = Ridge(alpha=alpha)
        self._is_fitted = False

    @staticmethod
    def make_windows(series: Sequence[float], window_size: int, horizon: int = 1) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(series, dtype=float)
        X_list, y_list = [], []
        for i in range(window_size, len(arr) - horizon + 1):
            X_list.append(arr[i - window_size : i])
            y_list.append(arr[i + horizon - 1])
        if not X_list:
            return np.empty((0, window_size)), np.empty((0,))
        return np.asarray(X_list), np.asarray(y_list)

    def fit(self, series: Sequence[float], horizon: int = 1) -> "SequenceForecasterHook":
        X_win, y_win = self.make_windows(series, self.window_size, horizon=horizon)
        if len(X_win) == 0:
            raise ValueError("Series too short for sequence window_size + horizon.")
        if self.custom_fit_predict is None:
            self.model.fit(X_win, y_win)
        self._train_X = X_win
        self._train_y = y_win
        self._is_fitted = True
        return self

    def predict_next(self, history_window: Sequence[float]) -> float:
        if not self._is_fitted:
            raise RuntimeError("SequenceForecasterHook must be fitted first.")
        win = np.asarray(history_window, dtype=float)[-self.window_size :].reshape(1, -1)
        if self.custom_fit_predict is not None:
            return float(self.custom_fit_predict(self._train_X, self._train_y, win)[0])
        return float(self.model.predict(win)[0])


def enforce_monotonic_quantiles(matrix: np.ndarray) -> np.ndarray:
    """Sort quantile predictions row-wise so lower <= median <= upper."""
    return np.sort(np.asarray(matrix, dtype=float), axis=1)


def weighted_quantile(
    values: Sequence[float] | np.ndarray,
    quantile: float,
    sample_weight: Optional[Sequence[float] | np.ndarray] = None,
) -> float:
    """Compute weighted (or unweighted) empirical quantile."""
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        raise ValueError("Cannot compute quantile of empty array.")
    if sample_weight is None:
        return float(np.quantile(vals, quantile))
    w = np.asarray(sample_weight, dtype=float)
    w = np.clip(w, 0.0, None)
    if np.sum(w) <= 0:
        return float(np.quantile(vals, quantile))
    order = np.argsort(vals)
    vals_sorted = vals[order]
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted) / np.sum(w_sorted)
    return float(np.interp(quantile, cdf, vals_sorted))


class SplitConformalCalibrator:
    """Conformalized Quantile Regression (CQR) interval calibrator.

    Adjusts raw quantile bounds [q_lo, q_hi] using calibration conformity scores:
        E_i = max(q_lo_i - y_i, y_i - q_hi_i)
    with finite-sample coverage level (1 - alpha) * (n_cal + 1) / n_cal.
    """

    def __init__(self, alpha: float = 0.20, clip_min: Optional[float] = None) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.clip_min = clip_min
        self.q_hat_: float = 0.0
        self.is_fitted_: bool = False

    def fit(
        self,
        y_cal: Sequence[float] | np.ndarray,
        q_lo_cal: Sequence[float] | np.ndarray,
        q_hi_cal: Sequence[float] | np.ndarray,
        sample_weight: Optional[Sequence[float] | np.ndarray] = None,
    ) -> "SplitConformalCalibrator":
        y_arr = np.asarray(y_cal, dtype=float)
        lo_arr = np.asarray(q_lo_cal, dtype=float)
        hi_arr = np.asarray(q_hi_cal, dtype=float)
        n_cal = len(y_arr)
        if n_cal == 0:
            raise ValueError("Calibration set cannot be empty.")

        scores = np.maximum(lo_arr - y_arr, y_arr - hi_arr)
        target_level = min(1.0, (1.0 - self.alpha) * (n_cal + 1.0) / n_cal)
        self.q_hat_ = weighted_quantile(scores, target_level, sample_weight=sample_weight)
        self.is_fitted_ = True
        return self

    def predict_intervals(
        self,
        q_lo: Sequence[float] | np.ndarray,
        q_hi: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("SplitConformalCalibrator must be fitted before predict_intervals().")
        lo = np.asarray(q_lo, dtype=float) - self.q_hat_
        hi = np.asarray(q_hi, dtype=float) + self.q_hat_
        if self.clip_min is not None:
            lo = np.maximum(lo, self.clip_min)
            hi = np.maximum(hi, lo)
        return lo, hi


def weighted_rmse_score(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    weights: Optional[Sequence[float] | np.ndarray] = None,
) -> float:
    """AFM weighted skill score: sqrt(1 - clip(sum(w*(y-yhat)^2)/sum(w*y^2), 0, 1))."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    w = np.ones_like(yt) if weights is None else np.asarray(weights, dtype=float)
    denom = float(np.sum(w * (yt ** 2)))
    if denom <= 0.0:
        return 0.0
    ratio = float(np.sum(w * ((yt - yp) ** 2))) / denom
    return float(np.sqrt(1.0 - np.clip(ratio, 0.0, 1.0)))


def evaluate_point_and_interval(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
    weights: Optional[Sequence[float] | np.ndarray] = None,
    alpha: float = 0.20,
) -> dict[str, float]:
    """Compute point (Skill, RMSE, MAE) and interval (PICP, MPIW, NMPIW, Winkler) metrics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    w = np.ones_like(yt) if weights is None else np.asarray(weights, dtype=float)
    w_norm = w / np.sum(w) if np.sum(w) > 0 else np.ones_like(yt) / len(yt)

    covered = ((yt >= lo) & (yt <= hi)).astype(float)
    width = hi - lo
    y_range = max(float(np.max(yt) - np.min(yt)), 1e-8)

    winkler = width + (2.0 / alpha) * np.maximum(lo - yt, 0.0) + (2.0 / alpha) * np.maximum(yt - hi, 0.0)
    return {
        "skill": weighted_rmse_score(yt, yp, w),
        "rmse": float(np.sqrt(np.sum(w_norm * ((yt - yp) ** 2)))),
        "mae": float(np.sum(w_norm * np.abs(yt - yp))),
        "picp": float(np.mean(covered)),
        "wpicp": float(np.sum(w_norm * covered)),
        "mpiw": float(np.mean(width)),
        "wmpiw": float(np.sum(w_norm * width)),
        "nmpiw": float(np.mean(width) / y_range),
        "winkler": float(np.sum(w_norm * winkler)),
    }
