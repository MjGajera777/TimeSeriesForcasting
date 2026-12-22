"""Synthetic Rural Agriculture Solar + Load Demo & Sensor Anomaly Layer.

Software-only demonstration for Prof. Rutu Parekh's SELC-funded project:
"Solar-Powered IoT Energy Monitoring with AI-ML Forecasting Over Wireless Mesh:
Rural Agriculture Pilot" (Prof. Rutu Parekh, SELC-funded).

All data and metrics produced by this script are SYNTHETIC / PLACEHOLDER
until real field telemetry from the rural agriculture pilot is plugged in.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .forecasting import (
    HorizonFeatureConfig,
    LGBMQuantileForecaster,
    SplitConformalCalibrator,
    TimeBasedKFold,
    build_horizon_features,
    check_stationarity,
    evaluate_point_and_interval,
)


def simulate_rural_agri_telemetry(
    days: int = 14,
    freq_minutes: int = 60,
    rated_pv_kw: float = 5.0,
    seed: int = 42,
    inject_anomalies: bool = True,
) -> pd.DataFrame:
    """Generate a synthetic multi-day rural solar PV + irrigation load dataset."""
    rng = np.random.default_rng(seed)
    steps_per_day = (24 * 60) // freq_minutes
    n_steps = days * steps_per_day
    timestamps = pd.date_range("2026-01-01", periods=n_steps, freq=f"{freq_minutes}min")
    hours = timestamps.hour + timestamps.minute / 60.0

    # Clear-sky diurnal irradiance (W/m^2) between 06:00 and 18:00
    solar_elev = np.clip(np.sin(np.pi * (hours - 6.0) / 12.0), 0.0, None)
    cloud_regime = np.clip(1.0 - 0.35 * np.maximum(0.0, np.sin(np.arange(n_steps) / 19.0)) + rng.normal(0.0, 0.06, n_steps), 0.25, 1.05)
    irradiance_wm2 = 920.0 * (solar_elev ** 1.25) * cloud_regime
    irradiance_wm2 = np.where((hours >= 6.0) & (hours <= 18.0), irradiance_wm2, 0.0)

    ambient_temp_c = 22.0 + 9.5 * np.sin(np.pi * (hours - 8.0) / 12.0) + rng.normal(0.0, 0.8, n_steps)
    # PV derating with cell temperature
    temp_factor = 1.0 - 0.004 * np.maximum(0.0, ambient_temp_c - 25.0)
    solar_kw = np.clip(rated_pv_kw * (irradiance_wm2 / 1000.0) * temp_factor + rng.normal(0.0, 0.05, n_steps), 0.0, rated_pv_kw)
    solar_kw = np.where((hours >= 6.0) & (hours <= 18.0), solar_kw, 0.0)

    # Farm load: base telemetry/shed load + morning (07-10) & evening (16-19) irrigation pump windows
    base_load = 0.25 + 0.05 * rng.normal(0.0, 1.0, n_steps)
    pump_morning = np.where((hours >= 7.0) & (hours < 10.0), 1.65, 0.0)
    pump_evening = np.where((hours >= 16.0) & (hours < 19.0), 1.35, 0.0)
    load_kw = np.clip(base_load + pump_morning + pump_evening + rng.normal(0.0, 0.08, n_steps), 0.10, 4.0)

    # Synthetic soil moisture (%) & battery SoC (%)
    soil_moisture_pct = np.clip(48.0 - 4.0 * np.sin(2.0 * np.pi * hours / 24.0) + rng.normal(0.0, 1.2, n_steps), 20.0, 80.0)
    battery_soc_pct = np.empty(n_steps, dtype=float)
    soc = 60.0
    dt_hours = freq_minutes / 60.0
    cap_kwh = 12.0
    for i in range(n_steps):
        soc = float(np.clip(soc + 100.0 * (solar_kw[i] - load_kw[i]) * dt_hours / cap_kwh, 15.0, 98.0))
        battery_soc_pct[i] = soc

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "node_id": "farm_gateway_01",
            "irradiance_wm2": irradiance_wm2,
            "ambient_temp_c": ambient_temp_c,
            "soil_moisture_pct": soil_moisture_pct,
            "battery_soc_pct": battery_soc_pct,
            "load_kw": load_kw,
            "solar_kw": solar_kw,
        }
    )

    if inject_anomalies and n_steps > 100:
        # Inject 3 synthetic sensor spikes + mild late-window drift for anomaly testing
        df.loc[40, "solar_kw"] = rated_pv_kw * 1.95
        df.loc[115, "solar_kw"] = -0.85
        df.loc[190, "load_kw"] = 5.40
        df.loc[n_steps - 24 :, "solar_kw"] = np.clip(df.loc[n_steps - 24 :, "solar_kw"] * 0.78, 0.0, None)

    return df


@dataclass(frozen=True)
class AnomalyDriftReport:
    """Summary of rolling outlier flags and volatility/mean drift checks."""

    n_rows: int
    outlier_counts: dict[str, int]
    drift_ratio: float
    drift_triggered: bool


def detect_outliers_and_drift(
    df: pd.DataFrame,
    cols: tuple[str, ...] = ("solar_kw", "load_kw"),
    window: int = 24,
    z_thresh: float = 4.0,
    drift_ratio_thresh: float = 1.5,
) -> tuple[pd.DataFrame, AnomalyDriftReport]:
    """Apply rolling MAD-based outlier detection/clipping and volatility drift check."""
    cleaned = df.copy()
    outlier_counts: dict[str, int] = {}

    for col in cols:
        s = cleaned[col].astype(float)
        if "timestamp" in cleaned.columns and pd.api.types.is_datetime64_any_dtype(cleaned["timestamp"]):
            # Diurnal-aware baseline: compare each reading to the same hour-of-day median
            hours = cleaned["timestamp"].dt.hour
            baseline = s.groupby(hours).transform("median")
            resid = s - baseline
            mad = resid.abs().rolling(window, min_periods=4, center=False).median().bfill()
            scale = np.maximum(1.4826 * mad, 0.35)
            z = resid.abs() / scale
            flags = (z > z_thresh) | (s < 0.0)
            cleaned[f"{col}_outlier_flag"] = flags.astype(int)
            cleaned[col] = np.where(flags, np.clip(baseline, 0.0, None), s)
        else:
            med = s.rolling(window, min_periods=4, center=False).median().bfill()
            mad = (s - med).abs().rolling(window, min_periods=4, center=False).median().bfill()
            scale = np.maximum(1.4826 * mad, 0.35)
            z = (s - med).abs() / scale
            flags = (z > z_thresh) | (s < 0.0)
            cleaned[f"{col}_outlier_flag"] = flags.astype(int)
            cleaned[col] = np.where(flags, np.clip(med, 0.0, None), s)
        outlier_counts[col] = int(flags.sum())

    # Volatility drift check (recent 24h std vs prior baseline std, analogous to wMPIW ratio)
    primary = cleaned[cols[0]].astype(float)
    recent_std = float(primary.iloc[-window:].std()) if len(primary) >= window else float(primary.std())
    base_std = float(primary.iloc[:-window].std()) if len(primary) > window else recent_std
    drift_ratio = recent_std / max(base_std, 1e-6)
    report = AnomalyDriftReport(
        n_rows=len(cleaned),
        outlier_counts=outlier_counts,
        drift_ratio=drift_ratio,
        drift_triggered=bool(drift_ratio > drift_ratio_thresh or drift_ratio < (1.0 / drift_ratio_thresh)),
    )
    return cleaned, report


def run_agri_pilot_demo(
    days: int = 14,
    horizon: int = 1,
    seed: int = 42,
    save_csv: Optional[Path] = None,
) -> dict[str, object]:
    """Run the end-to-end synthetic 24-hour rural solar + load forecasting demo."""
    raw_df = simulate_rural_agri_telemetry(days=days, seed=seed, inject_anomalies=True)
    clean_df, anomaly_report = detect_outliers_and_drift(raw_df)
    stat_report = check_stationarity(clean_df["solar_kw"])

    cfg = HorizonFeatureConfig(
        target_col="solar_kw",
        time_col="timestamp",
        group_cols=["node_id"],
        covariate_cols=["irradiance_wm2", "ambient_temp_c", "soil_moisture_pct", "load_kw"],
        lags=(1, 2, 3, 24),
        rolling_windows=(4, 24),
        diff_lags=(1,),
        add_cyclical_time=True,
        period_steps=24,
        horizon=horizon,
    )
    framed, feat_cols, target_col = build_horizon_features(clean_df, cfg, drop_na_target=True)

    # Hold out final 24 hours as the forecast evaluation window
    n_eval = 24
    train_cal_df = framed.iloc[:-n_eval].reset_index(drop=True)
    eval_df = framed.iloc[-n_eval:].reset_index(drop=True)

    # Leakage-safe expanding K-fold CV on train_cal_df
    kfold = TimeBasedKFold(n_splits=3, min_train_fraction=0.45)
    cv_skills: list[float] = []
    backend_name = "unknown"
    for tr_idx, va_idx in kfold.split(train_cal_df, time_col="timestamp"):
        mdl = LGBMQuantileForecaster(quantiles=(0.10, 0.50, 0.90), n_estimators=120, random_state=seed)
        backend_name = mdl.backend_name
        mdl.fit(train_cal_df.iloc[tr_idx][feat_cols], train_cal_df.iloc[tr_idx][target_col])
        preds = mdl.predict(train_cal_df.iloc[va_idx][feat_cols])
        m = evaluate_point_and_interval(
            train_cal_df.iloc[va_idx][target_col],
            preds[0.50],
            preds[0.10],
            preds[0.90],
        )
        cv_skills.append(m["skill"])

    # Split-conformal calibration on the last 48h of train_cal_df
    cal_split = max(24, len(train_cal_df) - 48)
    fit_df = train_cal_df.iloc[:cal_split]
    cal_df = train_cal_df.iloc[cal_split:]

    final_mdl = LGBMQuantileForecaster(quantiles=(0.10, 0.50, 0.90), n_estimators=150, random_state=seed)
    final_mdl.fit(fit_df[feat_cols], fit_df[target_col])

    cal_preds = final_mdl.predict(cal_df[feat_cols])
    calibrator = SplitConformalCalibrator(alpha=0.20, clip_min=0.0)
    calibrator.fit(cal_df[target_col], cal_preds[0.10], cal_preds[0.90])

    eval_preds = final_mdl.predict(eval_df[feat_cols])
    lo_cal, hi_cal = calibrator.predict_intervals(eval_preds[0.10], eval_preds[0.90])
    eval_metrics = evaluate_point_and_interval(eval_df[target_col], eval_preds[0.50], lo_cal, hi_cal, alpha=0.20)

    forecast_out = pd.DataFrame(
        {
            "timestamp": eval_df["timestamp"],
            "node_id": eval_df["node_id"],
            "actual_solar_kw": eval_df[target_col],
            "load_kw": eval_df["load_kw"],
            "pred_p10_kw": lo_cal,
            "pred_p50_kw": np.maximum(eval_preds[0.50], 0.0),
            "pred_p90_kw": hi_cal,
        }
    )

    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        forecast_out.to_csv(save_csv, index=False)

    return {
        "backend": backend_name,
        "stationarity": stat_report,
        "anomaly_report": anomaly_report,
        "cv_skills": cv_skills,
        "eval_metrics": eval_metrics,
        "conformal_q_hat": calibrator.q_hat_,
        "forecast_df": forecast_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic rural agri-solar forecasting demo.")
    parser.add_argument("--days", type=int, default=14, help="Number of synthetic days to simulate.")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in hours.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional CSV path for 24h forecast output.")
    args = parser.parse_args()

    res = run_agri_pilot_demo(days=args.days, horizon=args.horizon, seed=args.seed, save_csv=args.out_csv)
    stat = res["stationarity"]
    anom = res["anomaly_report"]
    ev = res["eval_metrics"]

    print("=== [SYNTHETIC / PLACEHOLDER] Rural Agri-Solar Forecasting Demo ===")
    print(f"Quantile backend   : {res['backend']}")
    print(f"Stationarity       : verdict={stat.verdict}, ADF p={stat.adf_pvalue:.4f}, KPSS p={stat.kpss_pvalue:.4f}, diff1_stat={stat.diff1_stationary}")
    print(f"Anomaly & Drift    : outliers={anom.outlier_counts}, drift_ratio={anom.drift_ratio:.3f}, drift_triggered={anom.drift_triggered}")
    print(f"3-Fold CV Skills   : {[round(s, 4) for s in res['cv_skills']]}")
    print(f"Conformal q_hat    : {res['conformal_q_hat']:.4f} kW")
    print(
        f"24h Eval (80% CQR) : Skill={ev['skill']:.4f}, RMSE={ev['rmse']:.4f} kW, "
        f"PICP={ev['picp']:.3f}, MPIW={ev['mpiw']:.4f} kW"
    )


if __name__ == "__main__":
    main()
