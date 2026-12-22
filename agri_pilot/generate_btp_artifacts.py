"""Generate grounded figures and metrics for the BTP Agri-Pilot Report & Slides.

Executes the real `btp_agri_pilot` pipeline on synthetic/placeholder rural
solar + irrigation load telemetry and saves PNG/PDF charts + JSON metrics
into `btp_agri_pilot/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf

from .agri_pilot_demo import (
    detect_outliers_and_drift,
    run_agri_pilot_demo,
    simulate_rural_agri_telemetry,
)
from .forecasting import (
    HorizonFeatureConfig,
    SequenceForecasterHook,
    TimeBasedKFold,
    build_horizon_features,
    check_stationarity,
    weighted_rmse_score,
)
from .twin_mesh_sim import DEFAULT_FARM_MESH, simulate_mesh_and_twin

FIG_DIR = Path(__file__).resolve().parent / "figures"
SYNTH_TAG = "[SYNTHETIC / PILOT PLACEHOLDER DATA]"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
    }
)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Run core pipeline
    raw_df = simulate_rural_agri_telemetry(days=14, seed=42, inject_anomalies=True)
    clean_df, anom_report = detect_outliers_and_drift(raw_df)
    stat_raw = check_stationarity(clean_df["solar_kw"])
    demo_res = run_agri_pilot_demo(days=14, horizon=1, seed=42)
    forecast_df: pd.DataFrame = demo_res["forecast_df"]  # type: ignore[assignment]
    mesh_df, twin_df, twin_summary = simulate_mesh_and_twin(forecast_df, seed=42)

    # --- Figure 1: EDA Solar & Load Diurnal Profile + Injected Anomalies ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    fig.suptitle(f"Rural Agri-Pilot Telemetry Overview  {SYNTH_TAG}", fontsize=12.5, fontweight="bold", y=1.02)

    ax = axes[0]
    t_days = np.arange(len(raw_df)) / 24.0
    ax.plot(t_days, raw_df["solar_kw"], color="#D97706", lw=1.1, label="Raw Solar PV (kW)")
    ax.plot(t_days, raw_df["load_kw"], color="#2563EB", lw=1.0, alpha=0.85, label="Farm + Pump Load (kW)")
    sol_flags = clean_df["solar_kw_outlier_flag"] == 1
    load_flags = clean_df["load_kw_outlier_flag"] == 1
    ax.scatter(t_days[sol_flags], raw_df.loc[sol_flags, "solar_kw"], color="#DC2626", s=45, zorder=5, label="Flagged Solar Anomaly")
    ax.scatter(t_days[load_flags], raw_df.loc[load_flags, "load_kw"], color="#7C3AED", marker="^", s=50, zorder=5, label="Flagged Load Anomaly")
    ax.set_title("14-Day Hourly Telemetry Stream")
    ax.set_xlabel("Time (Days)")
    ax.set_ylabel("Power (kW)")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    clean_tmp = clean_df.copy()
    clean_tmp["hour"] = clean_tmp["timestamp"].dt.hour
    diurnal = clean_tmp.groupby("hour")[["solar_kw", "load_kw"]].agg(["mean", "std"])
    hrs = diurnal.index.to_numpy()
    ax.plot(hrs, diurnal[("solar_kw", "mean")], color="#D97706", lw=2.0, label="Mean Solar PV (kW)")
    ax.fill_between(
        hrs,
        np.maximum(0.0, diurnal[("solar_kw", "mean")] - diurnal[("solar_kw", "std")]),
        diurnal[("solar_kw", "mean")] + diurnal[("solar_kw", "std")],
        color="#F59E0B",
        alpha=0.22,
        label="Solar ±1 SD",
    )
    ax.plot(hrs, diurnal[("load_kw", "mean")], color="#2563EB", lw=2.0, label="Mean Farm Load (kW)")
    ax.set_title("24-Hour Diurnal Cycle (Cleaned Stream)")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Power (kW)")
    ax.set_xticks(range(0, 25, 4))
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    _save_fig(fig, "01_eda_solar_load_diurnal")

    # --- Figure 2: Stationarity & ACF/PACF Diagnostics ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    fig.suptitle(f"Stationarity & Autocorrelation Diagnostics  {SYNTH_TAG}", fontsize=12.5, fontweight="bold", y=1.02)

    s_vals = clean_df["solar_kw"]
    roll_mean = s_vals.rolling(24, min_periods=1).mean()
    roll_std = s_vals.rolling(24, min_periods=1).std().fillna(0.0)
    axes[0].plot(t_days, s_vals, color="#9CA3AF", lw=0.8, alpha=0.6, label="Solar kW")
    axes[0].plot(t_days, roll_mean, color="#059669", lw=1.8, label="24h Rolling Mean")
    axes[0].plot(t_days, roll_std, color="#DC2626", lw=1.4, ls="--", label="24h Rolling Std")
    axes[0].set_title(f"Rolling Stats ({stat_raw.verdict.upper()})")
    axes[0].set_xlabel("Day")
    axes[0].set_ylabel("kW")
    axes[0].legend(fontsize=8)

    lags_k = np.arange(0, 26)
    acf_raw = acf(s_vals.to_numpy(), nlags=25, fft=True)
    acf_diff1 = acf(np.diff(s_vals.to_numpy()), nlags=25, fft=True)
    axes[1].stem(lags_k, acf_raw, linefmt="#D97706", markerfmt="o", basefmt="k-")
    axes[1].axhline(1.96 / np.sqrt(len(s_vals)), color="#6B7280", ls="--", lw=0.9)
    axes[1].axhline(-1.96 / np.sqrt(len(s_vals)), color="#6B7280", ls="--", lw=0.9)
    axes[1].set_title("ACF: Raw Solar kW (24h Diurnal)")
    axes[1].set_xlabel("Lag (Hours)")
    axes[1].set_ylabel("ACF")

    axes[2].stem(lags_k, acf_diff1, linefmt="#2563EB", markerfmt="o", basefmt="k-")
    axes[2].axhline(1.96 / np.sqrt(len(s_vals) - 1), color="#6B7280", ls="--", lw=0.9)
    axes[2].axhline(-1.96 / np.sqrt(len(s_vals) - 1), color="#6B7280", ls="--", lw=0.9)
    axes[2].set_title(f"ACF: First-Differenced (d=1, ADF p={stat_raw.diff1_adf_pvalue:.3f})")
    axes[2].set_xlabel("Lag (Hours)")
    axes[2].set_ylabel("ACF")
    fig.tight_layout()
    _save_fig(fig, "02_stationarity_acf_diagnostics")

    # --- Figure 3: Diurnal Outlier & Drift Monitoring ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
    fig.suptitle(f"Rolling Outlier & Drift Monitoring Layer  {SYNTH_TAG}", fontsize=12.5, fontweight="bold", y=1.02)

    hrs_raw = raw_df["timestamp"].dt.hour
    base_med = raw_df["solar_kw"].groupby(hrs_raw).transform("median")
    resid = raw_df["solar_kw"] - base_med
    mad = resid.abs().rolling(24, min_periods=4).median().bfill()
    z_score = resid.abs() / np.maximum(1.4826 * mad, 0.35)

    axes[0].plot(t_days, z_score, color="#4B5563", lw=1.0, label="Diurnal MAD |z|-score")
    axes[0].axhline(4.0, color="#DC2626", ls="--", lw=1.3, label="Threshold (z = 4.0)")
    axes[0].scatter(t_days[sol_flags], z_score[sol_flags], color="#DC2626", s=50, zorder=5, label="Flagged Spikes")
    axes[0].set_title(f"Solar Anomaly Score (Flagged: {anom_report.outlier_counts['solar_kw']})")
    axes[0].set_xlabel("Day")
    axes[0].set_ylabel("Robust |z|-score")
    axes[0].legend(fontsize=8)

    base_std = float(clean_df["solar_kw"].iloc[:-24].std())
    roll_ratio = clean_df["solar_kw"].rolling(24, min_periods=12).std() / max(base_std, 1e-6)
    axes[1].plot(t_days, roll_ratio, color="#0D9488", lw=1.6, label="24h Std / Baseline Std")
    axes[1].axhline(1.5, color="#DC2626", ls="--", lw=1.1, label="Upper Drift Trigger (1.50)")
    axes[1].axhline(1.0 / 1.5, color="#DC2626", ls=":", lw=1.1, label="Lower Drift Trigger (0.67)")
    axes[1].set_title(f"Volatility Drift Ratio (Latest: {anom_report.drift_ratio:.3f})")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Std Ratio")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, "03_outlier_drift_detection")

    # --- Figure 4: Time-Based K-Fold Timeline & Baseline Comparison ---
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
        horizon=1,
    )
    framed, feat_cols, target_col = build_horizon_features(clean_df, cfg, drop_na_target=True)
    train_cal_df = framed.iloc[:-24].reset_index(drop=True)
    eval_df = framed.iloc[-24:].reset_index(drop=True)

    # Persistence (lag-24h) and SequenceHook (Ridge) on the same 24h eval window
    pers_pred = eval_df["solar_kw_lag_24"].fillna(0.0).to_numpy()
    pers_skill = weighted_rmse_score(eval_df[target_col], pers_pred)
    pers_rmse = float(np.sqrt(np.mean((eval_df[target_col] - pers_pred) ** 2)))

    seq_hook = SequenceForecasterHook(window_size=24, alpha=1.0).fit(train_cal_df[target_col].to_numpy(), horizon=1)
    hist_series = np.concatenate([train_cal_df[target_col].to_numpy()[-24:], eval_df[target_col].to_numpy()])
    seq_preds = np.array([max(0.0, seq_hook.predict_next(hist_series[i : i + 24])) for i in range(24)])
    seq_skill = weighted_rmse_score(eval_df[target_col], seq_preds)
    seq_rmse = float(np.sqrt(np.mean((eval_df[target_col] - seq_preds) ** 2)))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
    fig.suptitle(f"Leakage-Safe Time-Based K-Fold & Model Comparison  {SYNTH_TAG}", fontsize=12.5, fontweight="bold", y=1.02)

    kfold = TimeBasedKFold(n_splits=3, min_train_fraction=0.45)
    for k, (tr_idx, va_idx) in enumerate(kfold.split(train_cal_df, time_col="timestamp"), start=1):
        axes[0].barh(k, len(tr_idx), left=0, height=0.5, color="#3B82F6", alpha=0.85, label="Train" if k == 1 else "")
        axes[0].barh(k, len(va_idx), left=len(tr_idx), height=0.5, color="#F59E0B", alpha=0.9, label="Val (Strict Future)" if k == 1 else "")
    axes[0].set_yticks([1, 2, 3])
    axes[0].set_yticklabels(["Fold 1", "Fold 2", "Fold 3"])
    axes[0].set_xlabel("Chronological Sample Index (Hours)")
    axes[0].set_title("3-Fold Expanding Time-Based Split")
    axes[0].legend(fontsize=8, loc="lower right")

    models = ["Persistence\n(Lag-24h)", "SequenceHook\n(Ridge W=24)", f"Quantile Median\n({demo_res['backend']})"]
    skills = [pers_skill, seq_skill, demo_res["eval_metrics"]["skill"]]
    rmses = [pers_rmse, seq_rmse, demo_res["eval_metrics"]["rmse"]]
    x = np.arange(len(models))
    bars = axes[1].bar(x, skills, color=["#9CA3AF", "#0D9488", "#2563EB"], width=0.52)
    for bar, sk, rm in zip(bars, skills, rmses):
        axes[1].text(bar.get_x() + bar.get_width() / 2, sk + 0.02, f"Skill={sk:.3f}\nRMSE={rm:.3f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=9)
    axes[1].set_ylabel("Weighted Skill Score")
    axes[1].set_title("24-Hour Held-Out Evaluation")
    fig.tight_layout()
    _save_fig(fig, "04_kfold_cv_and_baselines")

    # --- Figure 5: Calibrated 80% Conformal Forecast Intervals ---
    fig, ax = plt.subplots(figsize=(11.0, 4.2))
    hrs_eval = np.arange(len(forecast_df))
    ax.fill_between(hrs_eval, forecast_df["pred_p10_kw"], forecast_df["pred_p90_kw"], color="#93C5FD", alpha=0.45, label="80% Conformal Interval [p10, p90]")
    ax.plot(hrs_eval, forecast_df["pred_p50_kw"], color="#1D4ED8", lw=2.0, label="Forecast Median (p50)")
    ax.plot(hrs_eval, forecast_df["actual_solar_kw"], color="#111827", lw=1.8, ls="--", marker="o", ms=3.5, label="Actual Solar PV (Synthetic)")
    ev = demo_res["eval_metrics"]
    ax.set_title(
        f"24-Hour Calibrated Solar Forecast  |  Skill={ev['skill']:.4f}, PICP={ev['picp']:.3f}, MPIW={ev['mpiw']:.3f} kW  {SYNTH_TAG}",
        fontsize=11,
    )
    ax.set_xlabel("Forecast Horizon Step (Hours)")
    ax.set_ylabel("Solar Generation (kW)")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    _save_fig(fig, "05_conformal_forecast_intervals")

    # --- Figure 6: Digital Twin & Wireless Mesh Simulation ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    fig.suptitle(f"Digital Twin & Wireless Mesh Simulation  {SYNTH_TAG}", fontsize=12.5, fontweight="bold", y=1.02)

    ax = axes[0]
    t_h = np.arange(len(twin_df))
    ax.plot(t_h, twin_df["gateway_soc_pct"], color="#059669", lw=2.2, label="Gateway Battery SoC (%)")
    ax.axhline(25.0, color="#DC2626", ls="--", lw=1.1, label="Min SoC Guard (25%)")
    disp_mask = twin_df["pump_action"] == "DISPATCH_PUMP"
    ax.scatter(t_h[disp_mask], twin_df.loc[disp_mask, "gateway_soc_pct"], color="#2563EB", s=45, zorder=5, label=f"Pump Dispatched ({int(disp_mask.sum())}h)")
    ax.set_title("Gateway Battery SoC & Pump Dispatch")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Battery SoC (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    node_stats = mesh_df.groupby("node_id").agg(pdr=("delivered", "mean"), lat_p95=("latency_ms", lambda x: np.percentile(x, 95)))
    node_names = [n.replace("_", "\n") for n in node_stats.index]
    x_n = np.arange(len(node_names))
    b1 = ax.bar(x_n - 0.18, node_stats["pdr"] * 100.0, width=0.36, color="#0D9488", label="Packet Delivery (%)")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Packet Delivery Rate (%)")
    ax.set_xticks(x_n)
    ax.set_xticklabels(node_names, fontsize=8.5)
    ax2 = ax.twinx()
    b2 = ax2.bar(x_n + 0.18, node_stats["lat_p95"], width=0.36, color="#F59E0B", label="p95 Latency (ms)")
    ax2.set_ylabel("p95 Latency (ms)")
    ax2.set_ylim(0, max(140.0, float(node_stats["lat_p95"].max()) * 1.25))
    ax.set_title(f"Mesh QoS (Overall PDR={twin_summary['mesh_pdr']*100:.2f}%, p95={twin_summary['mesh_latency_p95_ms']:.1f} ms)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower right")
    fig.tight_layout()
    _save_fig(fig, "06_digital_twin_mesh_sim")

    summary_payload = {
        "backend": demo_res["backend"],
        "stationarity": {
            "n_obs": stat_raw.n_obs,
            "adf_stat": stat_raw.adf_stat,
            "adf_pvalue": stat_raw.adf_pvalue,
            "kpss_stat": stat_raw.kpss_stat,
            "kpss_pvalue": stat_raw.kpss_pvalue,
            "verdict": stat_raw.verdict,
            "diff1_adf_pvalue": stat_raw.diff1_adf_pvalue,
            "diff1_stationary": stat_raw.diff1_stationary,
        },
        "anomaly_drift": {
            "n_rows": anom_report.n_rows,
            "outlier_counts": anom_report.outlier_counts,
            "drift_ratio": anom_report.drift_ratio,
            "drift_triggered": anom_report.drift_triggered,
        },
        "cv_skills": demo_res["cv_skills"],
        "conformal_q_hat": demo_res["conformal_q_hat"],
        "eval_24h": {
            "quantile_gbdt": demo_res["eval_metrics"],
            "persistence_lag24": {"skill": pers_skill, "rmse": pers_rmse},
            "sequence_ridge_w24": {"skill": seq_skill, "rmse": seq_rmse},
        },
        "twin_mesh_summary": twin_summary,
    }
    (FIG_DIR / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
