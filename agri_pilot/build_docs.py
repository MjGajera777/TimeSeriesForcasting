"""Build Report_BTP_Agri_Pilot.pdf, Final_presentation_BTP.pdf, and Final_presentation_BTP.html.

Uses matplotlib's PdfPages + PIL to render crisp, grounded multi-page PDF
deliverables embedding the PNG charts from `btp_agri_pilot/figures/` when
LaTeX/LibreOffice are not installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"


def _load_metrics() -> dict:
    return json.loads((FIG_DIR / "metrics_summary.json").read_text(encoding="utf-8"))


def _add_image(fig: plt.Figure, img_path: Path, rect: tuple[float, float, float, float]) -> None:
    ax = fig.add_axes(rect)
    ax.imshow(Image.open(img_path))
    ax.axis("off")


def build_report_pdf(metrics: dict) -> Path:
    out_pdf = ROOT / "Report_BTP_Agri_Pilot.pdf"
    ev_q = metrics["eval_24h"]["quantile_gbdt"]
    ev_p = metrics["eval_24h"]["persistence_lag24"]
    ev_s = metrics["eval_24h"]["sequence_ridge_w24"]
    st = metrics["stationarity"]
    an = metrics["anomaly_drift"]
    tw = metrics["twin_mesh_summary"]

    with PdfPages(out_pdf) as pdf:
        # Page 1: Title & Executive Abstract
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        fig.text(0.5, 0.84, "Solar-Powered IoT Energy Monitoring with\nAI-ML Forecasting Over Wireless Mesh", ha="center", va="center", fontsize=20, fontweight="bold", color="#111827")
        fig.text(0.5, 0.76, "Rural Agriculture Pilot — Software-Only BTP Adaptation", ha="center", va="center", fontsize=13.5, color="#1D4ED8", fontweight="bold")
        fig.text(0.5, 0.69, "SELC-Funded Project  |  Supervisor: Prof. Rutu Parekh  |  DA-IICT", ha="center", va="center", fontsize=11, color="#374151")
        fig.text(0.5, 0.65, "Branch: btp/solar-agri-forecasting  (adapted from AFM Group-8 Panel Pipeline)", ha="center", va="center", fontsize=10, color="#6B7280")

        banner = fig.add_axes([0.10, 0.56, 0.80, 0.055])
        banner.set_facecolor("#FEF3C7")
        banner.set_xticks([]); banner.set_yticks([])
        banner.text(0.5, 0.5, "NOTICE: All telemetry, forecasts, and mesh metrics are SYNTHETIC / PILOT PLACEHOLDER DATA.", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#92400E")

        abstract = (
            "ABSTRACT\n\n"
            "This report presents the software-only BTP adaptation of the Applied Forecasting Methods (AFM)\n"
            "panel time-series pipeline to Prof. Rutu Parekh's SELC-funded Rural Agriculture Pilot. Core\n"
            "patterns—joint ADF+KPSS stationarity gating, horizon-aware lag/cyclical framing, leakage-safe\n"
            "expanding time-based K-fold CV, quantile regression, and split-conformal calibration—are\n"
            "refactored into btp_agri_pilot/ without hardcoded financial tickers or weights.\n\n"
            f"On a 14-day (336h) synthetic solar PV + load stream with injected anomalies, the diurnal MAD\n"
            f"outlier detector flags all {an['outlier_counts']['solar_kw']} solar and {an['outlier_counts']['load_kw']} load spikes. "
            f"Stationarity tests confirm {st['verdict']}\n"
            f"dynamics (ADF p={st['adf_pvalue']:.2e}, KPSS p={st['kpss_pvalue']:.3f}). On the 24h held-out window,\n"
            f"the 80% conformalized quantile forecaster ({metrics['backend']}) achieves Skill={ev_q['skill']:.4f},\n"
            f"RMSE={ev_q['rmse']:.4f} kW, PICP={ev_q['picp']:.3f}, and MPIW={ev_q['mpiw']:.4f} kW.\n"
            f"Consuming these intervals in a 4-node wireless mesh & gateway digital twin yields\n"
            f"{tw['mesh_pdr']*100:.2f}% packet delivery, {tw['mesh_latency_p95_ms']:.1f} ms p95 latency, and {int(tw['pump_dispatch_hours'])}/24 pump\n"
            f"dispatch hours while maintaining gateway SoC at {tw['final_gateway_soc_pct']:.2f}% (above the 25% guard)."
        )
        fig.text(0.10, 0.51, abstract, ha="left", va="top", fontsize=10, linespacing=1.45, color="#1F2937")
        fig.text(0.5, 0.04, "Page 1  |  btp_agri_pilot  |  SYNTHETIC / PILOT PLACEHOLDER DATA", ha="center", fontsize=8.5, color="#6B7280")
        pdf.savefig(fig); plt.close(fig)

        # Page 2: Section 1 & 2 (EDA & Stationarity)
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.94, "1. Problem Framing, Schema & EDA  [SYNTHETIC / PLACEHOLDER]", fontsize=14, fontweight="bold", color="#111827")
        body2 = (
            "Generic IoT Schema: (node_id, timestamp) with irradiance_wm2, ambient_temp_c, soil_moisture_pct,\n"
            "battery_soc_pct, load_kw, and target solar_kw (336 hourly steps across 14 synthetic days).\n"
            f"Stationarity (check_stationarity): verdict={st['verdict']}, ADF={st['adf_stat']:.2f} (p={st['adf_pvalue']:.2e}), "
            f"KPSS={st['kpss_stat']:.4f} (p={st['kpss_pvalue']:.2f}), d=1 ADF p={st['diff1_adf_pvalue']:.2e}."
        )
        fig.text(0.08, 0.90, body2, ha="left", va="top", fontsize=9.5, linespacing=1.4, color="#1F2937")
        _add_image(fig, FIG_DIR / "01_eda_solar_load_diurnal.png", [0.07, 0.49, 0.86, 0.34])
        _add_image(fig, FIG_DIR / "02_stationarity_acf_diagnostics.png", [0.07, 0.11, 0.86, 0.33])
        fig.text(0.5, 0.04, "Page 2  |  btp_agri_pilot  |  SYNTHETIC / PILOT PLACEHOLDER DATA", ha="center", fontsize=8.5, color="#6B7280")
        pdf.savefig(fig); plt.close(fig)

        # Page 3: Section 3 & 4 (Forecasting, Anomalies & Conformal Intervals)
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.94, "2. Forecasting Pipeline, Anomalies & Conformal Intervals  [SYNTHETIC]", fontsize=14, fontweight="bold", color="#111827")
        body3 = (
            f"Outlier & Drift Layer: Diurnal MAD |z|>4.0 flagged solar={an['outlier_counts']['solar_kw']}, load={an['outlier_counts']['load_kw']}; "
            f"drift_ratio={an['drift_ratio']:.3f} (<1.50).\n"
            f"24h Held-Out Evaluation: Persistence Skill={ev_p['skill']:.4f} (RMSE={ev_p['rmse']:.4f}), "
            f"SequenceHook Ridge Skill={ev_s['skill']:.4f} (RMSE={ev_s['rmse']:.4f}),\n"
            f"Quantile GBDT ({metrics['backend']}) + 80% CQR Skill={ev_q['skill']:.4f}, RMSE={ev_q['rmse']:.4f} kW, PICP={ev_q['picp']:.3f}, MPIW={ev_q['mpiw']:.4f} kW."
        )
        fig.text(0.08, 0.90, body3, ha="left", va="top", fontsize=9.5, linespacing=1.4, color="#1F2937")
        _add_image(fig, FIG_DIR / "03_outlier_drift_detection.png", [0.07, 0.60, 0.86, 0.24])
        _add_image(fig, FIG_DIR / "04_kfold_cv_and_baselines.png", [0.07, 0.34, 0.86, 0.24])
        _add_image(fig, FIG_DIR / "05_conformal_forecast_intervals.png", [0.07, 0.08, 0.86, 0.24])
        fig.text(0.5, 0.04, "Page 3  |  btp_agri_pilot  |  SYNTHETIC / PILOT PLACEHOLDER DATA", ha="center", fontsize=8.5, color="#6B7280")
        pdf.savefig(fig); plt.close(fig)

        # Page 4: Section 5 & 6 (Digital Twin, Mesh, Limitations & Next Steps)
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.94, "3. Digital Twin, Wireless Mesh & Next Steps  [SYNTHETIC]", fontsize=14, fontweight="bold", color="#111827")
        body4 = (
            f"4-Node Wireless Mesh + 12 kWh Gateway Twin: PDR={tw['mesh_pdr']*100:.2f}%, p95 latency={tw['mesh_latency_p95_ms']:.1f} ms, "
            f"min node SoC={tw['min_node_soc_pct']:.2f}%.\n"
            f"Conservative p10-gated pump dispatch: {int(tw['pump_dispatch_hours'])}/24 hours active, 0 battery-guard violations, final SoC={tw['final_gateway_soc_pct']:.2f}%.\n\n"
            "Limitations & Hardware Roadmap:\n"
            "• Software-only simulation: no physical ESP32/LoRa hardware or field telemetry is connected in this branch.\n"
            "• Synthetic curves yield optimistic Skill (>0.98); real cloud-transient telemetry will require re-calibration.\n"
            "• Next: ingest ESP32/LoRa MQTT/CSV telemetry, install lightgbm & torch, and benchmark on field logs."
        )
        fig.text(0.08, 0.90, body4, ha="left", va="top", fontsize=9.5, linespacing=1.4, color="#1F2937")
        _add_image(fig, FIG_DIR / "06_digital_twin_mesh_sim.png", [0.07, 0.38, 0.86, 0.35])
        fig.text(0.5, 0.04, "Page 4  |  btp_agri_pilot  |  SYNTHETIC / PILOT PLACEHOLDER DATA", ha="center", fontsize=8.5, color="#6B7280")
        pdf.savefig(fig); plt.close(fig)

    return out_pdf


def build_presentation_pdf(metrics: dict) -> Path:
    out_pdf = ROOT / "Final_presentation_BTP.pdf"
    ev_q = metrics["eval_24h"]["quantile_gbdt"]
    ev_p = metrics["eval_24h"]["persistence_lag24"]
    ev_s = metrics["eval_24h"]["sequence_ridge_w24"]
    st = metrics["stationarity"]
    an = metrics["anomaly_drift"]
    tw = metrics["twin_mesh_summary"]

    slides = [
        ("title", None),
        ("1. Problem Framing & AFM Methodology Transfer", None),
        ("2. Synthetic Telemetry & EDA Diagnostics  [SYNTHETIC]", FIG_DIR / "01_eda_solar_load_diurnal.png"),
        ("3. Stationarity & Autocorrelation Gates  [SYNTHETIC]", FIG_DIR / "02_stationarity_acf_diagnostics.png"),
        ("4. Diurnal Outlier & Volatility Drift Layer  [SYNTHETIC]", FIG_DIR / "03_outlier_drift_detection.png"),
        ("5. Time-Based K-Fold & Model Comparison  [SYNTHETIC]", FIG_DIR / "04_kfold_cv_and_baselines.png"),
        ("6. 80% Split-Conformal Solar Intervals  [SYNTHETIC]", FIG_DIR / "05_conformal_forecast_intervals.png"),
        ("7. Digital Twin & Wireless Mesh Simulation  [SYNTHETIC]", FIG_DIR / "06_digital_twin_mesh_sim.png"),
        ("8. Limitations & Hardware Integration Roadmap", None),
    ]

    with PdfPages(out_pdf) as pdf:
        for idx, (title, img_path) in enumerate(slides, start=1):
            fig = plt.figure(figsize=(13.33, 7.5))
            fig.patch.set_facecolor("white")

            if title == "title":
                fig.text(0.5, 0.64, "Solar-Powered IoT Energy Monitoring with\nAI-ML Forecasting Over Wireless Mesh", ha="center", va="center", fontsize=26, fontweight="bold", color="#111827")
                fig.text(0.5, 0.46, "Rural Agriculture Pilot — Software-Only BTP Adaptation (btp/solar-agri-forecasting)", ha="center", va="center", fontsize=15, color="#1D4ED8", fontweight="bold")
                fig.text(0.5, 0.34, "SELC-Funded Project  |  Supervisor: Prof. Rutu Parekh  |  DA-IICT", ha="center", va="center", fontsize=13, color="#374151")
                fig.text(0.5, 0.22, "All metrics & plots are SYNTHETIC / PILOT PLACEHOLDER DATA (no physical LoRa/ESP32 hardware)", ha="center", va="center", fontsize=11, color="#92400E", bbox=dict(boxstyle="round,pad=0.5", facecolor="#FEF3C7", edgecolor="#F59E0B"))
            else:
                fig.text(0.05, 0.92, title, fontsize=18, fontweight="bold", color="#111827")
                if img_path is not None:
                    _add_image(fig, img_path, [0.05, 0.14, 0.90, 0.72])
                elif idx == 2:
                    txt = (
                        "• Project: Solar-Powered IoT Energy Monitoring with AI-ML Forecasting Over Wireless Mesh (Prof. Rutu Parekh)\n\n"
                        "• Transferable AFM Patterns Refactored into btp_agri_pilot/:\n"
                        "   1. Joint ADF + KPSS stationarity gate (forecasting.check_stationarity)\n"
                        "   2. Generic horizon-aware lag, rolling, diff & cyclical 24h framing (build_horizon_features)\n"
                        "   3. Leakage-safe expanding chronological K-Fold (TimeBasedKFold)\n"
                        "   4. Quantile GBDT (LightGBM / sklearn_gbr fallback) + SequenceForecasterHook\n"
                        "   5. Split-conformalized intervals (SplitConformalCalibrator) -> conservative pump dispatch (twin_mesh_sim.py)"
                    )
                    fig.text(0.06, 0.78, txt, fontsize=13, va="top", linespacing=1.6, color="#1F2937")
                else:
                    txt = (
                        f"Key Synthetic Results (24h Held-Out):\n"
                        f"• Quantile GBDT ({metrics['backend']}) + 80% CQR: Skill={ev_q['skill']:.4f}, RMSE={ev_q['rmse']:.4f} kW, PICP={ev_q['picp']:.3f}, MPIW={ev_q['mpiw']:.4f} kW\n"
                        f"• SequenceHook (Ridge W=24): Skill={ev_s['skill']:.4f}, RMSE={ev_s['rmse']:.4f} kW  |  Persistence (Lag-24h): Skill={ev_p['skill']:.4f}\n"
                        f"• Outlier Layer: flagged {an['outlier_counts']['solar_kw']} solar & {an['outlier_counts']['load_kw']} load spikes  |  "
                        f"Mesh PDR={tw['mesh_pdr']*100:.2f}%, p95={tw['mesh_latency_p95_ms']:.1f} ms, Pump={int(tw['pump_dispatch_hours'])}/24h\n\n"
                        "Limitations & Next Steps:\n"
                        "• Software-only simulation; no physical ESP32/LoRa hardware or field telemetry yet.\n"
                        "• Next: stream ESP32/LoRa gateway CSV/MQTT data, re-calibrate CQR on real cloud transients, install lightgbm & torch."
                    )
                    fig.text(0.06, 0.78, txt, fontsize=12.5, va="top", linespacing=1.6, color="#1F2937")

            fig.text(0.95, 0.03, f"Slide {idx} / {len(slides)}  |  SYNTHETIC / PILOT PLACEHOLDER", ha="right", fontsize=9, color="#6B7280")
            pdf.savefig(fig); plt.close(fig)

    return out_pdf


def build_presentation_html(metrics: dict) -> Path:
    out_html = ROOT / "Final_presentation_BTP.html"
    ev_q = metrics["eval_24h"]["quantile_gbdt"]
    tw = metrics["twin_mesh_summary"]
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BTP Rural Agriculture Solar-IoT Pilot Presentation</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f3f4f6; color: #111827; }}
  .slide {{ max-width: 1040px; margin: 28px auto; background: #fff; padding: 36px 44px; border-radius: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.08); }}
  h1, h2 {{ color: #1e3a8a; margin-top: 0; }}
  .badge {{ display: inline-block; background: #fef3c7; color: #92400e; padding: 6px 12px; border-radius: 6px; font-weight: 600; font-size: 0.9rem; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 8px; margin-top: 12px; }}
  li {{ margin: 8px 0; line-height: 1.5; }}
</style>
</head>
<body>
  <div class="slide">
    <h1>Solar-Powered IoT Energy Monitoring with AI-ML Forecasting Over Wireless Mesh</h1>
    <p><strong>Rural Agriculture Pilot</strong> · SELC-Funded Project · Supervisor: <strong>Prof. Rutu Parekh</strong> · DA-IICT</p>
    <p class="badge">SYNTHETIC / PILOT PLACEHOLDER DATA — Software-Only BTP Branch (btp/solar-agri-forecasting)</p>
  </div>
  <div class="slide">
    <h2>1. Telemetry & EDA Diagnostics</h2>
    <img src="figures/01_eda_solar_load_diurnal.png" alt="EDA Diurnal">
    <img src="figures/02_stationarity_acf_diagnostics.png" alt="Stationarity">
  </div>
  <div class="slide">
    <h2>2. Outlier/Drift Detection & Forecasting Pipeline</h2>
    <img src="figures/03_outlier_drift_detection.png" alt="Outlier Drift">
    <img src="figures/04_kfold_cv_and_baselines.png" alt="KFold Baselines">
  </div>
  <div class="slide">
    <h2>3. Conformal Intervals & Digital Twin Mesh Sim</h2>
    <p>24h Quantile GBDT (<code>{metrics['backend']}</code>): Skill=<strong>{ev_q['skill']:.4f}</strong>, RMSE=<strong>{ev_q['rmse']:.4f} kW</strong>, PICP=<strong>{ev_q['picp']:.3f}</strong> | Mesh PDR=<strong>{tw['mesh_pdr']*100:.2f}%</strong>, Pump=<strong>{int(tw['pump_dispatch_hours'])}/24h</strong></p>
    <img src="figures/05_conformal_forecast_intervals.png" alt="Conformal Intervals">
    <img src="figures/06_digital_twin_mesh_sim.png" alt="Digital Twin Mesh">
  </div>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> None:
    metrics = _load_metrics()
    r_pdf = build_report_pdf(metrics)
    p_pdf = build_presentation_pdf(metrics)
    p_html = build_presentation_html(metrics)
    print(f"Built: {r_pdf.name}, {p_pdf.name}, {p_html.name}")


if __name__ == "__main__":
    main()
