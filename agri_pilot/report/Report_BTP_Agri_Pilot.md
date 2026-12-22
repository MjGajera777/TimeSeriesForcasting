# Solar-Powered IoT Energy Monitoring with AI-ML Forecasting Over Wireless Mesh: Rural Agriculture Pilot

> **Software-Only BTP Adaptation (`btp/solar-agri-forecasting`)**  
> **Project:** SELC-Funded Project · **Faculty Supervisor:** Prof. Rutu Parekh · **Institution:** DA-IICT  
> **Notice:** All telemetry, forecasts, and wireless mesh metrics in this document are **SYNTHETIC / PILOT PLACEHOLDER DATA** until real ESP32/LoRa field telemetry is plugged in.

---

## 1. Problem Statement & Rural Agriculture Pilot Framing
Off-grid rural agricultural installations rely on solar PV arrays, battery banks, and wireless sensor-actuator networks to automate irrigation while preventing deep battery discharge. This BTP adaptation transfers the core diagnostic, validation, and uncertainty-quantification patterns from the Applied Forecasting Methods (AFM) hedge-fund panel pipeline (`01_eda.ipynb`–`05_two-model-approach-with-time-based-k-fold.ipynb`) into a generic, hardware-independent package (`btp_agri_pilot/`):
- **Diagnostic-first stationarity gating:** Joint ADF + KPSS tests and $d=1$ differencing checks (`check_stationarity`).
- **Leakage-safe temporal validation:** Expanding-window `TimeBasedKFold` ($\max t_{\text{train}} < \min t_{\text{val}}$).
- **Non-recursive quantile + conformal intervals:** `LGBMQuantileForecaster` (LightGBM with `sklearn_gbr` fallback) + `SplitConformalCalibrator`.
- **Uncertainty-aware dispatch:** Lower-bound solar margin (`pred_p10_kw`) and battery SoC guards in `twin_mesh_sim.py`.

## 2. Data Schema & Exploratory Data Analysis
`simulate_rural_agri_telemetry()` generates 336 hourly observations (14 days) for `farm_gateway_01` with `irradiance_wm2`, `ambient_temp_c`, `soil_moisture_pct`, `battery_soc_pct`, `load_kw`, and `solar_kw`, plus 3 injected sensor spikes. Joint stationarity diagnostics on cleaned `solar_kw` yield $\text{ADF} = -4.9907$ ($p = 2.32 \times 10^{-5}$), $\text{KPSS} = 0.0128$ ($p = 0.100$, verdict: `stationary`), and first-differenced ADF $p = 1.41 \times 10^{-24}$.

![EDA Solar and Load Diurnal](../figures/01_eda_solar_load_diurnal.png)
![Stationarity and ACF](../figures/02_stationarity_acf_diagnostics.png)

## 3. Forecasting Pipeline
`build_horizon_features()` generates lags `(1, 2, 3, 24)`, rolling means/stds `(4, 24)`, first differences, and cyclical 24-hour encodings. `TimeBasedKFold(n_splits=3)` validates strictly into the future. On the 24-hour held-out window:
- **Persistence (Lag-24h):** `Skill = 0.9120`, `RMSE = 0.7097 kW`
- **SequenceHook (Ridge, W=24):** `Skill = 0.9954`, `RMSE = 0.1662 kW`
- **Quantile GBDT (`sklearn_gbr`):** `Skill = 0.9846`, `RMSE = 0.3020 kW`

![K-Fold CV and Baselines](../figures/04_kfold_cv_and_baselines.png)

## 4. Uncertainty Quantification & Anomaly Detection
`detect_outliers_and_drift()` uses diurnal hour-of-day MAD $|z| > 4.0$ residuals so midday solar peaks are not misclassified by night-time zeros. It flags all **2** injected solar spikes and **1** load spike, with volatility drift ratio `0.921` (below the `1.50` trigger). `SplitConformalCalibrator(alpha=0.20, clip_min=0.0)` produces 80% intervals with `PICP = 1.000` and `MPIW = 1.3944 kW`.

![Outlier and Drift Detection](../figures/03_outlier_drift_detection.png)
![Conformal Forecast Intervals](../figures/05_conformal_forecast_intervals.png)

## 5. Digital Twin & Wireless Mesh Simulation
`twin_mesh_sim.py` simulates 4 mesh nodes (`soil_node_north`, `soil_node_south`, `weather_station`, `pump_controller`) over 24 hours alongside a 12 kWh gateway battery twin:
- **Mesh Delivery Rate:** `94.79%` · **p95 Latency:** `92.8 ms` · **Min Node SoC:** `78.30%`
- **Pump Dispatch:** `9 / 24` hours · **Battery Guard Events:** `0` · **Final Gateway SoC:** `38.24%`

![Digital Twin and Mesh Simulation](../figures/06_digital_twin_mesh_sim.png)

## 6. Limitations & Next Steps
- **Software-only:** No physical ESP32/LoRa hardware or live field telemetry in this branch; all numbers are synthetic placeholders.
- **Next Steps:** Ingest ESP32/LoRa gateway CSV/MQTT telemetry, re-calibrate conformal intervals on real cloud-transient regimes, and install `lightgbm` + `torch` in the deployment environment.
