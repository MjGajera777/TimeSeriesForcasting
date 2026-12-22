# 📈 Hedge Fund — Panel Time-Series Forecasting

> **Applied Forecasting Methods (Group 8) · DA-IICT**  
> A diagnostic-driven, end-to-end panel time-series forecasting study on anonymised hedge-fund data—bridging classical statistical diagnostics, deep sequence models, split-conformal LightGBM quantile intervals, and a two-model time-based K-fold architecture under an asymmetrically weighted skill metric.

**Course Instructor:** Prof. Pritam Anand · **Institution:** Dhirubhai Ambani Institute of Information and Communication Technology (DA-IICT)  
**Team:** Kaushal Nandaniya (`202303036`) · Jeetrajsinh Gohil (`202303017`) · Dhyey Patel (`202301415`) · Manthan Gajera (`202301488`)

**Primary Deliverables:** [`Report.pdf`](Report.pdf) (LaTeX source in [`report/main.tex`](report/main.tex)) · [`Mid_presentation.pdf`](Mid_presentation.pdf) · [`Final_presentation.pdf`](Final_presentation.pdf)

> **Branch Delta (`btp/solar-agri-forecasting`):** This branch keeps `main`'s hedge fund notebooks, `Report.pdf`, and `report/sections/*.tex` intact, and adds a modular, software-only BTP adaptation under [`btp_agri_pilot/`](btp_agri_pilot/README.md) for Prof. Rutu Parekh's SELC-funded rural agriculture solar-IoT project. Run `python -m btp_agri_pilot.agri_pilot_demo` and `python -m btp_agri_pilot.twin_mesh_sim` for synthetic/placeholder demos.

---

## Table of Contents

1. [Project Overview & Problem Framing](#1-project-overview--problem-framing)
2. [Repository Architecture & Pipeline Flow](#2-repository-architecture--pipeline-flow)
3. [Methodological Bridges: Why Each Stage Exists](#3-methodological-bridges-why-each-stage-exists)
4. [Results, Diagnostics & Artifacts Map](#4-results-diagnostics--artifacts-map)
5. [Decision Rules, Limitations & Reproducibility](#5-decision-rules-limitations--reproducibility)
6. [Transferable Software & ML Value](#6-transferable-software--ml-value)
7. [References](#7-references)

---

## 1. Project Overview & Problem Framing

Quantitative hedge-fund forecasting requires predicting thousands of heterogeneous financial instruments simultaneously under severe heavy-tailed noise, short per-series histories, and extreme economic weight concentration. This project investigates the [Kaggle Hedge Fund Time-Series Forecasting](https://www.kaggle.com/competitions/ts-forecasting) panel (`train.parquet` + `test.parquet`, ~1 GB total), where all identifiers and 86 covariates are anonymised—forcing every modelling claim to rest on statistical diagnostics rather than domain priors.

### 1.1 Panel Schema & Data Characteristics

Each row is uniquely indexed by `(code, sub_code, sub_category, horizon, ts_index)`, where the 4-tuple $s \equiv (\mathtt{code}, \mathtt{sub\_code}, \mathtt{sub\_category}, \mathtt{horizon})$ defines a distinct time series and `ts_index` is the integer time axis (`01_problem_statement.tex`, `02_targets_and_series.tex`, `04_eda.tex`):

| Property | Value |
|---|---|
| **Training rows** | 5,337,414 (`ts_index` $\in [1, 3601]$) |
| **Test rows** | 1,447,107 (`ts_index` $\in [3602, 4376]$, strict temporal suffix) |
| **Distinct series ($s$)** | 36,923 in train (1,930 / ~5% cross `ts_index = 2880` with $\ge 120$ train rows) |
| **Categorical hierarchy** | 23 `code`s · 180 `sub_code`s in train (47 in test) · 5 `sub_category` levels |
| **Horizons ($H$)** | 4 lookahead horizons: $H \in \{1, 3, 10, 25\}$ |
| **Covariates & missingness** | 86 anonymised features (`feature_*`); 48 have missing values, max missing rate $\approx 12.5\%$ |
| **Target distribution ($y_{\text{target}}$)** | Median $-0.0006$, IQR $\approx \pm 0.05$, 1%/99% quantiles $-82.8$ / $+62.9$, full range $\approx [-2202, +2314]$ |

### 1.2 Horizon Coupling & Extreme Weight Concentration

Three structural findings from EDA (`02_targets_and_series.tex`, `04_eda.tex`, `08_two_model_kfold.tex`) govern the entire modelling strategy:

1. **Multi-horizon cumulation:** For $\approx 1.21$ million `(code, sub_code, sub_category, ts_index)` tuples, all four horizons appear simultaneously. Higher-horizon targets approximate rolling cumulative sums of the $H=1$ process ($y^{H_k}_t \approx \sum_{i=0}^{k-1} y^{H_1}_{t+i}$), with median Pearson correlations of **$0.96$** ($H=3$), **$0.94$** ($H=10$), and **$0.91$** ($H=25$) on a 500-triple stratified sample. Target standard deviation scales by **$\approx 4.5\times$** from $H=1$ ($\approx 11.7$) to $H=25$ ($\approx 52.8$).
2. **Row-level weight skew:** Row weights range from a median of $1,699$ to a maximum of $1.39 \times 10^{13}$ (occurring at $H=3$). The **top 1% of rows carry 64.2%** of total weight, the **top 5% carry 92.6%**, and the **top 10% carry 98.3%**.
3. **Horizon & code weight dominance:** $H=3$ carries **37.4%** of total panel weight (**43.6%** of top-1% weight mass), ahead of $H=1$ (25.4%), $H=25$ (16.8%), and $H=10$ (14.3%). At the instrument level, just **three codes** (`83EG83KQ`, `SJZP0OVU`, `MLAAMU3K`) account for **97.8%** of total panel weight, while the remaining 20 codes (~90% of rows) account for only **2.2%**.

### 1.3 Evaluation Metric: Weighted Skill Score

All models are evaluated using the competition's sample-weighted skill score (`03_skill_score.tex`):

$$\text{score}(\mathbf{y}, \hat{\mathbf{y}}; \mathbf{w}) = \sqrt{1 - \mathrm{clip}_{[0,1]}\!\left( \frac{\sum_{i} w_i (y_i - \hat{y}_i)^2}{\sum_{i} w_i y_i^2} \right)}$$

- **$\text{Skill} = 1.0$:** Perfect predictions on all weighted rows.
- **$\text{Skill} = 0.0$:** No better than the trivial all-zero baseline ($\hat{y}_i = 0$).
- **$\text{Skill} \approx 0.5$:** ~75% of weighted target energy remains unexplained.
- **$\text{Skill} \approx 0.95$:** Only ~10% of weighted target energy unexplained.

Because unweighted RMSE treats every row equally, a model that improves average accuracy at the expense of a small error on high-weight rows will lose under the official metric. Consequently, sample weights and regime separation are built directly into training and validation.

### 1.4 Canonical Splits & Four Representative Stress-Test Series

To prevent temporal leakage, the panel uses a canonical chronological partition (`ts_index <= 2880` Train, `2880 < ts_index <= 3240` Meta, `3240 < ts_index <= 3601` Holdout, `ts_index >= 3602` Test) and a per-series **adaptive 80/20 chronological split** where fixed cutoffs leave insufficient history. Per-series benchmarks evaluate four representative series spanning distinct stress regimes (`04_eda.tex`, `05_classical.tex`):

| Label | Series Key (`code / sub_code / sub_category`) | Horizon | Length | Target Std | Stress Dimension |
|---|---|---:|---:|---:|---|
| **Longest History** | `X9BZ68VQ / OYJGNSQK / DPPUO5X2` | `H=1` | 212 | $2.6416$ | Long context, weak autocorrelation |
| **Highest Total Weight** | `SJZP0OVU / OYJGNSQK / NQ58FVQM` | `H=25` | 156 | $0.0004$ | Total weight $4.35 \times 10^{10}$; metric-critical |
| **Most Volatile** | `W4S29LF4 / KL66VIS3 / PHHHVYZI` | `H=25` | 162 | $296.76$ | Extreme variance, cyclical/short-lag dynamics |
| **Most Stable** | `SJZP0OVU / OYJGNSQK / NQ58FVQM` | `H=1` | 170 | $0.0001$ | Near-flat target; numerical noise floor |

---

## 2. Repository Architecture & Pipeline Flow

The codebase progresses from panel-wide statistical diagnostics to per-series baselines, probabilistic uncertainty quantification, and a full-panel two-model K-fold ensemble.

```mermaid
flowchart TD
    RAW[("Kaggle Panel<br/>train.parquet & test.parquet<br/>5.34M train / 1.45M test rows")] --> EDA["01_eda.ipynb<br/>(04_eda.tex)<br/>ADF/KPSS, ACF/PACF, STL, Periodogram,<br/>Missingness, Weight & Horizon Coupling"]

    EDA -->|"d=1 differencing (98.5% stationary)<br/>Short lags (1-3), no strong seasonality"| CLASSICAL["02_classical_models.ipynb<br/>(05_classical.tex)<br/>SES, Holt, Rolling Mean, AR/MA/ARMA,<br/>ARIMA(p,1,q), SARIMA (Fixed & Adaptive 80/20)"]

    EDA -->|"4.5x H1->H25 scale shift<br/>Weak individual feature corr (<0.10)"| AF["03_af.ipynb<br/>Adaptive Split & Feature/Horizon Prep"]

    CLASSICAL -->|"Identifies headroom on<br/>HTW (0.4667) & MV (0.8277)"| DEEP["03_deep_sequence_models.ipynb<br/>(06_deep_sequence_models.tex)<br/>Univariate RNN, GRU, LSTM (L=24, h=32)<br/>Recursive multi-step forecasting"]

    DEEP -->|"Recursive compounding bottleneck<br/>on long horizons (HTW)"| QUANT["04_quantile_regression.ipynb<br/>(07_global_lgbm.tex & 075_quantile_conformal.tex)<br/>LightGBM Quantile + Split Conformal Calibration<br/>Rolling 70/20/20 Backtest -> 80% Intervals"]

    AF --> TWOMODEL["05_two-model-approach-with-time-based-k-fold.ipynb<br/>two-model-approach-with-time-based-k-fold.ipynb<br/>(08_two_model_kfold.tex)<br/>148 Features · Precision (Huber) vs Range (MSE)<br/>3-Fold Expanding Time-Based K-Fold × 3 Seeds"]

    QUANT -->|"Calibrated Intervals (wPICP, σ_i)"| ACTIONS["10_actions.tex<br/>Position Sizing π_i = K · ŷ^(0.5) / σ_i²<br/>Risk Caps & Live Monitoring"]
    TWOMODEL -->|"Full-Panel Point Forecasts<br/>(1,447,107 test rows)"| ACTIONS
```

### Notebook & LaTeX Chapter Mapping

| Stage | Notebook(s) | Report Section(s) | Primary Role |
|---|---|---|---|
| **Problem & Metric** | — | `01_problem_statement.tex`, `02_targets_and_series.tex`, `03_skill_score.tex` | Schema, cumulation hypothesis, canonical splits, weighted skill score |
| **Diagnostics (EDA)** | [`01_eda.ipynb`](01_eda.ipynb) | `04_eda.tex` | Missingness, weight/horizon skew, ADF+KPSS, rolling stats, ACF/PACF, STL, periodogram, feature audit |
| **Classical Baselines** | [`02_classical_models.ipynb`](02_classical_models.ipynb) | `05_classical.tex` | Smoothing & Box–Jenkins family benchmarks under fixed (`ts_index=2880`) and adaptive 80/20 splits |
| **Adaptive & Feature Prep** | [`03_af.ipynb`](03_af.ipynb) | `07_global_lgbm.tex` | Adaptive split mechanics and LightGBM horizon-aware setup |
| **Deep Sequence Models** | [`03_deep_sequence_models.ipynb`](03_deep_sequence_models.ipynb) | `06_deep_sequence_models.tex` | Univariate PyTorch RNN, GRU, LSTM (hidden size 32, window 24) with per-step skill decay diagnostics |
| **Probabilistic Intervals** | [`04_quantile_regression.ipynb`](04_quantile_regression.ipynb) | `07_global_lgbm.tex`, `075_quantile_conformal.tex` | LightGBM `objective="quantile"` + split conformal calibration under rolling chronological backtests |
| **Full-Panel Two-Model** | [`05_two-model-approach-with-time-based-k-fold.ipynb`](05_two-model-approach-with-time-based-k-fold.ipynb), [`two-model-approach-with-time-based-k-fold.ipynb`](two-model-approach-with-time-based-k-fold.ipynb) | `08_two_model_kfold.tex` | 148-feature global LightGBM split into Precision (top-3 codes, Huber $\delta=0.01$) & Range (20 codes, MSE) across 3 expanding folds × 3 seeds |
| **Synthesis & Deployment** | — | `09_analysis_numerical_results.tex`, `10_actions.tex`, `11_future_work.tex` | Cross-method synthesis, Kelly-style position sizing, risk controls, limitations & future work |

---

## 3. Methodological Bridges: Why Each Stage Exists

Rather than treating model families as disconnected experiments, each stage in this repository directly resolves a failure mode or structural property uncovered by the preceding stage:

1. **From EDA Diagnostics to Differencing & Lag Design:**
   - **Stationarity:** On 200 sampled eligible series, ADF alone rejects unit roots in **70.5%** of series, while a joint ADF + KPSS verdict classifies **64.0%** stationary, **29.5%** inconclusive, and **6.5%** unit root. Applying first differencing ($d=1$) raises the ADF stationary share from **70.5% to 98.5%** and flattens 24-step rolling means/variances around zero. This directly motivates `ARIMA(*, 1, *)` in `02_classical_models.ipynb` and first-differenced features in `05_two-model-approach-with-time-based-k-fold.ipynb`.
   - **Seasonality & Lags:** Anchor and panel-level ACF/PACF plots show rapid decay beyond lags 1–3, and STL decomposition (with ACF-selected period $p=8$ on the Most Stable series) plus periodogram inspection reveal no genuine periodic peaks. Consequently, seasonal models (SARIMA) are deprioritized in favor of short-lag features (`1, 3, 5, 10, 25`).
   - **Split Feasibility:** Under the canonical fixed cutoff (`ts_index <= 2880`), Highest Total Weight and Most Stable have only **7 training points**, making AR/MA/ARMA/ARIMA inestimable. Moving to an **adaptive 80/20 chronological split** preserves strict causality while expanding training windows to 124–169 rows, flipping the winning classical family on 3 of 4 series.

2. **From Recursive Deep Point Forecasts to Non-Recursive Quantile + Conformal Intervals:**
   - Univariate RNN/GRU/LSTM models lift skill on the two informative series (e.g., Highest Total Weight rises from classical `0.4667` to LSTM `0.6264`), but per-step skill diagnostics show **recursive error compounding** across long validation windows.
   - Switching to one-step, feature-informed **LightGBM quantile regression** (`objective="quantile"`) avoids feeding predictions back as inputs, lifting Highest Total Weight median skill to **`0.865`**.
   - Because extreme weights ($1.39 \times 10^{13}$) make unquantified point errors catastrophic, `04_quantile_regression.ipynb` and `075_quantile_conformal.tex` pair the median forecast with **80% prediction intervals** (`wPICP` $0.762$–$0.862$ in `07_global_lgbm.tex`; $0.60$–$0.82$ under split conformal post-calibration in `075_quantile_conformal.tex`). Interval width directly parameterizes position-sizing variance $\sigma_i$ in `10_actions.tex`.

3. **From Per-Series Models to Leakage-Safe Two-Model Time-Based K-Fold:**
   - Per-series models cannot exploit cross-sectional structure across 36,923 series, and a single global LightGBM with raw sample weights struggles to balance the **3 codes carrying 97.8% of weight** against the **20 codes carrying 2.2% of weight (~90% of rows)**.
   - The Two-Model architecture decouples these regimes: a **Precision model** (Huber loss, $\delta=0.01$, up to 5,000 trees, 100 leaves) trained exclusively on `{83EG83KQ, SJZP0OVU, MLAAMU3K}` for $H \in \{3, 10\}$, and a heavily regularized **Range model** (MSE/RMSE, up to 4,200 trees, 80 leaves, L2=10.0) on the remaining codes (with combined Range-style models for $H \in \{1, 25\}$).
   - **Why Expanding Time-Based K-Fold:** Random K-fold would leak future `ts_index` states into past predictions. Instead, 3 expanding chronological folds (`<=2800 -> 2801–3100`, `<=3100 -> 3101–3350`, `<=3350 -> 3351–3601`) strictly enforce `train_ts < val_ts`, expose regime drift (Fold 2 is consistently the hardest window across all horizons), and average **3 folds $\times$ 3 seeds** (90 boosters total across all 4 horizons) to stabilize test predictions.

---

## 4. Results, Diagnostics & Artifacts Map

> All metrics below are taken directly from [`report/sections/`](report/sections) and [`Report.pdf`](Report.pdf). Unprinted or unreported metrics are marked `[TBD]`.

### 4.1 Per-Series Cross-Method Comparison (Weighted Skill Score)

From `05_classical.tex`, `06_deep_sequence_models.tex`, `07_global_lgbm.tex`, and `09_analysis_numerical_results.tex`:

| Representative Series | Classical (Fixed `ts=2880`) | Classical (Adaptive 80/20) | Deep Sequence (Adaptive 80/20) | LightGBM Quantile Median (Rolling Backtest) |
|---|---|---|---|---|
| **Longest History** (`H=1`) | ARMA(1,3): `0.0000` | SARIMA: `0.0617` | GRU: `0.0686` | `0.000` |
| **Highest Total Weight** (`H=25`) | SES: `0.0000` *(7 train pts)* | ARIMA(1,1,1): `0.4667` | LSTM: `0.6264` | **`0.865`** *(via `naive_lag1` median)* |
| **Most Volatile** (`H=25`) | ARIMA(1,1,1): `0.8412` | AR(1): `0.8277` | RNN: **`0.9235`** *(GRU: `0.9234`)* | `0.859` *(summary)* / `0.959` *(panel caption)* |
| **Most Stable** (`H=1`) | SES: `0.0000` *(7 train pts)* | AR(1): `0.0000` | All: `0.0000` | `0.000` |

*Note on Most Volatile Quantile Median:* `09_analysis_numerical_results.tex` (Table 1) reports `0.859` alongside `0.959` in `07_global_lgbm.tex` (`quantile_most_volatile_plot` caption); `075_quantile_conformal.tex` reports `0.83 [0.76, 0.89]` for LightGBM median under the stitched split-conformal protocol.

### 4.2 Probabilistic Interval Calibration & Coverage (Nominal 80% Target)

Two complementary evaluations are documented in the report:

1. **Rolling 70/20/20 Quantile Backtest (`07_global_lgbm.tex`, `09_analysis_numerical_results.tex`):**
   - **Longest History** (`lgb_conformal`, `q02-q95`, 5 folds): `wPICP = 0.862`, `PICP = 0.860`, `wMPIW = 6.437`
   - **Highest Total Weight** (`naive_lag1`, `q05-q90`, 2 folds): `wPICP = 0.792`, `PICP = 0.800`, `wMPIW = 0.0005282`
   - **Most Volatile** (`naive_lag1`, `q10-q95`, 5 folds in summary / 3 folds in caption): `wPICP = 0.774`, `PICP = 0.767`, `wMPIW = 192.1` (summary) / `159.1` (caption)
   - **Most Stable** (`lgb_conformal`, `q10-q90`, 3 folds): `wPICP = 0.762`, `PICP = 0.767`, `wMPIW = 0.0003690`

2. **Coverage-First Split Conformal Calibration (`075_quantile_conformal.tex`, 500-resample 95% CIs):**
   - **Highest Total Weight** (`lgb_conformal`, $n_{\text{val}}=40$): `wPICP = 0.60 [0.45, 0.74]`, Median Skill = `0.61 [0.48, 0.71]`
   - **Longest History** (`lgb_conformal`, $n_{\text{val}}=100$): `wPICP = 0.82 [0.74, 0.89]`, Median Skill = `0.09 [0.00, 0.35]`
   - **Most Stable** (`lgb_conformal`, $n_{\text{val}}=40$): `wPICP = 0.82 [0.70, 0.93]`, Median Skill = `0.04 [0.00, 0.32]`
   - **Most Volatile** (`lgb_conformal`, $n_{\text{val}}=40$): `wPICP = 0.72 [0.59, 0.86]`, Median Skill = `0.83 [0.76, 0.89]`

### 4.3 Full-Panel Two-Model + Time-Based K-Fold Results (`08_two_model_kfold.tex`)

| Horizon | Strategy | Fold 1 (`2801–3100`) | Fold 2 (`3101–3350`) | Fold 3 (`3351–3601`) | 3-Fold Average |
|---|---|---:|---:|---:|---:|
| **H=1** | Combined K-fold | `0.05880` | `0.04485` | `0.05631` | `0.05332` |
| **H=3** | Two-model K-fold | `0.09971` | `0.04919` | `0.12139` | `0.09009` |
| **H=10** | Two-model K-fold | `0.16516` | `0.11252` | `0.15416` | `0.14395` |
| **H=25** | Combined K-fold | `0.19860` | `0.19635` | `0.18090` | `0.19195` |
| **Panel Mean** | — | — | — | — | **`0.11983`** |

- **Held-out Test Score:** The prior single-split two-model baseline scored **`0.2633`** on the held-out test set; the K-fold + 3-seed submission (`1,447,107` predictions) is reported as the strongest test-set score in the project (above `0.26`; exact Kaggle leaderboard number: `[TBD]`).

### 4.4 Key Figures & Project Artifacts Map

| Category | Key Figures in [`report/figures/`](report/figures/) | What They Diagnose |
|---|---|---|
| **EDA & Stationarity** | [`00_adf_results.png`](report/figures/00_adf_results.png), [`00_adf_kpss_joint.png`](report/figures/00_adf_kpss_joint.png), [`00_first_differencing_share.png`](report/figures/00_first_differencing_share.png), [`00_weight_by_horizon.png`](report/figures/00_weight_by_horizon.png), [`00_cumulation_hypothesis.png`](report/figures/00_cumulation_hypothesis.png) | Unit-root vs. stationary breakdown (70.5% $\to$ 98.5% post-$d=1$), H3 weight dominance (37.4%), and multi-horizon cumulation |
| **Classical & Deep** | [`019_per_series_skill_bars.jpg`](report/figures/019_per_series_skill_bars.jpg), [`0121_family_comparison_overlay.jpg`](report/figures/0121_family_comparison_overlay.jpg), [`02_per_step_skill.png`](report/figures/02_per_step_skill.png), [`0222_forecast_overlay_2x2.jpg`](report/figures/0222_forecast_overlay_2x2.jpg) | Skipped-fit regimes, adaptive-split classical overlays, and deep recursive per-step skill decay |
| **Quantile & Conformal** | [`07_quantile_chosen_series_grid.png`](report/figures/07_quantile_chosen_series_grid.png), [`05_fan_charts_4series.png`](report/figures/05_fan_charts_4series.png), [`05_calibration_plot.png`](report/figures/05_calibration_plot.png), [`05_coverage_by_weight.png`](report/figures/05_coverage_by_weight.png), [`05_method_comparison.png`](report/figures/05_method_comparison.png) | Calibrated 80% fan charts, empirical vs. nominal coverage calibration, and weight-decile coverage stability |
| **Two-Model K-Fold** | [`08_two_model_weight_kfold.png`](report/figures/08_two_model_weight_kfold.png), [`08_two_model_fold_scores.png`](report/figures/08_two_model_fold_scores.png), [`08_two_model_combined_timeline.png`](report/figures/08_two_model_combined_timeline.png), [`08_two_model_submission_forecast.png`](report/figures/08_two_model_submission_forecast.png) | 97.8% code weight split, expanding K-fold timeline, Fold 2 regime difficulty heatmap, and 50-step test direction flips |
| **Reports & Decks** | [`Report.pdf`](Report.pdf), [`Mid_presentation.pdf`](Mid_presentation.pdf), [`Final_presentation.pdf`](Final_presentation.pdf) | Full 63-page LaTeX report and milestone slide decks |

---

## 5. Decision Rules, Limitations & Reproducibility

### 5.1 Converting Forecasts into Actions & Failure Modes (`10_actions.tex`)

Point forecasts alone are not tradeable; `10_actions.tex` defines a Kelly-style position-sizing rule parameterized by the calibrated 80% interval:

$$\pi_i = K \cdot \frac{\hat{y}_i^{(0.5)}}{\sigma_i^2}, \qquad \sigma_i = \frac{\hat{y}_i^{(\tau_{\text{hi}})} - \hat{y}_i^{(\tau_{\text{lo}})}}{2 \times 1.28}$$

To guard against known failure modes, production execution follows an **8-step decision tree** and **4 mandatory risk controls**:
- **Minimum history & calibration gate:** Skip series with $< 30$ observations or rolling `wPICP` outside $[0.70, 0.90]$.
- **Skill & noise-floor gate:** Require rolling $\text{Skill} \ge 0.05$ and $|\hat{y}_i^{(0.5)}| > 0.01 \cdot \sigma_i$ (prevents trading near-zero-signal series like Longest History or Most Stable).
- **Zero-crossing & exposure caps:** Scale $\pi_i$ by the probability mass on the predicted side when the interval straddles zero, apply a weight floor (bottom 50% of rows carry $<0.1\%$ of weight), and cap exposure per `code` (e.g., $\le 20\%$ notional) so a single error on `83EG83KQ` cannot dominate P&L.
- **Drift & retraining triggers:** Monitor rolling `wPICP`, `wMPIW` ratio ($>1.5$ signals volatility spike), and retrain whenever the gap since the last training `ts_index` exceeds 10% of total training history.

### 5.2 Study Limitations & Future Work (`09_analysis_numerical_results.tex`, `11_future_work.tex`)

- **Scope & tuning boundaries:** Per-series classical, deep, and quantile studies cover 4 representative series (out of 36,923), use fixed moderate-capacity hyperparameters (classical $p,q \le 3$; single-layer RNN/GRU/LSTM with hidden size 32; 400-tree LightGBM), and compare fixed vs. adaptive splits only within-series.
- **Planned extensions (`11_future_work.tex`):** (1) Scale per-series benchmarks to all 1,930 eligible series; (2) per-horizon LightGBM quantile calibration; (3) feature-aware deep sequence models; (4) Optuna quantile hyperparameter sweeps; (5) ridge-stacking across classical/deep/GBDT on the reserved `Meta` slice (`2880 < ts_index <= 3240`); (6) joint multi-horizon models with a soft cumulation constraint; (7) cross-series multi-task transfer; (8) transaction-cost-aware portfolio backtesting; and (9) **Tube Loss** (`arXiv:2412.06853`) for single-stage differentiable prediction intervals.

### 5.3 Environment Setup & Execution Order

Core dependencies are listed in [`requirement.txt`](requirement.txt) (`numpy`, `pandas`, `statsmodels`, `matplotlib`, `seaborn`, `pathlib`, `pyarrow`; exact version pins `[TBD]`). Notebooks `03`–`05` additionally require `lightgbm`, `scikit-learn`, `torch`, and `PyPDF2`.

```bash
# 1. Create and activate a virtual environment (Python 3.8+)
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install base and modelling dependencies
pip install -r requirement.txt
pip install lightgbm scikit-learn torch PyPDF2

# 3. Download Kaggle data (train.parquet, test.parquet; ~1 GB) into data/ts-forecasting/
```

Execute the notebooks in chronological pipeline order:

1. `01_eda.ipynb` — Schema validation, missingness, stationarity (ADF/KPSS), ACF/PACF, STL, and weight/horizon coupling.
2. `02_classical_models.ipynb` — Classical smoothing & Box–Jenkins benchmarks (fixed and adaptive 80/20 splits).
3. `03_af.ipynb` & `03_deep_sequence_models.ipynb` — Adaptive split prep and univariate RNN/GRU/LSTM training.
4. `04_quantile_regression.ipynb` — LightGBM quantile regression and split-conformal interval calibration.
5. `05_two-model-approach-with-time-based-k-fold.ipynb` / `two-model-approach-with-time-based-k-fold.ipynb` — Full-panel 148-feature two-model training with 3-fold expanding time-based K-fold.

---

## 6. Transferable Software & ML Value

Although developed on anonymised financial panels, the engineering and statistical patterns in this repository transfer directly to high-stakes non-finance forecasting systems such as **solar/renewable energy forecasting** and **digital twin simulation**:

- **Leakage-Safe Temporal Validation:** Expanding-window time-based K-fold (`train_ts < val_ts`) and reserved meta/holdout slices prevent lookahead bias in any streaming sensor or grid-load pipeline where future states cannot inform past predictions.
- **Drift & Regime-Shift Handling:** Joint ADF/KPSS stationarity gating, rolling volatility monitoring (`wMPIW` ratios), and Fold-by-Fold regime diagnostics detect non-stationary shifts (e.g., cloud-transient weather regimes in solar generation or equipment degradation in digital twins) and trigger automated retraining.
- **Decision-Ready Probabilistic Forecasting:** Decoupled quantile regression + split conformal post-calibration (`wPICP` guarantees) converts raw point forecasts into calibrated uncertainty bands—essential for battery dispatch reserve sizing, grid balancing, and safety margins in digital twin control loops.
- **Modular Regime-Aware Architecture:** Isolating high-impact entities from low-impact background entities via specialized loss functions (Huber vs. MSE) and horizon-aware scaling mirrors multi-asset industrial systems where a small subset of critical nodes dominates total operational risk.

---

## 7. References

1. Hyndman, R. J. & Athanasopoulos, G. — *Forecasting: Principles and Practice*, 3rd ed., OTexts, 2021.
2. Ke, G. et al. — *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS, 2017.
3. Hochreiter, S. & Schmidhuber, J. — *Long Short-Term Memory*, Neural Computation, 1997.
4. Romano, Y., Patterson, E. & Candès, E. — *Conformalized Quantile Regression*, NeurIPS, 2019.
5. Kaggle — [Hedge Fund Time-Series Forecasting Competition](https://www.kaggle.com/competitions/ts-forecasting).
6. Anand, P., Bandyopadhyay, T. & Chandra, S. — *Tube Loss: A Novel Approach for Prediction Interval Estimation and Probabilistic Forecasting*, [arXiv:2412.06853](https://arxiv.org/abs/2412.06853), 2024.
