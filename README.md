# pm25-forecasting

A machine learning and deep learning project for predicting next-day daily mean $\text{PM}_{2.5}$ concentrations in Jung-gu, Seoul (AirKorea Station 111121) using historical air quality and meteorological observations.

This repository covers end-to-end data preprocessing, quality auditing, feature engineering, dataset ablation experiments (`E1`–`E7`), and comparative evaluation across six models under a unified, leak-free experimental protocol.

---

## Overview & Key Features

- **Leak-Free Time-Series Pipeline**: Constructs `(3 days × 23 features)` input windows from AirKorea hourly air quality data and KMA ASOS daily weather records (`2015`–`2024`), using strictly past observations (`FF2` forward-fill up to 2 days, `log(1+x)` transform on $\text{PM}_{10}$, cyclical `sin`/`cos` encoding for wind direction and month, and evening `19:00–24:00` $\text{PM}_{2.5}$ features).
- **Systematic Dataset Ablation (`E1`–`E7`)**: Evaluates lookback lengths (`1/3/7/14` days), feature subsets (`F1`–`F5`), missing-value imputation rules, and scaling methods on the 2023 validation set to finalize the `C14` dataset (`2,736` train / `308` validation / `358` test samples).
- **Unified Multi-Model Benchmark**: Compares one non-learned baseline (`Persistence`) and five learned models (`Linear Regression`, `Random Forest`, `MLP`, `Simple RNN`, and `LSTM`) across three random seeds (`42`, `43`, `44`) with early stopping and post-hoc uncertainty analysis (paired block bootstrap).

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Language & Core** | Python, NumPy, pandas, PyYAML |
| **Machine Learning** | scikit-learn (`LinearRegression`, `RandomForestRegressor`, `StandardScaler`) |
| **Deep Learning** | PyTorch (`MLP`, `Simple RNN`, `LSTM`) |
| **Visualization & Analysis** | Matplotlib, SciPy / Custom Block Bootstrap Evaluator |

---

## Project Structure

```text
pm25-forecasting/
├── configs/
│   ├── default.yaml               # Final common dataset configuration (C14)
│   └── data_config_search.json    # Preliminary dataset ablation settings (E1–E7)
├── data/
│   ├── raw/
│   │   ├── air_quality/           # Raw AirKorea annual measurement archives
│   │   └── weather/               # Raw KMA ASOS daily weather CSVs
│   ├── processed/                 # Aggregated and merged daily datasets
│   └── final/                     # Frozen Train/Val/Test splits and held-out 2024 test set
├── docs/
├── notebooks/
├── references/
├── report/
├── ai_usage/
├── src/
│   ├── __init__.py
│   ├── paths.py                   # Project root and I/O path resolver
│   ├── preprocessing/             # Extraction, daily aggregation, weather merge, feature build
│   ├── data_audit/                # Coverage checks, quality auditing, distribution shift analysis
│   ├── eda/                       # Exploratory statistical and seasonal visualizations
│   ├── datasets/                  # Final dataset export and window builders
│   ├── models/
│   │   ├── baselines/             # Persistence, Linear Regression, Random Forest
│   │   └── neural_networks/       # MLP, Simple RNN, LSTM
│   ├── experiments/               # Seed-controlled training loops and hyperparameter search
│   └── evaluation/                # Test evaluation, seasonal/high-concentration analysis, bootstrap
├── results/
│   ├── data_audit/
│   ├── eda/
│   ├── experiments/
│   └── evaluation/
├── checkpoints/
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Experimental Results

### 1. Dataset Split (`C14`: 3-Day Window × 23 Features)

| Split | Target Period | Valid Samples | Mean ($\mu\text{g/m}^3$) | Std ($\mu\text{g/m}^3$) | Median ($\mu\text{g/m}^3$) |
| --- | --- | --- | --- | --- | --- |
| **Train** | 2015–2022 | 2,736 | 22.84 | 13.78 | 20.10 |
| **Validation** | 2023 | 308 | 19.39 | 12.87 | 16.21 |
| **Test** | 2024 | 358 | 18.06 | 10.66 | 16.46 |

### 2. Overall Performance Comparison

All models were selected using 3-seed mean Validation MAE (`2023`) and evaluated once on the frozen `2024` Test set (`n = 358`). Values after `±` denote sample standard deviation across seeds `42`, `43`, and `44`.

| Model | Selected Config | Val MAE ($\mu\text{g/m}^3$) | Test MAE ($\mu\text{g/m}^3$) | Test RMSE ($\mu\text{g/m}^3$) | Test $R^2$ | MAE Reduction vs. Persistence |
| --- | --- | --- | --- | --- | --- | --- |
| **LSTM** | `C4` (2-layer, hidden 64, dropout 0.2) | **5.1007** | **5.1676 ± 0.0695** | **7.3242** | **0.5266** | **26.50%** |
| **Linear Regression** | `LR01` (OLS, 69 features) | 5.4435 | 5.2416 | 7.4482 | 0.5105 | 25.44% |
| **Simple RNN** | `R06` (2-layer, hidden 32, dropout 0.2) | 5.1927 | 5.2804 ± 0.0292 | 7.4388 | 0.5117 | 24.89% |
| **MLP** | `M6` (`69→64→32→1`, dropout 0.2) | 5.1971 | 5.3026 ± 0.0339 | 7.3677 | 0.5209 | 24.58% |
| **Random Forest** | `RF06` (`n_estimators=200`, `max_features=0.5`) | 5.2350 | 5.4690 ± 0.0164 | 7.4273 | 0.5132 | 22.21% |
| **Persistence** | `P0` ($y_{t+1} = x_{t,\text{PM2.5}}$) | 7.2015 | 7.0305 | 9.8128 | 0.1503 | — |

### 3. Error Tolerance & Key Findings (`2024` Test)

| Model | Within $\pm 3\ \mu\text{g/m}^3$ | Within $\pm 5\ \mu\text{g/m}^3$ | Within $\pm 10\ \mu\text{g/m}^3$ | High-Pollution Bias ($\ge \text{Train P90}$) |
| --- | --- | --- | --- | --- |
| **LSTM** | 40.6% | **61.1%** | **89.3%** | −12.08 $\mu\text{g/m}^3$ |
| **Linear Regression** | **42.2%** | 60.1% | 88.0% | −13.66 $\mu\text{g/m}^3$ |
| **Simple RNN** | 39.2% | 59.3% | 88.4% | **−11.87 $\mu\text{g/m}^3$** |
| **MLP** | 38.6% | 58.9% | 87.2% | −12.83 $\mu\text{g/m}^3$ |
| **Random Forest** | 35.8% | 57.7% | 88.3% | −12.46 $\mu\text{g/m}^3$ |
| **Persistence** | 35.5% | 50.8% | 74.9% | −13.54 $\mu\text{g/m}^3$ |

- **All Learned Models Outperform Persistence**: Every learned model reduced Test MAE by `22.2%`–`26.5%` relative to the persistence baseline.
- **Model Complexity vs. Generalization**: While `LSTM` achieved the lowest Test MAE (`5.1676 µg/m³`), the difference over `Linear Regression` (`−0.074 µg/m³`, `1.41%`) was within the 95% paired block bootstrap confidence interval (`[−0.252, +0.157]`), indicating that well-engineered recent features (`pm25_evening`, cyclical encodings) explain most of the predictable variance.
- **High-Concentration Underprediction**: Across high-pollution test days ($\ge 39.87\ \mu\text{g/m}^3$, `n = 15`), all models systematically underpredicted peak concentrations by `11.9`–`13.7 µg/m³` due to sparse extreme-event samples and MSE conditional-mean smoothing.

---

## Quick Start

Install dependencies in a Python environment (Windows / macOS):

```bash
pip install -r requirements.txt
```

### 1. Export Final Common Dataset
```bash
python -m src.datasets.export_final_dataset
```

### 2. Run Data Audit & Distribution Shift Analysis
```bash
python -m src.data_audit.audit_dataset
python -m src.preprocessing.build_extended_dataset
python -m src.data_audit.analyze_distribution_shift
```

### 3. Rebuild Base Dataset from Raw Archives (Optional)
```bash
python -m src.preprocessing.extract_air_quality --year 2015
python -m src.preprocessing.aggregate_daily --year 2015 --min-hours 18
python -m src.preprocessing.combine_air_quality
python -m src.preprocessing.preprocess_weather
python -m src.preprocessing.merge_data
python -m src.preprocessing.prepare_dataset
```
