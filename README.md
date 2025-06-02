# Solar Energy Forecasting with Temporal Fusion Transformer (TFT)

This project uses the [Darts](https://github.com/unit8co/darts) library to forecast solar panel energy generation using 
a **Temporal Fusion Transformer (TFT)** model. It includes preprocessing, static and dynamic covariates (e.g., weather, 
time features), and a panel-level sliding window cross-validation setup.

---
## 📁 Project Structure
Forecasting/
├── data/                    # Folder with per-panel CSV files (with hourly readings)
│   ├── metadata.csv         # Metadata file describing each panel (location, orientation, etc.)
|   └── {ss_id}.csv          # Panel data
├── models/                  # Saved TFT models for each fold
├── solar_forecasting.ipynb  # Main notebook / script
└── README.md                # Project documentation

---

## 📊 Data Format

### `metadata.csv`
Each row represents a solar panel system and should include:

| ss_id | latitude_rounded | longitude_rounded | orientation | tilt | kwp | operational_at |
|-------|------------------|-------------------|-------------|------|-----|----------------|

### `data/{ss_id}.csv`
Each file should contain time-series data for a panel, with at least:

- `timestamp` (datetime index)
- `generation_wh`
- `temperature_2m`
- `cloudcover`
- `shortwave_radiation`

---

## ⚙️ Features

- **Per-panel time series** with individual static covariates.
- **Past and future covariates** including weather and datetime features (e.g., hour, month one-hot).
- **Global TFT model** trained across all panels.
- **Sliding Window Cross-Validation** across folds with fixed train-validation splits.
- **Evaluation Metrics:**
  - [sMAPE](https://unit8co.github.io/darts/generated_api/darts.metrics.metrics.html#darts.metrics.metrics.smape)
  - Custom `cnMAE` = MAE normalized by panel capacity (kWp)

---

## 🧪 How to Run

1. Install dependencies:
   ```bash
   pip install requirements.txt
   ```

2. Prepare the metadata.csv and panel data/ files.

3. Run the cross-validation_global.ipynb notebook (or script) step-by-step:
   - Preprocess and scale data
   - Create sliding window folds
   - Train TFT model on each fold
   - Evaluate and plot predictions

## 📈 Example Output

Forecasts vs. actual generation are plotted for each fold.

Fold metrics (sMAPE and cnMAE) are printed to the console.

## 📌 Notes
Model is trained with both past and future covariates. Ensure both are provided during inference.
The TFT model uses static covariates (e.g., latitude, orientation) to help generalise across panels.