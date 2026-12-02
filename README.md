# Predictive Analytics Using Historical Data

An end-to-end predictive analytics and time-series forecasting pipeline built in Python. This project cleans historical time-series data, engineers trend and lag features, trains a regularized regression model, evaluates forecast accuracy on a chronological holdout set, and projects future trends with visual reporting.

## Key Features

- **Data Cleaning & Preprocessing:** Parses timestamps, handles missing or invalid records, removes duplicate entries, and enforces chronological ordering.
- **Feature Engineering & Chronological Split:** Generates trend (`time_idx`), calendar (`day_of_week`, `month`), and historical lag/rolling window features (`lag_1`, `rolling_mean_7`), followed by an 80/20 chronological train/test split to prevent data leakage.
- **Predictive Modeling & Evaluation:** Trains a `StandardScaler` + `Ridge` regression pipeline and evaluates performance using **MAE**, **RMSE**, **R²**, and **MAPE**.
- **Future Forecasting & Visualization:** Recursively forecasts 30 steps ahead and saves visual comparisons (`forecast_chart.png`) alongside tabular outputs.

## Project Structure

```text
predictive_analytics/
├── step1_clean.py               # Generates/cleans historical dataset -> sample_data.csv
├── step2_features_split.py      # Feature engineering & 80/20 split -> train_data.csv, test_data.csv
├── step3_train_evaluate.py      # Model training & accuracy metrics -> test_predictions.csv
├── step4_forecast_visualize.py  # 30-day future forecast & plotting -> future_forecast.csv, forecast_chart.png
├── sample_data.csv              # Cleaned historical dataset
├── train_data.csv               # Training split with engineered features
├── test_data.csv                # Testing split with engineered features
├── test_predictions.csv         # Actual vs. predicted test values
├── future_forecast.csv          # 30-day projected forecast values
├── forecast_chart.png           # Visualization of historical fit, test predictions & forecast
└── README.md                    # Project documentation
