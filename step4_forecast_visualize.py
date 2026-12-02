import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load train, test, and test prediction outputs
train_df = pd.read_csv("train_data.csv")
test_df = pd.read_csv("test_data.csv")
test_pred_df = pd.read_csv("test_predictions.csv")

train_df["date"] = pd.to_datetime(train_df["date"])
test_df["date"] = pd.to_datetime(test_df["date"])
test_pred_df["date"] = pd.to_datetime(test_pred_df["date"])

features = ["time_idx", "day_of_week", "month", "lag_1", "rolling_mean_7"]
target = "value"

# 2. Fit model on all available historical feature rows before projecting forward
full_df = pd.concat([train_df, test_df], ignore_index=True).sort_values("date").reset_index(drop=True)
model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
model.fit(full_df[features], full_df[target])

# 3. Forecast future trends for the next 30 periods
future_steps = 30
history = full_df[["date", "value", "time_idx"]].copy()
last_date = history["date"].iloc[-1]
last_idx = int(history["time_idx"].iloc[-1])

future_rows = []
for step in range(1, future_steps + 1):
    next_date = last_date + pd.Timedelta(days=step)
    next_idx = last_idx + step
    lag_1_val = float(history["value"].iloc[-1])
    roll_7_val = float(history["value"].iloc[-7:].mean())

    row_features = pd.DataFrame([{
        "time_idx": next_idx,
        "day_of_week": next_date.dayofweek,
        "month": next_date.month,
        "lag_1": lag_1_val,
        "rolling_mean_7": roll_7_val,
    }])

    pred_val = round(float(model.predict(row_features)[0]), 2)
    future_rows.append({
        "date": next_date,
        "time_idx": next_idx,
        "forecast": pred_val,
    })

    history = pd.concat([
        history,
        pd.DataFrame([{"date": next_date, "value": pred_val, "time_idx": next_idx}]),
    ], ignore_index=True)

forecast_df = pd.DataFrame(future_rows)
forecast_df.to_csv("future_forecast.csv", index=False)

# 4. Visualize actuals, test predictions, and future forecast
plt.figure(figsize=(11, 5))
plt.plot(train_df["date"], train_df["value"], label="Train (Actual)")
plt.plot(test_df["date"], test_df["value"], label="Test (Actual)")
plt.plot(test_pred_df["date"], test_pred_df["predicted"], label="Test (Predicted)", linestyle="--")
plt.plot(forecast_df["date"], forecast_df["forecast"], label="Future Forecast (30d)", linestyle=":")

plt.title("Predictive Analytics: Historical Fit & Future Trend Forecast")
plt.xlabel("Date")
plt.ylabel("Value")
plt.legend()
plt.tight_layout()
plt.savefig("forecast_chart.png", dpi=150)
plt.show()

print("Saved future_forecast.csv and forecast_chart.png")
print("\nNext 5 forecasted days:\n", forecast_df.head())