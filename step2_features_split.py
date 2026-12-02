import numpy as np
import pandas as pd

# 1. Load the cleaned CSV created in Step 1
df = pd.read_csv("sample_data.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 2. Engineer trend, calendar, lag, and rolling features
df["time_idx"] = np.arange(len(df))
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["lag_1"] = df["value"].shift(1)
df["rolling_mean_7"] = df["value"].shift(1).rolling(7).mean()

# Drop initial rows where lag/rolling values are NaN
model_df = df.dropna().reset_index(drop=True)

features = ["time_idx", "day_of_week", "month", "lag_1", "rolling_mean_7"]
target = "value"

# 3. Split chronologically (80% train, 20% test)
split_idx = int(len(model_df) * 0.8)
train_df = model_df.iloc[:split_idx].copy()
test_df = model_df.iloc[split_idx:].copy()

X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

# Save processed splits for Step 3
train_df.to_csv("train_data.csv", index=False)
test_df.to_csv("test_data.csv", index=False)

print("Total rows after feature engineering:", len(model_df))
print("Training rows:", len(X_train), "| Date range:", train_df["date"].min().date(), "to", train_df["date"].max().date())
print("Testing rows :", len(X_test), "| Date range:", test_df["date"].min().date(), "to", test_df["date"].max().date())
print("\nFeature preview:\n", X_train.head())