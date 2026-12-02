import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load train and test splits created in Step 2
train_df = pd.read_csv("train_data.csv")
test_df = pd.read_csv("test_data.csv")

features = ["time_idx", "day_of_week", "month", "lag_1", "rolling_mean_7"]
target = "value"

X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

# 2. Train scaled Ridge regression model
model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
model.fit(X_train, y_train)

# 3. Predict on held-out test set and save results for Step 4
test_pred = model.predict(X_test)
test_results = test_df[["date", "value", "time_idx"]].copy()
test_results["predicted"] = np.round(test_pred, 2)
test_results.to_csv("test_predictions.csv", index=False)

# 4. Evaluate accuracy metrics
mae = mean_absolute_error(y_test, test_pred)
rmse = np.sqrt(mean_squared_error(y_test, test_pred))
r2 = r2_score(y_test, test_pred)
mape = np.mean(np.abs((y_test - test_pred) / y_test)) * 100

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")
print("\nSample test predictions:\n", test_results.head())