import numpy as np
import pandas as pd

# Generate a 120-day historical dataset with an upward trend and random noise
rng = np.random.default_rng(42)
dates = pd.date_range("2023-01-01", periods=120, freq="D")
sample_values = np.round(
    np.linspace(50, 120, len(dates)) + rng.normal(0, 4, len(dates)), 2
)

df = pd.DataFrame({
    "date": dates.astype(str),
    "value": sample_values,
})

# Clean data types, remove missing/duplicate dates, and sort chronologically
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["value"] = pd.to_numeric(df["value"], errors="coerce")

df = (
    df.dropna(subset=["date", "value"])
    .drop_duplicates(subset=["date"])
    .sort_values("date")
    .reset_index(drop=True)
)

# Save CSV in the same folder for Step 2
df.to_csv("sample_data.csv", index=False)

print("Saved sample_data.csv successfully!")
print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum())
print(df.head())