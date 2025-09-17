from sklearn.datasets import fetch_california_housing
import pandas as pd

# Load dataset
dataset = fetch_california_housing(as_frame=True)
df = dataset.frame

# Clean column names (optional, removes spaces)
df.columns = [c.replace(" ", "_") for c in df.columns]

# Save as CSV
df.to_csv("data/raw/california.csv", index=False)

print("Dataset saved to data/raw/california.csv")
