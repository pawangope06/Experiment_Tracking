from sklearn.datasets import load_iris
import pandas as pd

# Load dataset
dataset = load_iris(as_frame=True)
df = dataset.frame

# Clean column names (optional, removes spaces)
df.columns = [c.replace(" ", "_") for c in df.columns]

# Save as CSV
df.to_csv("data/raw/iris.csv", index=False)

print("Dataset saved to data/raw/iris.csv")
