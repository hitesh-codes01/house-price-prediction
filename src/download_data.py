# src/download_data.py
# Purpose: Download the California Housing dataset and save it as a CSV
# inside data/raw so that we always have an untouched copy of the raw data.

from pathlib import Path

from sklearn.datasets import fetch_california_housing

# Build paths relative to this file, so the script works from any folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DATA_DIR / "california_housing.csv"


def main():
    print("Downloading California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)

    # 'frame' contains features + target together as a pandas DataFrame
    df = housing.frame

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Shape (rows, columns): {df.shape}")


if __name__ == "__main__":
    main()