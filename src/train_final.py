# src/train_final.py
# Purpose: Train the final Random Forest pipeline on the training set,
# report test metrics ONCE, and save model + metadata for deployment.

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# Phase 10 ke Cell 7 ne "default rakho" bola ho to ise False kar do.
USE_TUNED_PARAMS = True


def load_rf_params():
    """Load tuned RF params from Phase 10 if available, else use defaults."""
    path = MODEL_DIR / "best_params.json"
    if not (USE_TUNED_PARAMS and path.exists()):
        return {"n_estimators": 100}, "default"

    with open(path) as f:
        saved = json.load(f)

    raw = saved.get("random_forest_best_params", {})
    # Pipeline prefix 'model__' hata do, kyunki ab hum seedha RF ko params de rahe hain
    params = {k.replace("model__", ""): v for k, v in raw.items()}
    return params, "tuned"


def main():
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv")["MedHouseVal"]
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv")["MedHouseVal"]

    params, source = load_rf_params()
    print(f"Using {source} parameters: {params}")

    pipe = Pipeline([
        ("model", RandomForestRegressor(
            random_state=RANDOM_STATE, n_jobs=1, **params
        )),
    ])

    print("Training... (kuch minute lag sakte hain)")
    pipe.fit(X_train, y_train)

    # Final report: sirf reporting, isse model badalna nahi hai
    preds = pipe.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
        "R2": float(r2_score(y_test, preds)),
    }
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"  {k:5s}: {v:.4f}")

    model_path = MODEL_DIR / "house_price_model.joblib"
    joblib.dump(pipe, model_path, compress=3)

    metadata = {
        "feature_columns": X_train.columns.tolist(),
        "target_unit": "units of $100,000",
        "params_source": source,
        "params": {k: (v if v is not None else "None") for k, v in params.items()},
        "test_metrics": metrics,
        "sklearn_version": sklearn.__version__,
        "n_train_rows": int(len(X_train)),
    }
    with open(MODEL_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved model   : {model_path}")
    print(f"Model size    : {size_mb:.1f} MB")
    print(f"Saved metadata: {MODEL_DIR / 'model_metadata.json'}")


if __name__ == "__main__":
    main()