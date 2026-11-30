"""Train and save the shot model used by the dashboard's Shot predictor.

This rebuilds the winning model from `P2_model_comparison.ipynb`:
  * same cleaning (drop missing shot clock and negative touch time),
  * same 8 features known before the shot,
  * same game based train/test split (GroupShuffleSplit, test_size=0.2, seed 42),
  * gradient boosting (HistGradientBoostingClassifier) with the best settings
    found by 5-fold GroupKFold cross validation in P2
    (learning_rate=0.05, max_leaf_nodes=15, max_iter=300, early stopping, seed 42),
  * fit on the training games only.

The test games are NOT scored here. P2 already used them once for the final
result (0.6137 accuracy, 0.6404 ROC AUC), and we do not reuse them.

Run from the repo root:
    python app/train_model.py
It writes app/shot_model.joblib (a few hundred KB).
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "shot_logs.csv"
MODEL_PATH = Path(__file__).resolve().parent / "shot_model.joblib"
RANDOM_STATE = 42

# Same feature list and order as P1 and P2.
FEATURES = [
    "SHOT_DIST", "CLOSE_DEF_DIST", "SHOT_CLOCK", "GAME_CLOCK_SECONDS",
    "DRIBBLES", "TOUCH_TIME", "PERIOD", "PTS_TYPE",
]


def model_rows(df):
    """Apply the P1/P2 cleaning and add GAME_CLOCK_SECONDS."""
    out = df.loc[df["SHOT_CLOCK"].notna() & (df["TOUCH_TIME"] >= 0)].copy()
    out["GAME_CLOCK_SECONDS"] = pd.to_timedelta("00:" + out["GAME_CLOCK"]).dt.total_seconds()
    return out


def build_model(df_raw=None):
    """Fit the best P2 model on the training games and return a bundle dict."""
    df = model_rows(pd.read_csv(DATA_PATH) if df_raw is None else df_raw)
    X, y, games = df[FEATURES], df["FGM"], df["GAME_ID"]

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(split.split(X, y, groups=games))
    assert set(games.iloc[train_idx]).isdisjoint(games.iloc[test_idx])

    model = make_pipeline(HistGradientBoostingClassifier(
        learning_rate=0.05, max_leaf_nodes=15, max_iter=300,
        early_stopping=True, random_state=RANDOM_STATE,
    ))
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    return {
        "model": model,
        "features": FEATURES,
        "train_games": int(games.iloc[train_idx].nunique()),
        "train_shots": int(len(train_idx)),
        "test_result": {"accuracy": 0.6137, "roc_auc": 0.6404},  # from P2, results/best_model_test.csv
    }


def main():
    """Train the model and save it next to this file."""
    bundle = build_model()
    joblib.dump(bundle, MODEL_PATH)
    print(f"Trained on {bundle['train_shots']:,} shots from {bundle['train_games']} games")
    print(f"Saved {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
