"""Train the final xG model (logistic regression on base + 360 features) and save it to model.bin.

Usage: python train.py
"""
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import ALL_FEATURES, distance_and_angle, freeze_frame_features, statsbomb_players

DATA_PATH = Path(__file__).parent / "data" / "shots.csv"
MODEL_PATH = Path(__file__).parent / "model.bin"
SEED = 42
C = 1.0   # regularization strength, chosen on the validation set in the notebook


def load_shots(path):
    """Load the shots, remove penalties and build all features. Returns (df, penalty_xg)."""
    df = pd.read_csv(path)
    df["goal"] = (df["shot_outcome"] == "Goal").astype(int)

    # Penalties get a fixed xG (in-match conversion rate); shootouts (period 5) are left out
    in_match_pens = df[(df["shot_type"] == "Penalty") & (df["period"] != 5)]
    penalty_xg = round(float(in_match_pens["goal"].mean()), 3)
    df = df[df["shot_type"] != "Penalty"].copy()

    # StatsBomb only records these flags when they are True -> missing means False
    for col in ["under_pressure", "shot_first_time"]:
        df[col] = df[col].fillna(False).astype(bool)

    # Location features
    loc = df["location"].apply(json.loads)
    df["x"], df["y"] = loc.str[0], loc.str[1]
    df["distance"], df["angle"] = distance_and_angle(df["x"], df["y"])

    # 360 features from the freeze frame
    ff = [freeze_frame_features((x, y), statsbomb_players(frame))
          for x, y, frame in zip(df["x"], df["y"], df["shot_freeze_frame"])]
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(ff)], axis=1)
    return df, penalty_xg


def split_by_match(df):
    """Same split as the notebook: 20% of the matches as test set, the rest for training."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(df, groups=df["match_id"]))
    return df.iloc[train_idx], df.iloc[test_idx]


def main():
    df, penalty_xg = load_shots(DATA_PATH)
    df_full_train, df_test = split_by_match(df)
    print(f"{len(df)} shots: {len(df_full_train)} train, {len(df_test)} test | penalty xG {penalty_xg}")

    # Final model: one-hot encode, scale, logistic regression
    model = make_pipeline(DictVectorizer(sparse=False), StandardScaler(),
                          LogisticRegression(C=C, max_iter=1000))
    model.fit(df_full_train[ALL_FEATURES].to_dict(orient="records"), df_full_train["goal"])

    # Check on the held-out test set (should match the notebook: AUC 0.771, log loss 0.2823)
    y_pred = model.predict_proba(df_test[ALL_FEATURES].to_dict(orient="records"))[:, 1]
    print(f"Test: AUC {roc_auc_score(df_test['goal'], y_pred):.3f}, "
          f"log loss {log_loss(df_test['goal'], y_pred):.4f}")

    # Save the model together with its feature list and the fixed penalty xG
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "features": ALL_FEATURES, "penalty_xg": penalty_xg}, f)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()