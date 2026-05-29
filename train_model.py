import pandas as pd
import numpy as np
import pickle
import os

# =========================
# LOAD DATA
# =========================
matches = pd.read_csv("data/matches.csv")
deliveries = pd.read_csv("data/deliveries.csv")

# =========================
# FIRST INNINGS TARGET
# =========================
total_score = deliveries.groupby(["match_id", "inning"])["total_runs"].sum().reset_index()
total_score = total_score[total_score["inning"] == 1]
total_score["target"] = total_score["total_runs"] + 1

# =========================
# MERGE MATCH DATA
# =========================
match_df = matches.merge(
    total_score[["match_id", "target"]],
    left_on="id",
    right_on="match_id"
)

# =========================
# FILTER 2ND INNINGS
# =========================
delivery_df = deliveries[deliveries["inning"] == 2].copy()

delivery_df = delivery_df.merge(
    match_df[["id", "winner", "target", "city"]],
    left_on="match_id",
    right_on="id"
)

# =========================
# FEATURE ENGINEERING
# =========================
delivery_df["current_score"] = delivery_df.groupby("match_id")["total_runs"].cumsum()

delivery_df["runs_left"] = delivery_df["target"] - delivery_df["current_score"]

delivery_df["balls_left"] = 120 - ((delivery_df["over"] - 1) * 6 + delivery_df["ball"])

delivery_df["player_dismissed"] = delivery_df["player_dismissed"].fillna(0)
delivery_df["wicket"] = delivery_df["player_dismissed"].apply(lambda x: 0 if x == 0 else 1)

delivery_df["wickets_left"] = 10 - delivery_df.groupby("match_id")["wicket"].cumsum()

# safe division
delivery_df["balls_safe"] = delivery_df["balls_left"].replace(0, np.nan)

delivery_df["current_run_rate"] = (delivery_df["current_score"] * 6) / (120 - delivery_df["balls_left"] + 1e-6)

delivery_df["required_run_rate"] = (delivery_df["runs_left"] * 6) / delivery_df["balls_safe"]

# remove invalid values
delivery_df.replace([np.inf, -np.inf], np.nan, inplace=True)
delivery_df.dropna(inplace=True)

# =========================
# RESULT
# =========================
delivery_df["result"] = (delivery_df["batting_team"] == delivery_df["winner"]).astype(int)

# =========================
# FINAL DATASET
# =========================
final_df = delivery_df[
    [
        "batting_team",
        "bowling_team",
        "city",
        "runs_left",
        "balls_left",
        "wickets_left",
        "target",
        "current_run_rate",
        "required_run_rate",
        "result"
    ]
]

# =========================
# ENCODING
# =========================
final_df = pd.get_dummies(
    final_df,
    columns=["batting_team", "bowling_team", "city"],
    drop_first=True
)

# =========================
# SPLIT DATA
# =========================
from sklearn.model_selection import train_test_split

X = final_df.drop("result", axis=1)
y = final_df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# MODEL
# =========================
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =========================
# ACCURACY
# =========================
print("MODEL ACCURACY:", model.score(X_test, y_test))

# =========================
# SAVE MODEL + COLUMNS
# =========================
os.makedirs("models", exist_ok=True)

pickle.dump(model, open("models/ipl_predictor.pkl", "wb"))
pickle.dump(X.columns, open("models/model_columns.pkl", "wb"))

print("MODEL SAVED SUCCESSFULLY")