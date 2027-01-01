from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def train_discrete_time_hazard(df: pd.DataFrame, C: float = 1.0):
    features = ["week", "week_clicks", "cum_clicks", "gender", "disability", "age_band",
    "highest_education","week_active_days","week_assessment_score",
    "week_assessment_submission","week_resources","cum_assessment_submissions"]
    categorical = ["gender", "disability", "age_band", "highest_education"]
    numeric = ["week", "week_clicks", "cum_clicks","week_active_days","week_assessment_score","week_assessment_submission","week_resources","cum_assessment_submissions"]

    prep = ColumnTransformer([
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler(with_mean=False)),
        ]), numeric),
    ])

    clf = LogisticRegression(C=C, max_iter=400)
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.fit(df[features], df["event"])
    return pipe


def predict_dropout_probability(pipe, df: pd.DataFrame, max_week: int | None = None) -> pd.DataFrame:
    """Probability that a student drops out, from the weekly hazards.

    With max_week (for example the 4-week early window), every student is scored on the
    same weeks 1..max_week, and only students still enrolled after max_week are scored.
    Without it, each student is scored on all of their own weeks. Dropouts have fewer
    weeks than students who stay, which pushes their score down and inverts the ranking.
    """
    features = [
        "week", "week_clicks","cum_clicks","week_active_days", "week_assessment_score,"
          "week_assessment_submissions","week_resources","cum_assessment_submissions","gender",
        "disability", "age_band","highest_education",
    ]
    temp = df.copy()
    # The final outcome, taken before any rows are removed.
    temp["final_event"] = temp.groupby("id_student")["event"].transform("max")
    if max_week is not None:
        last_week = temp.groupby("id_student")["week"].transform("max")
        temp = temp[(last_week > max_week) & (temp["week"] <= max_week)]
    temp["hazard"] = pipe.predict_proba(temp[features])[:, 1]
    out = []
    for sid, sdf in temp.groupby("id_student"):
        sdf = sdf.sort_values("week")
        survival = 1.0
        for _, row in sdf.iterrows():
            survival *= (1.0 - row["hazard"])
        dropout_prob = 1.0 - survival
        out.append({"id_student": sid, "y_prob": float(dropout_prob), "y_true": int(sdf["final_event"].max())})
    return pd.DataFrame(out)