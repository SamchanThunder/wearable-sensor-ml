from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# load data
def load_data(path):
    return pd.read_csv(path)

# get stats for each student to use as features
def features(df, timesteps):
    nonFeatures = ("Student_ID", "Timestamp", "Mental_Health_Label")
    feats = []
    for col in df.columns:
        if col not in nonFeatures:
            feats.append(col)

    df = df.groupby("Student_ID").head(timesteps)

    # X = df.groupby("Student_ID")[feats].agg(["mean", "std", "min", "max", "median"])

    # col_names = []
    # for col in X.columns:
    #     f, stat = col
    #     col_names.append(f + "_" + stat)
    # X.columns = col_names

    diffs = df.groupby("Student_ID")[feats].diff()
    D = diffs.groupby(df["Student_ID"]).agg(["mean", "std"])
    diff_names = []
    for col in D.columns:
        f, stat = col
        diff_names.append(f + "_diff_" + stat)
    D.columns = diff_names

    X = D

    y = df.groupby("Student_ID")["Mental_Health_Label"].first()

    return X, y

# Eval model, train/test split + accuracy
def evaluate(model, X, y):
    cross_validation = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=77)
    scores = cross_val_score(model, X, y, cv=cross_validation, scoring="accuracy")
    return scores.mean(), scores.std()

def main():
    df = load_data(r"data\Student_Mental_Health_Wearable.csv")
    df = df.sort_values(["Student_ID", "Timestamp"]).reset_index(drop=True)

    trials = [2, 5, 10, 25, 50]
    orderedTrials = []
    shuffledTrials = []

    # Logistic regression with 2000 max iterations
    logReg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    for trial in trials:
        X, y = features(df, trial)
        X = X.fillna(0)
        orderedTrials.append(evaluate(logReg, X, y))

        shuffleMeans = []
        shuffleStds = []
        for seed in range(5):
            first = df.groupby("Student_ID").head(trial)
            shuffled = first.groupby("Student_ID").sample(frac=1, random_state=seed)
            X, y = features(shuffled, trial)
            X = X.fillna(0)
            mean, std = evaluate(logReg, X, y)
            shuffleMeans.append(mean)
            shuffleStds.append(std)
        shuffledTrials.append((np.mean(shuffleMeans), np.mean(shuffleStds)))

    table = pd.DataFrame({
        "Timesteps": trials,
        "Original order": [f"{m:.3f} ± {s:.3f}" for m, s in orderedTrials],
        "Shuffled order": [f"{m:.3f} ± {s:.3f}" for m, s in shuffledTrials],
    })
    print(table.to_string(index=False))

    ord_mean = [m for m, s in orderedTrials]
    ord_std = [s for m, s in orderedTrials]
    shuf_mean = [m for m, s in shuffledTrials]
    shuf_std = [s for m, s in shuffledTrials]

    plt.errorbar(trials, ord_mean, yerr=ord_std, marker="o", capsize=3, label="Original order")
    plt.errorbar(trials, shuf_mean, yerr=shuf_std, marker="s", capsize=3, linestyle="--", label="Shuffled order")
    plt.axhline(0.25, linestyle="--", color="gray", label="Random (0.25)")

    plt.xlabel("Num of readings (N)")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.savefig(r"results/figures/ordered_vs_shuffled.png")
    plt.show()

if __name__ == "__main__":
    main()