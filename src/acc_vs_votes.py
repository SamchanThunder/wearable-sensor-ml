from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from collections import defaultdict
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# load data
def load_data(path):
    return pd.read_csv(path)

# return list of features
def features(df): 
    nonFeatures = ("Student_ID", "Timestamp", "Mental_Health_Label")
    feats = []
    for col in df.columns:
        if col not in nonFeatures:
            feats.append(col)
    return feats

def main():
    df = load_data(r"data\Student_Mental_Health_Wearable.csv")
    df = df.sort_values(["Student_ID", "Timestamp"]).reset_index(drop=True)
    feats = features(df)

    labels = df.groupby("Student_ID")["Mental_Health_Label"].first()
    ids = labels.index.to_numpy()

    votes = [1, 2, 5, 10, 25, 50]
    scores = defaultdict(list)

    folds = StratifiedKFold(5, shuffle=True, random_state=77)
    for train_pos, test_pos in folds.split(ids, labels):
        train_ids = ids[train_pos]
        test_ids = ids[test_pos]

        # train on the first row of each training student
        train_df = df[df["Student_ID"].isin(train_ids)].groupby("Student_ID").head(1)

        models = {
            "Random forest": make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(n_estimators=100, random_state=77)),
            "Logistic regression": make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(max_iter=2000)),
            "Neural network": make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1e-2, max_iter=2000, random_state=77)),
        }

        for name, model in models.items():
            model.fit(train_df[feats], train_df["Mental_Health_Label"])

            for numVotes in votes:
                test_df = df[df["Student_ID"].isin(test_ids)].groupby("Student_ID").head(numVotes)

                probs = pd.DataFrame(model.predict_proba(test_df[feats]), columns=model.classes_)
                probs["Student_ID"] = test_df["Student_ID"].values

                avg = probs.groupby("Student_ID").mean()
                guess = avg.idxmax(axis=1)

                scores[(name, numVotes)].append((guess == labels.loc[guess.index]).mean())

    names = ["Random forest", "Logistic regression", "Neural network"]

    table = pd.DataFrame({"Timesteps": votes})
    for name in names:
        column = []
        for numVotes in votes:
            m = np.mean(scores[(name, numVotes)])
            s = np.std(scores[(name, numVotes)])
            column.append(f"{m:.3f} ± {s:.3f}")
        table[name] = column

    print(table.to_string(index=False))

    for name in names:
        means = []
        stds = []
        for numVotes in votes:
            means.append(np.mean(scores[(name, numVotes)]))
            stds.append(np.std(scores[(name, numVotes)]))
        plt.errorbar(votes, means, yerr=stds, marker="o", capsize=3, label=name)

    plt.axhline(0.25, linestyle="--", color="gray", label="Random (0.25)")
    plt.xlabel("Number of timesteps used per student")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.savefig(r"results/figures/accuracy_vs_votes.png")
    plt.show()

if __name__ == "__main__":
    main()