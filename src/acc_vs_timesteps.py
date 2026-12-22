from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import pandas as pd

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

    df = df.sort_values(["Student_ID", "Timestamp"])
    df = df.groupby("Student_ID").head(timesteps)

    X = df.groupby("Student_ID")[feats].agg(["mean", "std", "min", "max", "median"])

    col_names = []
    for col in X.columns:
        f, stat = col
        col_names.append(f + "_" + stat)
    X.columns = col_names

    y = df.groupby("Student_ID")["Mental_Health_Label"].first()

    return X, y

# Eval model, train/test split + accuracy
def evaluate(model, X, y):
    cross_validation = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=77)
    scores = cross_val_score(model, X, y, cv=cross_validation, scoring="accuracy")
    return scores.mean(), scores.std()

def main():
    df = load_data(r"data\Student_Mental_Health_Wearable.csv")

    trials = [1, 2, 5, 10, 25, 50]
    randFortrials = []
    logRegtrials = []
    mlpTrials = []

    for trial in trials:
        X, y = features(df, trial)
        std_cols = [c for c in X.columns if c.endswith("_std")]
        X[std_cols] = X[std_cols].fillna(0) # for timestep = 1, std is na
        print(f"Shape of X: {X.shape}, Empty cells: {X.isna().sum().sum()}")

        # Random forest baseline 100 trees
        randFor = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=100, random_state=77))
        randFortrials.append(evaluate(randFor, X, y))

        # Logistic regression with 2000 max iterations
        logReg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
        logRegtrials.append(evaluate(logReg, X, y))

        # Simple neural network
        mlp = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1e-2, max_iter=2000, random_state=77)
            )
        mlpTrials.append(evaluate(mlp, X, y))

    table = pd.DataFrame({
        "Timesteps": trials,
        "Random forest": [f"{m:.3f} ± {s:.3f}" for m, s in randFortrials],
        "Logistic regression": [f"{m:.3f} ± {s:.3f}" for m, s in logRegtrials],
        "Neural network": [f"{m:.3f} ± {s:.3f}" for m, s in mlpTrials],
    })
    print(table.to_string(index=False))

    rf_mean = [m for m, s in randFortrials]
    rf_std = [s for m, s in randFortrials]
    lr_mean = [m for m, s in logRegtrials]
    lr_std = [s for m, s in logRegtrials]
    mlp_mean = [m for m, s in mlpTrials]
    mlp_std = [s for m, s in mlpTrials]
    

    plt.errorbar(trials, rf_mean, yerr=rf_std, marker="o", capsize=3, label="Random forest")
    plt.errorbar(trials, lr_mean, yerr=lr_std, marker="o", capsize=3, label="Logistic regression")
    plt.errorbar(trials, mlp_mean, yerr=mlp_std, marker="o", capsize=3, label="Neural network")
    plt.axhline(0.25, linestyle="--", color="gray", label="Random (0.25)")

    plt.xlabel("Num of readings (N)")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.legend()

    plt.savefig(r"results/figures/accuracy_vs_timesteps.png")
    plt.show()

if __name__ == "__main__":
    main()