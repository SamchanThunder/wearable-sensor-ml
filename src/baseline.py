from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import pandas as pd

# load data
def load_data(path):
    return pd.read_csv(path)

# get stats for each student to use as features
def features(df): 
    nonFeatures = ("Student_ID", "Timestamp", "Mental_Health_Label")
    feats = []
    for col in df.columns:
        if col not in nonFeatures:
            feats.append(col)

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

    X, y = features(df)
    print(f"Shape of X: {X.shape}, Empty cells: {X.isna().sum().sum()}")

    # Random forest baseline 100 trees:
    randFor = RandomForestClassifier(n_estimators=100, random_state=77)
    mean, std = evaluate(randFor, X, y)
    print("Random forest baseline:")
    print(f"Accuracy: {mean} (std: {std})")

    # Logistic regression with 2000 max iterations
    logReg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    mean, std = evaluate(logReg, X, y)
    print("Logistic regression baseline:")
    print(f"Accuracy: {mean} (std: {std})")

    # Simple neural network
    mlp = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1e-2, max_iter=2000, random_state=77)
            )
    mean, std = evaluate(mlp, X, y)
    print("Neural network baseline:")
    print(f"Accuracy: {mean} (std: {std})")

if __name__ == "__main__":
    main()