from sklearn.model_selection import RepeatedStratifiedKFold
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

WINDOW = 5
STRIDE = 5
EPOCHS = 30
BATCH_SIZE = 32

# load data
def load_data(path):
    return pd.read_csv(path)

# reshape each student into a (12 features x 50 timesteps) array
def features(df):
    nonFeatures = ("Student_ID", "Timestamp", "Mental_Health_Label")
    feats = []
    for col in df.columns:
        if col not in nonFeatures:
            feats.append(col)

    df = df.sort_values(["Student_ID", "Timestamp"])
    numStudents = df["Student_ID"].nunique()

    X = df[feats].to_numpy(dtype=np.float32).reshape(numStudents, -1, len(feats))
    X = X.transpose(0, 2, 1)  # (students, features, timesteps)

    y = df.groupby("Student_ID")["Mental_Health_Label"].first()

    return X, y

# fill missing values and standardize each sensor using training students only
def preprocess(X_train, X_test):
    median = np.nanmedian(X_train, axis=(0, 2), keepdims=True)
    X_train = np.where(np.isnan(X_train), median, X_train)
    X_test = np.where(np.isnan(X_test), median, X_test)

    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True)
    return (X_train - mean) / std, (X_test - mean) / std

# cut each student into windows of length WINDOW, every STRIDE steps
def make_windows(X, y):
    xs, ys, owners = [], [], [] # owners to keep track of parent student of the window
    for i in range(len(X)):
        for start in range(0, X.shape[2] - WINDOW + 1, STRIDE):
            xs.append(X[i, :, start:start + WINDOW])
            ys.append(y[i])
            owners.append(i)
    return np.stack(xs), np.array(ys), np.array(owners)

# 1d cnn
class CNN(nn.Module):
    def __init__(self, numFeatures, numClasses):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(numFeatures, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(8, numClasses),
        )

    def forward(self, x):
        return self.net(x)

# train the CNN on training windows
def train(X, y, numClasses):
    model = CNN(X.shape[1], numClasses)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossFn = nn.CrossEntropyLoss()
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)

    model.train()
    for i in range(EPOCHS):
        order = torch.randperm(len(X))
        for start in range(0, len(X), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = lossFn(model(X[batch]), y[batch])
            loss.backward()
            optimizer.step()
    return model

# predict each window, average window probabilities per student and pick the top label
def predict(model, X, owners, numStudents):
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()

    avg = np.zeros((numStudents, probs.shape[1]))
    for i in range(numStudents):
        avg[i] = probs[owners == i].mean(axis=0)

    return probs.argmax(axis=1), avg.argmax(axis=1)

# Eval model, train/test split by student + accuracy
def evaluate(X, y, numClasses):
    cross_validation = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=77)
    windowScores = []
    studentScores = []

    for train_pos, test_pos in cross_validation.split(np.zeros(len(y)), y):
        X_train, X_test = preprocess(X[train_pos], X[test_pos])

        # all windows of a student stay on the same side of the split
        Xw_train, yw_train, _ = make_windows(X_train, y[train_pos])
        Xw_test, yw_test, owners = make_windows(X_test, y[test_pos])

        model = train(Xw_train, yw_train, numClasses)
        windowPreds, studentPreds = predict(model, Xw_test, owners, len(test_pos))

        windowScores.append((windowPreds == yw_test).mean())
        studentScores.append((studentPreds == y[test_pos]).mean())

    return np.mean(windowScores), np.std(windowScores), np.mean(studentScores), np.std(studentScores)

def main():
    torch.manual_seed(77)
    df = load_data(r"data\Student_Mental_Health_Wearable.csv")

    X, y = features(df)
    X = X[:, :, :10] # keep only each student's first 10 readings
    classes = sorted(y.unique())
    y = y.map({label: i for i, label in enumerate(classes)}).to_numpy()
    print(f"Shape of X: {X.shape}, Empty cells: {np.isnan(X).sum()}")

    winMean, winStd, stuMean, stuStd = evaluate(X, y, len(classes))
    print("1D CNN:")
    print(f"Window accuracy ({WINDOW} readings): {winMean} (std: {winStd})")
    print(f"Student accuracy (avg of windows): {stuMean} (std: {stuStd})")

if __name__ == "__main__":
    main()
