# ==========================================================
#  Impact of AI on Students - Data Science Project
#  Goal: Predict "Burnout_Risk_Level" (Low / Medium / High)
#
#  Steps:
#   1. Load dataset
#   2. EDA (explore the data)
#   3. Clean the dataset (data processing)
#   4. Train the 5 algorithms
#   5. Compare all models in ONE chart
#   6. Select the best model using F1-Score
#   7. Final result
#
#  Install once: pip install pandas numpy scikit-learn matplotlib
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

# ==========================================================
# STEP 1: LOAD DATASET  (change the path to your file)
# ==========================================================
df = pd.read_csv("impactofAIonStudent.csv")
# Example: pd.read_csv(r"C:\Users\YourName\Desktop\impact_of_AI_on_Student.csv")
print("Dataset loaded successfully!")

# ==========================================================
# STEP 2: EDA (Exploratory Data Analysis)
# ==========================================================
print("\n---------- EDA ----------")
print("\nFirst 5 rows:")
print(df.head())

print("\nShape (rows, columns):", df.shape)
print("Size (total values)  :", df.size)

print("\nColumn names:")
print(list(df.columns))

print("\nData types:")
print(df.dtypes)

print("\nStatistics (mean, min, max etc.):")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nStudents in each Burnout level:")
print(df["Burnout_Risk_Level"].value_counts())

# EDA charts
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
df["Burnout_Risk_Level"].value_counts().plot(kind="bar", ax=axes[0], color="steelblue")
axes[0].set_title("Students in each Burnout Level")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=0)

df["Weekly_GenAI_Hours"].plot(kind="hist", bins=20, ax=axes[1], color="orange")
axes[1].set_title("Weekly GenAI Hours")
plt.tight_layout()
plt.show()

# ==========================================================
# STEP 3: CLEAN THE DATASET (data processing)
# ==========================================================
print("\n---------- DATA CLEANING ----------")

df = df.drop(columns=["Student_ID"])          # remove ID (not useful)
df = df.drop_duplicates()                     # remove duplicate rows
df = df.dropna()                              # remove rows with missing values
print("Rows after cleaning:", df.shape[0])

df["Paid_Subscription"] = df["Paid_Subscription"].astype(int)   # True/False -> 1/0

# Burnout text -> numbers (Low=0, Medium=1, High=2)
y = df["Burnout_Risk_Level"].map({"Low": 0, "Medium": 1, "High": 2})

# X = input columns; text columns are changed into numbers
X = df.drop(columns=["Burnout_Risk_Level"])
X = pd.get_dummies(X, drop_first=True)
print("Total input columns after encoding:", X.shape[1])

# Split: 80% for learning (train), 20% for checking (test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Bring all numbers to the same scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Training rows:", len(y_train), "| Testing rows:", len(y_test))

# ==========================================================
# STEP 4: TRAIN THE 5 ALGORITHMS
# ==========================================================
print("\n---------- TRAINING MODELS ----------")

models = {
    "Linear Regression":   LinearRegression(),
    "KNN":                 KNeighborsClassifier(n_neighbors=7),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes":         GaussianNB(),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)            # learn from training data
    y_pred = model.predict(X_test)         # predict on test data

    # Linear Regression gives numbers like 1.37, so round to 0, 1 or 2
    if name == "Linear Regression":
        y_pred = np.clip(np.round(y_pred), 0, 2)

    results.append({
        "Algorithm": name,
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "F1-Score":  round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    })
    print(name, "- trained")

table = pd.DataFrame(results)

# ==========================================================
# STEP 5: COMPARE ALL MODELS IN ONE CHART
# ==========================================================
print("\n---------- MODEL COMPARISON ----------")
print(table.to_string(index=False))

table.set_index("Algorithm")[["Accuracy", "Precision", "Recall", "F1-Score"]].plot(
    kind="bar", figsize=(10, 6), ylim=(0, 1))
plt.title("Comparison of All 5 Algorithms")
plt.ylabel("Score")
plt.xticks(rotation=20)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

# ==========================================================
# STEP 6: MODEL SELECTION USING F1-SCORE
# ==========================================================
print("\n---------- F1-SCORE SELECTION ----------")
ranking = table.sort_values("F1-Score", ascending=False).reset_index(drop=True)
ranking.index = ranking.index + 1               # rank starts from 1
print(ranking[["Algorithm", "F1-Score"]].to_string())

best = ranking.iloc[0]

# ==========================================================
# STEP 7: FINAL RESULT
# ==========================================================
print("\n==================== FINAL RESULT ====================")
print("Best Model  :", best["Algorithm"])
print("F1-Score    :", best["F1-Score"])
print("Accuracy    :", best["Accuracy"])
print("Precision   :", best["Precision"])
print("Recall      :", best["Recall"])
print("Weakest     :", ranking.iloc[-1]["Algorithm"],
      "(F1 =", ranking.iloc[-1]["F1-Score"], ")")
print("Conclusion  :", best["Algorithm"],
      "is selected because it has the highest F1-Score.")
print("======================================================")

table.to_csv("model_comparison.csv", index=False)
