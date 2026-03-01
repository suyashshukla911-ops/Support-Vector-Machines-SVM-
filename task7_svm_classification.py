# Task 7: Support Vector Machines (Using breast-cancer.csv)

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --------------------------------------------------
# 1 Load Dataset (Auto Path Detection)
# --------------------------------------------------

script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "breast-cancer.csv")

df = pd.read_csv(file_path)

print("First 5 rows:")
print(df.head())

print("\nColumns:", df.columns)

# --------------------------------------------------
# 2️ Preprocessing
# --------------------------------------------------

# If there's an ID column, drop it
if "id" in df.columns:
    df = df.drop("id", axis=1)

# Convert diagnosis column to numeric (M=1, B=0)
if "diagnosis" in df.columns:
    le = LabelEncoder()
    df["diagnosis"] = le.fit_transform(df["diagnosis"])
    y = df["diagnosis"]
    X = df.drop("diagnosis", axis=1)
else:
    # If target is last column
    y = df.iloc[:, -1]
    X = df.iloc[:, :-1]

# Use only 2 features for visualization
X = X.iloc[:, :2]

# --------------------------------------------------
# 3️ Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 4️ Feature Scaling
# --------------------------------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------------
# 5️  Linear SVM
# --------------------------------------------------

svm_linear = SVC(kernel='linear', C=1)
svm_linear.fit(X_train, y_train)

y_pred_linear = svm_linear.predict(X_test)

print("\nLinear SVM Accuracy:",
      accuracy_score(y_test, y_pred_linear))

# --------------------------------------------------
# 6️  RBF SVM
# --------------------------------------------------

svm_rbf = SVC(kernel='rbf', C=1, gamma='scale')
svm_rbf.fit(X_train, y_train)

y_pred_rbf = svm_rbf.predict(X_test)

print("RBF SVM Accuracy:",
      accuracy_score(y_test, y_pred_rbf))

# --------------------------------------------------
# 7  Cross Validation
# --------------------------------------------------

cv_scores = cross_val_score(svm_rbf, X, y, cv=5)

print("\nCross Validation Scores:", cv_scores)
print("Average CV Accuracy:", cv_scores.mean())

# --------------------------------------------------
# 8️  Confusion Matrix & Report
# --------------------------------------------------

print("\nConfusion Matrix (RBF):")
print(confusion_matrix(y_test, y_pred_rbf))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rbf))

# --------------------------------------------------
# 9️ Decision Boundary
# --------------------------------------------------

def plot_decision_boundary(model, X, y, title):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.4)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k')
    plt.title(title)
    plt.savefig(title.replace(" ", "_") + ".png")
    plt.close()

# Plot boundaries
plot_decision_boundary(svm_linear, X_train, y_train,
                       "Linear_SVM_Decision_Boundary")

plot_decision_boundary(svm_rbf, X_train, y_train,
                       "RBF_SVM_Decision_Boundary")

print("\nDecision boundary plots saved ✅")
print("\nTask 7 Completed Successfully 🚀")