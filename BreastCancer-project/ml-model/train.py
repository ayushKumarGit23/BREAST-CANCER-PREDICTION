import pandas as pd
df=pd.read_csv("breast-cancer-wisconsin.data",header=None)

columns = [
    "id", "clump_thickness", "cell_size", "cell_shape",
    "marginal_adhesion", "epithelial_size", "bare_nuclei",
    "bland_chromatin", "normal_nucleoli", "mitoses", "class"
]

df.columns = columns

df.replace("?", pd.NA, inplace=True)

df["bare_nuclei"] = pd.to_numeric(df["bare_nuclei"],errors='coerce')
print("null values before fill" ,df["bare_nuclei"].isnull().sum())
df['bare_nuclei']=df["bare_nuclei"].fillna(df["bare_nuclei"].median())
print("null after filling the values",df["bare_nuclei"].isnull().sum())


df.drop("id", axis=1, inplace=True)

df["class"] = df["class"].map({2: 0, 4: 1})


print(df.isnull().sum())

print(df.head())

print(df.describe())

print("this is df.info")
print(df.info())


# split data

from sklearn.model_selection import train_test_split

X = df.drop("class", axis=1)
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# scaling

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# train logistic regression

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train, y_train)

# evaluate
from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# train_svm

from sklearn.svm import SVC

svm_model = SVC(kernel='linear', probability=True)

svm_model.fit(X_train, y_train)

y_pred_svm = svm_model.predict(X_test)

from sklearn.metrics import classification_report, accuracy_score

print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))

# train random forest
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=100)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("RF Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))


# checking feature importance 
import pandas as pd

importances = rf_model.feature_importances_

feature_names = X.columns

feature_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print(feature_importance_df)




import joblib

joblib.dump(rf_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

joblib.dump(rf_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")


#graphs 

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import learning_curve

# Set up a 1x3 figure layout
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Confusion Matrix (for your final Random Forest model)
ConfusionMatrixDisplay.from_estimator(
    rf_model, X_test, y_test,
    display_labels=["Benign (0)", "Malignant (1)"],
    cmap="Blues",
    ax=axes[0]
)
axes[0].set_title("Confusion Matrix (Random Forest)")

# 2. ROC Curve (comparing all 3 models on the same plot)
RocCurveDisplay.from_estimator(model, X_test, y_test, name="Logistic Regression", ax=axes[1])
RocCurveDisplay.from_estimator(svm_model, X_test, y_test, name="Linear SVM", ax=axes[1])
RocCurveDisplay.from_estimator(rf_model, X_test, y_test, name="Random Forest", ax=axes[1])
axes[1].plot([0, 1], [0, 1], "k--", label="Random Guess")
axes[1].set_title("ROC Curve Comparison")
axes[1].legend()

# 3. Training Graph (Learning Curve: Training vs. Validation Accuracy)
train_sizes, train_scores, val_scores = learning_curve(
    rf_model, X_train, y_train, cv=5, scoring="accuracy",
    train_sizes=np.linspace(0.1, 1.0, 10), random_state=42
)

axes[2].plot(train_sizes, train_scores.mean(axis=1), "o-", label="Training Accuracy")
axes[2].plot(train_sizes, val_scores.mean(axis=1), "o-", label="Validation Accuracy (5-Fold)")
axes[2].set_title("Training Graph (Learning Curve)")
axes[2].set_xlabel("Training Set Size")
axes[2].set_ylabel("Accuracy")
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.savefig("model_evaluation_graphs.png", dpi=300)
plt.show()
