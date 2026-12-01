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