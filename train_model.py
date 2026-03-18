import pandas as pd
import pickle
import json

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ================= LOAD DATA =================
df = pd.read_csv("data/Telco_Customer_Churn.csv")

# ================= PREPROCESS =================
df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.fillna(df.mean(numeric_only=True), inplace=True)

df["Churn"] = df["Churn"].map({"Yes":1, "No":0})

df = pd.get_dummies(df, drop_first=True)

# ================= SPLIT =================
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================= MODEL + TUNING =================
params = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, None]
}

grid = GridSearchCV(RandomForestClassifier(), params, cv=3)
grid.fit(X_train, y_train)

model = grid.best_estimator_

# ================= EVALUATION =================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("Best Model Accuracy:", acc)

# ================= SAVE =================
pickle.dump(model, open("model/churn_model.pkl", "wb"))

with open("model/model_columns.json", "w") as f:
    json.dump(list(X.columns), f)

print("Model Saved Successfully")