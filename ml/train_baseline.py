
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# 1. Load dataset
df = pd.read_csv(
    "data/raw/dynamic_supply_chain_logistics_dataset.csv"
)

# 2. Define target
target = "risk_classification"

# Exclude target and known derived/outcome fields
excluded = [
    "timestamp",
    "risk_classification",
    "disruption_likelihood_score",
    "delay_probability",
    "delivery_time_deviation",
    "eta_variation_hours"
]

X = df.drop(columns=excluded)
y = df[target]

print("Features used:", X.columns.tolist())
print("Dataset shape:", X.shape)

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Dummy baseline
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

dummy_predictions = dummy.predict(X_test)

# 5. Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# 6. Evaluate
print("\n========== DUMMY BASELINE ==========")

print("Accuracy:", round(
    accuracy_score(y_test, dummy_predictions), 4
))

print("Macro F1:", round(
    f1_score(y_test, dummy_predictions, average="macro"), 4
))

print("\n========== RANDOM FOREST ==========")

print("Accuracy:", round(
    accuracy_score(y_test, predictions), 4
))

print("Macro F1:", round(
    f1_score(y_test, predictions, average="macro"), 4
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["Low Risk", "Moderate Risk", "High Risk"]
))

print("\n========== FEATURE IMPORTANCE ==========")

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(importance)

print("\n========== TRAINING COMPLETE ==========")
