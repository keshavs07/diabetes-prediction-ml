import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ===============================
# 1. Load Dataset
# ===============================
df = pd.read_csv("diabetes.csv")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ===============================
# 2. Train Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# 3. Scaling
# ===============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# 4. Logistic Regression
# ===============================
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)
log_acc = accuracy_score(y_test, log_pred)

# ===============================
# 5. Random Forest
# ===============================
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# ===============================
# 6. Compare Models
# ===============================
print("Logistic Regression Accuracy:", log_acc)
print("Random Forest Accuracy:", rf_acc)

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_pred))

# ===============================
# 7. Save Best Model Automatically
# ===============================
if rf_acc > log_acc:
    print("\n✅ Saving Random Forest Model")
    pickle.dump(rf_model, open("model.pkl", "wb"))
else:
    print("\n✅ Saving Logistic Regression Model")
    pickle.dump(log_model, open("model.pkl", "wb"))

pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\nModel and Scaler saved successfully!")
