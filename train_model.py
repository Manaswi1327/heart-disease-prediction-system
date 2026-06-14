import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
data = pd.read_csv("heart.csv")

# CHECK DATASET
print("Columns:")
print(data.columns)

print("\nTarget Distribution:")
print(data['target'].value_counts())

# Features
X = data[['age', 'trestbps', 'chol', 'thalach']]
y = data['target']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
model = LogisticRegression(
    max_iter=2000,
    class_weight='balanced',
    random_state=42
)

# Train
model.fit(X_train_scaled, y_train)

# Accuracy
accuracy = model.score(X_test_scaled, y_test)
print("\nAccuracy:", accuracy)

# TEST HIGH-RISK SAMPLE
sample = [[70, 180, 300, 120]]
sample_scaled = scaler.transform(sample)

print("\nTest Input: [70, 180, 300, 120]")
print("Prediction:", model.predict(sample_scaled))
print("Probability:", model.predict_proba(sample_scaled))

# Save
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and Scaler saved successfully!")