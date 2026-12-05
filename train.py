import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("Crop_recommendation.csv")

# Remove Missing Values
data = data.dropna()

# Input Features
X = data[
    [
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall"
    ]
]

# Output Label
y = data["label"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create Random Forest Model
model = RandomForestClassifier(
    n_estimators=30,
    max_depth=4,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Test Model
y_pred = model.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Create Model Folder
os.makedirs("model", exist_ok=True)

# Save Model
joblib.dump(model, "crop_model.pkl")

print("Model Saved Successfully!")